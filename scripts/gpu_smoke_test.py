"""Short end-to-end HPO run to check a GPU machine before a real study.

    uv sync --extra hpo --extra cuda
    uv run --extra hpo --extra cuda python scripts/gpu_smoke_test.py \\
        --workers 2 --wandb-project hex-rl --wandb-entity lgevers-ai

It checks that JAX sees the GPUs, then runs a few tiny trials through the real
harness (``hex_rl.hpo.run``), one worker process per GPU, all sharing one
Optuna journal file, and finally checks what landed on disk: the study, a
folder per trial with config/metrics/checkpoints, and that the best checkpoint
loads with ``load_checkpoint``. Takes a few minutes; prints PASS or FAIL.

The cost model here is a placeholder (a fixed cost per move and per SGD step,
independent of network size) so every trial ends after about 60 simulated
seconds. Real studies use the cost model calibrated on the MacBook Air.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def check_devices(allow_cpu: bool) -> int:
    import jax

    devices = jax.devices()
    print("JAX", jax.__version__, "devices:", devices)
    gpus = [d for d in devices if d.platform == "gpu"]
    if not gpus and not allow_cpu:
        sys.exit(
            "FAIL: JAX sees no GPU. Install the CUDA build with "
            "`uv sync --extra hpo --extra cuda` (or pass --allow-cpu)."
        )
    return len(gpus)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--workers", type=int, default=1, help="processes, one per GPU")
    p.add_argument("--trials", type=int, default=3, help="trials per worker")
    p.add_argument("--budget-s", type=float, default=60.0, help="simulated seconds")
    p.add_argument("--run-dir", default="runs")
    p.add_argument("--study", default="", help="default smoke-<timestamp>")
    p.add_argument("--wandb-project", default="", help="empty = no W&B")
    p.add_argument("--wandb-entity", default="")
    p.add_argument("--allow-cpu", action="store_true", help="for a dry run on CPU")
    args = p.parse_args(argv)

    n_gpus = check_devices(args.allow_cpu)
    if n_gpus and args.workers > n_gpus:
        sys.exit(f"FAIL: --workers {args.workers} but only {n_gpus} GPU(s)")

    study = args.study or time.strftime("smoke-%Y%m%d-%H%M%S")
    study_dir = Path(args.run_dir) / study
    study_dir.mkdir(parents=True, exist_ok=True)
    cost_path = study_dir / "cost_model_placeholder.json"
    cost_path.write_text(
        json.dumps(
            {
                "a_move": 0.01,  # 100 batched moves = 1 simulated second
                "b_move": 0.0,
                "a_train": 0.05,
                "b_train": 0.0,
                "machine": "placeholder for the GPU smoke test",
            }
        )
    )
    cmd = [
        sys.executable,
        "-m",
        "hex_rl.hpo.run",
        "--cost-model",
        str(cost_path),
        "--run-dir",
        args.run_dir,
        "--study",
        study,
        "--trials",
        str(args.trials),
        "--budget-s",
        str(args.budget_s),
        "--eval-games",
        "32",
        "--base",
        json.dumps({"min_buffer": 500}),
        "--wandb-tags",
        "smoke",
    ]
    if args.wandb_project:
        cmd += ["--wandb-project", args.wandb_project]
    if args.wandb_entity:
        cmd += ["--wandb-entity", args.wandb_entity]

    t0 = time.time()
    procs = []
    for i in range(args.workers):
        env = dict(os.environ)
        if n_gpus:
            env["CUDA_VISIBLE_DEVICES"] = str(i)
            env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        log = open(study_dir / f"worker{i}.log", "w")  # noqa: SIM115 (closed below)
        print(f"worker {i}: {' '.join(cmd)}  (log: {log.name})")
        procs.append(
            (subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log)
        )
    codes = [proc.wait() for proc, _ in procs]
    for _, log in procs:
        log.close()
    print(f"workers finished in {time.time() - t0:.0f}s with exit codes {codes}")

    problems = []
    if any(codes):
        problems.append("a worker failed; see worker*.log")
    problems += verify(study_dir, study, args.workers * args.trials)
    if problems:
        print("FAIL:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print(f"PASS: everything for this run is in {study_dir}")
    print(f"  optuna-dashboard {study_dir / 'optuna.journal'}")


def verify(study_dir: Path, study_name: str, expected_trials: int) -> list[str]:
    import jax
    import optuna

    from hex_rl import Config, load_checkpoint
    from hex_rl.env import make_env
    from hex_rl.hpo.storage import make_storage

    problems = []
    st = optuna.load_study(
        study_name=study_name, storage=make_storage(str(study_dir / "optuna.journal"))
    )
    states = [t.state.name for t in st.trials]
    print("trials:", states)
    if len(st.trials) != expected_trials:
        problems.append(
            f"{len(st.trials)} trials in the study, expected {expected_trials}"
        )
    if not any(s in ("COMPLETE", "PRUNED") for s in states):
        problems.append("no trial completed")
    for t in st.trials:
        d = study_dir / f"trial_{t.number:04d}"
        for f in ("config.json", "trial.json", "metrics.jsonl"):
            if not (d / f).exists():
                problems.append(f"missing {d / f}")
        if not list(d.glob("*.eqx")) and t.state.name == "COMPLETE":
            problems.append(f"no checkpoint in {d}")
    if not (study_dir / "summary.json").exists():
        problems.append("missing summary.json")
    done = [t for t in st.trials if t.state.name == "COMPLETE"]
    if done:
        best = max(done, key=lambda t: t.value)
        ckpts = sorted((study_dir / f"trial_{best.number:04d}").glob("*.eqx"))
        if ckpts:
            net = load_checkpoint(ckpts[-1])
            env = make_env(Config.load(ckpts[-1].parent / "config.json").board_size)
            state = env.init(jax.random.PRNGKey(0))
            _, value = net(state.observation)
            print(
                f"best trial {best.number}: score {best.value:.3f}, "
                f"{ckpts[-1].name} loads, value(start) = {float(value):+.3f}"
            )
    return problems


if __name__ == "__main__":
    main()
