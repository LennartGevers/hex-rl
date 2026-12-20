"""Start one ``hex_rl.hpo.run`` worker per GPU on a shared study and wait for them.

    uv run --extra hpo --extra cuda --extra hexlib python scripts/launch_hpo.py \\
        --study round1 --trials 300

``cost_model.json`` in the repo root is the MacBook Air M4 calibration and the
default ``--cost-model``.

Each worker is pinned to one GPU with ``CUDA_VISIBLE_DEVICES`` and logs to
``runs/<study>/worker<i>.log``. All workers share ``runs/<study>/optuna.journal``,
so ``--trials`` is the total for the round, split evenly across workers.
Running the same command again resumes the study. While the workers run, a
status line (trials by state, best score) is printed every ``--status-every``
seconds; at the end the top trials are printed and ``summary.json`` is written.

Any flag this launcher does not know is passed to every worker unchanged, e.g.
``--budget-s 7200``, ``--base '{"network": "resnet"}'``, ``--final-opponents ''``
(see ``python -m hex_rl.hpo.run --help``).
"""

import argparse
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path


def detect_gpus() -> list[str]:
    """GPU ids from CUDA_VISIBLE_DEVICES, else from ``nvidia-smi -L``.

    Does not import JAX, so the launcher itself holds no GPU memory.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible:
        return [g for g in visible.split(",") if g]
    if shutil.which("nvidia-smi"):
        out = subprocess.run(
            ["nvidia-smi", "-L"], capture_output=True, text=True, check=False
        ).stdout
        return [str(i) for i, line in enumerate(out.splitlines()) if line.strip()]
    return []


def start_workers(
    run_args: list[str],
    study_dir: Path,
    gpus: list[str],
    workers_per_gpu: int = 1,
    cpu_workers: int = 1,
) -> list[tuple[subprocess.Popen, object]]:
    """Start the workers; returns (process, open log file) pairs.

    With ``gpus`` empty, starts ``cpu_workers`` CPU workers (for dry runs).
    """
    slots = [g for g in gpus for _ in range(workers_per_gpu)] or [None] * cpu_workers
    cmd = [sys.executable, "-m", "hex_rl.hpo.run", *run_args]
    procs = []
    for i, gpu in enumerate(slots):
        env = dict(os.environ)
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = gpu
            env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
            if workers_per_gpu > 1:
                env.setdefault(
                    "XLA_PYTHON_CLIENT_MEM_FRACTION", f"{0.9 / workers_per_gpu:.2f}"
                )
        log = open(study_dir / f"worker{i}.log", "a")  # noqa: SIM115 (closed in wait)
        where = f"GPU {gpu}" if gpu is not None else "CPU"
        print(f"worker {i} on {where}, log {log.name}")
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        procs.append((proc, log))
    print("command:", " ".join(cmd), flush=True)
    return procs


def wait_workers(procs, status=None, status_every: float = 600.0) -> list[int]:
    """Wait for all workers; call ``status()`` every ``status_every`` seconds.

    Ctrl-C stops all workers (the running trials end as FAIL in the study).
    """
    last = time.time()
    try:
        while any(p.poll() is None for p, _ in procs):
            time.sleep(2.0)
            if status is not None and time.time() - last >= status_every:
                last = time.time()
                status()
    except KeyboardInterrupt:
        print("\nstopping workers ...", flush=True)
        for p, _ in procs:
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
        for p, _ in procs:
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                p.kill()
    finally:
        for _, log in procs:
            log.close()
    return [p.wait() for p, _ in procs]


def load_study(study_dir: Path, study_name: str, storage: str = ""):
    import optuna

    from hex_rl.hpo.storage import make_storage

    url = storage or str(study_dir / "optuna.journal")
    return optuna.load_study(study_name=study_name, storage=make_storage(url))


def status_line(study) -> str:
    from collections import Counter

    counts = Counter(t.state.name for t in study.get_trials(deepcopy=False))
    parts = [f"{k.lower()} {v}" for k, v in sorted(counts.items())]
    done = [t for t in study.get_trials(deepcopy=False) if t.value is not None]
    if done:
        best = max(done, key=lambda t: t.value)
        parts.append(f"best {best.value:.3f} (trial {best.number})")
    return time.strftime("%H:%M ") + ", ".join(parts)


def print_summary(study, study_dir: Path, top: int = 10) -> None:
    """Top trials, where their files are, and how to look at the study."""
    from hex_rl.hpo.run import write_summary

    write_summary(study, study_dir)
    print("\n" + status_line(study))
    done = sorted(
        (t for t in study.get_trials(deepcopy=False) if t.value is not None),
        key=lambda t: -t.value,
    )
    if done:
        print(f"\ntop {min(top, len(done))} trials:")
        for t in done[:top]:
            ckpts = sorted((study_dir / f"trial_{t.number:04d}").glob("*.eqx"))
            best = ckpts[-1].name if ckpts else "-"
            params = ", ".join(
                f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}"
                for k, v in t.params.items()
            )
            print(f"  #{t.number:<4d} {t.value:.3f}  {best}  {params}")
    print(f"\nall trials, best first: {study_dir / 'summary.json'}")
    print(f"dashboard: optuna-dashboard {study_dir / 'optuna.journal'}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--cost-model",
        default="cost_model.json",
        help="JSON from hex_rl.hpo.cost (default: the MacBook Air M4 fit in the repo)",
    )
    p.add_argument("--study", default="round1")
    p.add_argument("--run-dir", default="runs")
    p.add_argument(
        "--storage", default="", help="default <run-dir>/<study>/optuna.journal"
    )
    p.add_argument("--trials", type=int, default=300, help="total for the round")
    p.add_argument(
        "--gpus", default="auto", help='comma-separated ids, or "auto" (all visible)'
    )
    p.add_argument(
        "--workers-per-gpu",
        type=int,
        default=4,
        help="trials run at once per GPU (splits its memory). Small 7x7 trials "
        "leave a GPU mostly idle, so packing several is the main speed-up; raise "
        "it while nvidia-smi shows spare utilisation and the CPU keeps up",
    )
    p.add_argument(
        "--cpu-workers",
        type=int,
        default=0,
        help="run on CPU with this many workers when there is no GPU (dry runs)",
    )
    p.add_argument("--wandb-project", default="hex-rl", help='"" = no W&B')
    p.add_argument("--wandb-entity", default="lgevers-ai")
    p.add_argument("--wandb-tags", default="")
    p.add_argument("--status-every", type=float, default=600.0, help="seconds")
    args, passthrough = p.parse_known_args(argv)

    gpus = detect_gpus() if args.gpus == "auto" else args.gpus.split(",")
    gpus = [g for g in gpus if g]
    if not gpus and not args.cpu_workers:
        sys.exit(
            "no GPU found (nvidia-smi / CUDA_VISIBLE_DEVICES); pass --gpus, "
            "or --cpu-workers N for a CPU dry run"
        )
    n_workers = len(gpus) * args.workers_per_gpu if gpus else args.cpu_workers
    per_worker = math.ceil(args.trials / n_workers)

    study_dir = Path(args.run_dir) / args.study
    study_dir.mkdir(parents=True, exist_ok=True)
    run_args = [
        "--cost-model", args.cost_model,
        "--study", args.study,
        "--run-dir", args.run_dir,
        "--trials", str(per_worker),
        "--wandb-project", args.wandb_project,
        "--wandb-entity", args.wandb_entity,
        "--wandb-tags", args.wandb_tags,
    ]  # fmt: skip
    if args.storage:
        run_args += ["--storage", args.storage]
    run_args += passthrough
    print(
        f"study {args.study!r}: {n_workers} worker(s) x {per_worker} trials, "
        f"data in {study_dir}"
    )

    t0 = time.time()
    procs = start_workers(run_args, study_dir, gpus, args.workers_per_gpu, n_workers)

    def status():
        try:
            print(
                status_line(load_study(study_dir, args.study, args.storage)), flush=True
            )
        except KeyError as e:  # the study may not exist for the first seconds
            print(f"status unavailable: {e}", flush=True)

    codes = wait_workers(procs, status, args.status_every)
    print(
        f"workers finished after {(time.time() - t0) / 3600:.2f} h, exit codes {codes}"
    )
    try:
        print_summary(load_study(study_dir, args.study, args.storage), study_dir)
    except KeyError as e:
        print(f"no summary: {e}")
    if any(codes):
        print(f"a worker failed; see {study_dir}/worker*.log")
        sys.exit(1)


if __name__ == "__main__":
    main()
