"""Optuna study: train each sampled config under the simulated 4-hour CPU clock.

    uv sync --extra hpo
    uv run python -m hex_rl.hpo.cost --out cost_model.json          # on the MacBook Air
    uv run python -m hex_rl.hpo.run --cost-model cost_model.json \\
        --study round1 --trials 300 --wandb-project hex-rl           # on each GPU worker

Data goes to ``runs/<study>/`` (see ``hex_rl.hpo.storage``): the Optuna study
as a journal file, and per trial a folder with config.json, metrics.jsonl and
the best few checkpoints. Curves go to W&B when ``--wandb-project`` is set.
Several workers (processes, GPUs) can share one study through the storage.
Pin a worker to a GPU with CUDA_VISIBLE_DEVICES; to pack several small
trials on one 4090, start several workers with
XLA_PYTHON_CLIENT_MEM_FRACTION=0.12 each.

Each trial:
  1. samples Config overrides (``space.suggest``),
  2. trains with ``hex_rl.train`` (the Python API with a callback),
  3. after every iteration, advances the simulated CPU clock by the cost of
     that iteration's self-play moves and gradient steps,
  4. at the rungs (fractions of the budget) scores the model against the
     anchors and reports to Optuna, which may prune the trial,
  5. stops when the simulated clock reaches the budget; the final score is
     the objective (maximised).
"""

import argparse
import dataclasses
import json
import time
from pathlib import Path

from hex_rl.hpo import space
from hex_rl.hpo.cost import CostModel, SimClock, forward_flops
from hex_rl.hpo.storage import TrialStore, WandbLogger, make_storage

# Fractions of the budget where trials are scored. The pruner's rungs grow by
# the reduction factor (4): 1/32 -> 1/8 -> 1/2, then the full budget. A cheap
# first rung matters most: most trials stop there (round 1, 2026-12-20: with
# the first rung at 1/16 trials were far too expensive on the GPUs).
RUNGS = (1 / 32, 1 / 8, 1 / 2, 1.0)


def _train_api():
    """The Python training API (``hex_rl.train`` with ``callback``)."""
    from hex_rl.train import Config, train

    return Config, train


def make_objective(
    cost: CostModel,
    budget_s: float = 4 * 3600,
    opponents=("one_ply",),
    eval_games: int = 128,
    eval_simulations: int = 16,
    base: dict | None = None,
    final_opponents=(),
    train_api=None,
    scorer=None,
    run_dir: str | Path | None = None,
    keep_checkpoints: int = 2,
    wandb: WandbLogger | None = None,
):
    """The Optuna objective.

    ``run_dir`` (e.g. ``runs/round1``) turns on per-trial folders with config,
    metrics and the best ``keep_checkpoints`` checkpoints; ``wandb`` logs each
    trial as one W&B run. Both are optional, so tests can run without them.
    """
    import optuna

    from hex_rl.env import make_env
    from hex_rl.hpo.evaluate import score as default_scorer

    Config, train = (train_api or _train_api)()
    scorer = scorer or default_scorer
    fields = [f.name for f in dataclasses.fields(Config)]

    def objective(trial: optuna.Trial) -> float:
        overrides = space.suggest(trial, fields)
        overrides.update(base or {})  # fixed overrides win over sampled values
        overrides.update(
            iterations=10**9,  # stopped by the simulated clock
            eval_every=10**9,  # we score at the rungs instead
            checkpoint_dir="",
            seed=trial.number,
        )
        overrides = {k: v for k, v in overrides.items() if k in fields}
        cfg = Config.from_dict(overrides)
        env = make_env(cfg.board_size)
        steps = cfg.selfplay_steps or 2 * (cfg.board_size**2 + 1)
        state = {"clock": None, "rung": 0, "last_train_steps": 0, "score": 0.0}
        store = TrialStore(run_dir, trial.number, keep_checkpoints) if run_dir else None
        logger = wandb or WandbLogger()
        if store is not None:
            store.save_config(cfg)
            store.update_info(study=trial.study.study_name, params=trial.params)
            trial.set_user_attr("run_dir", str(store.dir))
        run_id = logger.start(
            name=f"{trial.study.study_name}-t{trial.number:04d}",
            config={
                **dataclasses.asdict(cfg),
                "trial": trial.number,
                "params": trial.params,
            },
            out_dir=store.dir if store is not None else Path("."),
        )
        if run_id:
            trial.set_user_attr("wandb_run_id", run_id)
            if store is not None:
                store.update_info(wandb_run_id=run_id)
        wall0 = time.time()

        def callback(iteration, model, metrics):
            if state["clock"] is None:
                flops = forward_flops(model, env.observation_shape)
                state["clock"] = SimClock(
                    cost,
                    flops,
                    budget_s,
                    features=getattr(cfg, "use_features", False),
                    prune=getattr(cfg, "prune_dead_cells", False),
                    aux=getattr(cfg, "aux_distance_weight", 0) > 0
                    or getattr(cfg, "aux_chain_weight", 0) > 0,
                )
                trial.set_user_attr("flops_per_eval", flops)
            clock = state["clock"]
            clock.add_selfplay(steps, cfg.selfplay_batch, cfg.num_simulations)
            ts = int(metrics.get("train_steps", 0))
            clock.add_train(ts - state["last_train_steps"], cfg.train_batch)
            state["last_train_steps"] = ts
            wall = time.time() - wall0
            record = {
                **metrics,
                "sim_cpu_s": clock.seconds,
                "budget_fraction": clock.fraction,
                "wall_s": wall,
            }
            if metrics.get("selfplay_s"):
                record["moves_per_s"] = (
                    steps * cfg.selfplay_batch / metrics["selfplay_s"]
                )
            while state["rung"] < len(RUNGS) and clock.fraction >= RUNGS[state["rung"]]:
                final = state["rung"] == len(RUNGS) - 1
                # The final rung adds the stronger (slower) anchors.
                opps = tuple(opponents) + (tuple(final_opponents) if final else ())
                s = scorer(
                    model,
                    env,
                    opps,
                    eval_games,
                    eval_simulations,
                    seed=trial.number,
                    prune=getattr(cfg, "prune_dead_cells", False),
                )
                state["score"] = s["mean"]
                step = int(RUNGS[state["rung"]] * budget_s)
                trial.report(s["mean"], step)
                trial.set_user_attr(f"score_at_{step}s", s)
                trial.set_user_attr("games_at_" + str(step), metrics.get("games"))
                state["rung"] += 1
                record["score"] = s["mean"]
                record["rung"] = state["rung"]
                record.update(
                    {f"score/{k}": v for k, v in s.items() if isinstance(v, float)}
                )
                if store is not None:
                    name = f"model_rung{state['rung']}_{step:05d}s.eqx"
                    store.save_checkpoint(model, name, s["mean"])
                    store.update_info(score=s["mean"], rung=state["rung"])
                logger.summary(score=s["mean"], rung=state["rung"])
                if state["rung"] < len(RUNGS) and trial.should_prune():
                    _log(record, iteration)
                    raise optuna.TrialPruned()
            _log(record, iteration)
            return clock.done

        def _log(record, iteration):
            if store is not None:
                store.log(record)
            logger.log(record, step=iteration)

        status = "FAIL"
        try:
            train(cfg, callback=callback, verbose=False)
            status = "COMPLETE"
        except optuna.TrialPruned:
            status = "PRUNED"
            raise
        finally:
            if store is not None:
                store.update_info(
                    state=status, score=state["score"], wall_s=time.time() - wall0
                )
            logger.finish(status)
        return state["score"]

    return objective


def _final_opponents(spec: str) -> tuple[str, ...]:
    """Parse an opponent list; drop hexlib anchors (with a warning) if torch
    is missing, so a worker without the hexlib extra still runs."""
    from hex_rl.hpo.evaluate import JAX_OPPONENTS

    names = tuple(o for o in spec.split(",") if o)
    if any(n not in JAX_OPPONENTS for n in names):
        try:
            import torch  # noqa: F401
        except ImportError:
            print(
                f"WARNING: opponents {spec} need torch (`uv sync --extra hexlib`);"
                " scoring without the hexlib ones"
            )
            names = tuple(n for n in names if n in JAX_OPPONENTS)
    return names


def main(argv=None) -> None:
    import optuna

    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--cost-model", required=True, help="JSON from hex_rl.hpo.cost")
    p.add_argument("--study", default="round1")
    p.add_argument(
        "--run-dir",
        default="runs",
        help="data root; the study's folder is <run-dir>/<study>",
    )
    p.add_argument(
        "--storage",
        default="",
        help="Optuna storage (default <run-dir>/<study>/optuna.journal; "
        "also sqlite:///x.db or a *.journal path)",
    )
    p.add_argument(
        "--keep-checkpoints", type=int, default=2, help="best N kept per trial"
    )
    p.add_argument(
        "--wandb-project", default="", help="W&B project; empty = no W&B logging"
    )
    p.add_argument("--wandb-entity", default="", help="W&B entity (team or user)")
    p.add_argument("--wandb-tags", default="", help="comma-separated W&B tags")
    p.add_argument("--trials", type=int, default=100, help="trials for this worker")
    p.add_argument(
        "--budget-s",
        type=float,
        default=4 * 3600,
        help="simulated CPU seconds per trial",
    )
    p.add_argument("--eval-games", type=int, default=128)
    p.add_argument("--eval-simulations", type=int, default=16)
    p.add_argument(
        "--opponents",
        default="one_ply,path_bridge,strong7",
        help="comma-separated, every rung; the score is their mean. one_ply alone "
        "saturated at 1.0 within minutes in round 1 (2026-12-20), so the pruner "
        "could not rank trials; path_bridge grades early rungs, strong7 (Lenny's "
        "baseline, needs the hexlib extra) grades later ones",
    )
    p.add_argument(
        "--final-opponents",
        default="bridge",
        help="comma-separated, added at the final rung only; hexlib bots or networks "
        "(needs `uv sync --extra hexlib`); empty string = none",
    )
    p.add_argument(
        "--base",
        default="{}",
        help="JSON dict of fixed Config overrides (win over sampled values)",
    )
    args = p.parse_args(argv)
    study_dir = Path(args.run_dir) / args.study
    study_dir.mkdir(parents=True, exist_ok=True)
    storage = make_storage(args.storage or str(study_dir / "optuna.journal"))

    study = optuna.create_study(
        study_name=args.study,
        storage=storage,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            multivariate=True, group=True, constant_liar=True
        ),
        # Rungs at budget/32, /8, /2 (= RUNGS[:-1]); keep the top quarter at each.
        # A study started with other rungs should not be resumed: start a new one.
        pruner=optuna.pruners.SuccessiveHalvingPruner(
            min_resource=int(args.budget_s * RUNGS[0]),
            reduction_factor=4,
            min_early_stopping_rate=0,
        ),
    )
    objective = make_objective(
        CostModel.load(args.cost_model),
        budget_s=args.budget_s,
        opponents=_final_opponents(args.opponents),
        final_opponents=_final_opponents(args.final_opponents),
        eval_games=args.eval_games,
        eval_simulations=args.eval_simulations,
        base=json.loads(args.base),
        run_dir=study_dir,
        keep_checkpoints=args.keep_checkpoints,
        wandb=WandbLogger(
            args.wandb_project,
            args.wandb_entity,
            group=args.study,
            tags=tuple(t for t in args.wandb_tags.split(",") if t),
        ),
    )
    study.optimize(objective, n_trials=args.trials)
    write_summary(study, study_dir)
    print("best", study.best_value, study.best_params)


def write_summary(study, study_dir: Path) -> None:
    """``<study_dir>/summary.json``: every finished trial, best first."""
    import optuna

    rows = [
        {
            "trial": t.number,
            "state": t.state.name,
            "value": t.value,
            "params": t.params,
            "run_dir": t.user_attrs.get("run_dir"),
            "wandb_run_id": t.user_attrs.get("wandb_run_id"),
        }
        for t in study.get_trials(deepcopy=False)
        if t.state != optuna.trial.TrialState.RUNNING
    ]
    rows.sort(key=lambda r: -1e9 if r["value"] is None else -r["value"])
    (study_dir / "summary.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
