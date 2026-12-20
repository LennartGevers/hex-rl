"""Optuna study: train each sampled config under the simulated 4-hour CPU clock.

    uv sync --extra hpo
    uv run python -m hex_rl.hpo.cost --out cost_model.json          # on the MacBook Air
    uv run python -m hex_rl.hpo.run --cost-model cost_model.json \\
        --storage sqlite:///hpo.db --study round1 --trials 300          # on each GPU worker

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

from hex_rl.hpo import space
from hex_rl.hpo.cost import CostModel, SimClock, forward_flops

RUNGS = (1 / 16, 1 / 4, 1.0)  # fractions of the budget where trials are scored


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
):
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
                if state["rung"] < len(RUNGS) and trial.should_prune():
                    raise optuna.TrialPruned()
            return clock.done

        train(cfg, callback=callback, verbose=False)
        return state["score"]

    return objective


def main(argv=None) -> None:
    import optuna

    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--cost-model", required=True, help="JSON from hex_rl.hpo.cost")
    p.add_argument("--storage", default="sqlite:///hpo.db")
    p.add_argument("--study", default="round1")
    p.add_argument("--trials", type=int, default=100, help="trials for this worker")
    p.add_argument(
        "--budget-s",
        type=float,
        default=4 * 3600,
        help="simulated CPU seconds per trial",
    )
    p.add_argument("--eval-games", type=int, default=128)
    p.add_argument("--eval-simulations", type=int, default=16)
    p.add_argument("--opponents", default="one_ply", help="comma-separated, every rung")
    p.add_argument(
        "--final-opponents",
        default="bridge,strong7",
        help="comma-separated, added at the final rung only; hexlib bots or networks "
        "(needs `uv sync --extra hexlib`); empty string = none",
    )
    p.add_argument(
        "--base",
        default="{}",
        help="JSON dict of fixed Config overrides (win over sampled values)",
    )
    args = p.parse_args(argv)

    study = optuna.create_study(
        study_name=args.study,
        storage=args.storage,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            multivariate=True, group=True, constant_liar=True
        ),
        # Rungs at budget/16, /4, /1 (= RUNGS); keep the top quarter at each rung.
        pruner=optuna.pruners.SuccessiveHalvingPruner(
            min_resource=int(args.budget_s * RUNGS[0]),
            reduction_factor=4,
            min_early_stopping_rate=0,
        ),
    )
    objective = make_objective(
        CostModel.load(args.cost_model),
        budget_s=args.budget_s,
        opponents=tuple(args.opponents.split(",")),
        final_opponents=tuple(o for o in args.final_opponents.split(",") if o),
        eval_games=args.eval_games,
        eval_simulations=args.eval_simulations,
        base=json.loads(args.base),
    )
    study.optimize(objective, n_trials=args.trials)
    print("best", study.best_value, study.best_params)


if __name__ == "__main__":
    main()
