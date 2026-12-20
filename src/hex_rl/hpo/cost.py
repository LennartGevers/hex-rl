"""CPU cost model: how many seconds would this config take on the target CPU?

GPU trials run against a *simulated* clock: each self-play move and each
gradient step adds the CPU seconds the cost model predicts for it, and the
trial stops at the budget (4 h = 14,400 s). Real GPU wall time is ignored.

The model is linear in work, measured in network FLOPs (from XLA's own
cost analysis, so it works for any architecture):

    t_move  = a_move  + b_move  * batch * (sims + 1) * flops_per_eval
    t_train = a_train + b_train * batch * flops_per_eval

Calibrate once on the target CPU::

    uv run python -m hex_rl.hpo.cost --out cost_model.json

GUESS: one linear fit per machine is accurate enough (in a first check on a
4-core container, 6x the FLOPs gave 6.4x the time). Validate it on the real
4-hour runs and refit if proxy and real results disagree.
"""

import argparse
import dataclasses
import json
import platform
import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np


@dataclasses.dataclass
class CostModel:
    a_move: float
    b_move: float
    a_train: float
    b_train: float
    machine: str = ""

    def move_seconds(self, batch: int, sims: int, flops: float) -> float:
        """One batched search step: ``batch`` games each make one move."""
        return self.a_move + self.b_move * batch * (sims + 1) * flops

    def train_seconds(self, batch: int, flops: float) -> float:
        return self.a_train + self.b_train * batch * flops

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(dataclasses.asdict(self), indent=2))

    @classmethod
    def load(cls, path) -> CostModel:
        return cls(**json.loads(Path(path).read_text()))


def forward_flops(model, obs_shape) -> float:
    """FLOPs of one unbatched forward pass, from XLA's cost analysis."""
    x = jnp.zeros(obs_shape, jnp.bool_)
    params, static = eqx.partition(model, eqx.is_array)
    compiled = (
        jax.jit(lambda p, o: eqx.combine(p, static)(o)).lower(params, x).compile()
    )
    ca = compiled.cost_analysis()
    if isinstance(ca, list):  # older jax returns a list of dicts
        ca = ca[0]
    return float(ca.get("flops", 0.0))


class SimClock:
    """Accumulates simulated CPU seconds for one training run."""

    def __init__(self, cost: CostModel, flops: float, budget_s: float):
        self.cost, self.flops, self.budget_s = cost, flops, budget_s
        self.seconds = 0.0

    def add_selfplay(self, moves: int, batch: int, sims: int) -> None:
        self.seconds += moves * self.cost.move_seconds(batch, sims, self.flops)

    def add_train(self, steps: int, batch: int) -> None:
        self.seconds += steps * self.cost.train_seconds(batch, self.flops)

    @property
    def fraction(self) -> float:
        return self.seconds / self.budget_s

    @property
    def done(self) -> bool:
        return self.seconds >= self.budget_s


def _time(fn, *args, repeats: int = 3) -> float:
    jax.block_until_ready(fn(*args))  # compile
    t = time.perf_counter()
    for _ in range(repeats):
        jax.block_until_ready(fn(*args))
    return (time.perf_counter() - t) / repeats


def calibrate(
    board_size: int = 7,
    widths=(16, 32, 64),
    depths=(2, 4, 6),
    batches=(32, 64, 128),
    sims=(4, 16),
    train_batches=(128, 256),
) -> CostModel:
    """Time search and train steps over a grid of networks and fit the model."""
    import optax

    from hex_rl.env import make_env
    from hex_rl.network import Network
    from hex_rl.replay import Sample
    from hex_rl.selfplay import make_selfplay
    from hex_rl.train import make_train_step

    env = make_env(board_size)
    obs_shape = env.observation_shape
    move_rows, train_rows = [], []
    for w in widths:
        for d in depths:
            model = Network(
                board_size,
                channels=w,
                num_blocks=d,
                in_channels=obs_shape[-1],
                key=jax.random.PRNGKey(0),
            )
            f = forward_flops(model, obs_shape)
            for b in batches:
                for s in sims:
                    # Time the real self-play rollout (search + env step + targets).
                    steps = 8
                    selfplay = make_selfplay(env, b, steps, s)
                    t = (
                        _time(
                            lambda m, k, sp=selfplay: sp(m, k)[1],
                            model,
                            jax.random.PRNGKey(2),
                        )
                        / steps
                    )
                    move_rows.append((b * (s + 1) * f, t))
                    print(
                        f"move  w{w:3d} d{d} b{b:4d} sims{s:3d}: {t * 1e3:8.1f} ms",
                        flush=True,
                    )
            opt = optax.adamw(1e-3)
            step = make_train_step(opt, 1.0)
            opt_state = opt.init(eqx.filter(model, eqx.is_array))
            for b in train_batches:
                batch = Sample(
                    np.zeros((b, *obs_shape), bool),
                    np.full((b, env.num_actions), 1.0 / env.num_actions, np.float32),
                    np.zeros((b,), np.float32),
                )
                t = _time(
                    lambda m, o, bt, st=step: st(m, o, bt)[2]["loss"],
                    model,
                    opt_state,
                    batch,
                )
                train_rows.append((b * f, t))
                print(
                    f"train w{w:3d} d{d} b{b:4d}:          {t * 1e3:8.1f} ms",
                    flush=True,
                )

    def fit(rows):
        x, y = np.array(rows).T
        A = np.stack([np.ones_like(x), x], 1)
        (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
        return max(float(a), 0.0), float(b)

    a_m, b_m = fit(move_rows)
    a_t, b_t = fit(train_rows)
    machine = f"{platform.platform()} | {platform.processor()} | jax {jax.__version__}"
    return CostModel(a_m, b_m, a_t, b_t, machine=machine)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(
        description="Calibrate the CPU cost model on this machine"
    )
    p.add_argument("--out", default="cost_model.json")
    p.add_argument("--board-size", type=int, default=7)
    p.add_argument("--quick", action="store_true", help="tiny grid, for a smoke test")
    args = p.parse_args(argv)
    kw = (
        {
            "widths": (16, 32),
            "depths": (1, 2),
            "batches": (16,),
            "sims": (2,),
            "train_batches": (32,),
        }
        if args.quick
        else {}
    )
    cm = calibrate(args.board_size, **kw)
    cm.save(args.out)
    print(json.dumps(dataclasses.asdict(cm), indent=2))


if __name__ == "__main__":
    main()
