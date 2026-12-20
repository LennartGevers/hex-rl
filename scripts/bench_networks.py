"""Parameter count and CPU speed of the network options on 7x7.

    uv run python scripts/bench_networks.py [--threads N]

Measures (1) a jitted forward pass on a batch of observations and (2) one
batched Gumbel-MuZero search step, which is what self-play spends its time on.
"""

import argparse
import os
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument(
    "--threads", type=int, default=0, help="limit XLA CPU threads (0 = all)"
)
parser.add_argument("--batch", type=int, default=64)
parser.add_argument("--sims", type=int, default=16)
args = parser.parse_args()
if args.threads:
    os.environ["XLA_FLAGS"] = (
        f"--xla_cpu_multi_thread_eigen={'false' if args.threads == 1 else 'true'} "
        f"intra_op_parallelism_threads={args.threads}"
    )

import equinox as eqx
import jax
import numpy as np

from hex_rl.env import make_env
from hex_rl.network import make_network
from hex_rl.selfplay import run_search

CANDIDATES = [
    ("resnet", {"channels": 32, "num_blocks": 4}),
    ("resnet", {"channels": 64, "num_blocks": 4}),  # train.py default
    ("resnet", {"channels": 64, "num_blocks": 6}),  # Network default
    ("transformer", {"d_model": 32, "num_layers": 4, "num_heads": 4}),
    ("transformer", {"d_model": 64, "num_layers": 2, "num_heads": 4}),
    ("transformer", {"d_model": 64, "num_layers": 4, "num_heads": 4}),  # default
    ("transformer", {"d_model": 96, "num_layers": 4, "num_heads": 4}),
]


def timeit(fn, *a, reps=20):
    jax.block_until_ready(fn(*a))  # compile
    jax.block_until_ready(fn(*a))
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        jax.block_until_ready(fn(*a))
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def main():
    env = make_env(7)
    key = jax.random.PRNGKey(0)
    state = jax.vmap(env.init)(jax.random.split(key, args.batch))
    # a mid-game position: play 10 random moves
    for k in jax.random.split(key, 10):
        logits = jax.numpy.where(state.legal_action_mask, 0.0, -jax.numpy.inf)
        state = jax.vmap(env.step)(state, jax.random.categorical(k, logits))
    obs = state.observation

    print(
        f"{jax.devices()[0].device_kind}, batch {args.batch}, {args.sims} sims, threads {args.threads or 'all'}"
    )
    print(
        f"{'network':<42} {'params':>8} {'fwd ms':>8} {'pos/s':>8} {'search ms':>10} {'moves/s':>8}"
    )
    for kind, kw in CANDIDATES:
        net = make_network(kind, 7, key=key, **kw)
        n_params = sum(
            x.size for x in jax.tree_util.tree_leaves(eqx.filter(net, eqx.is_array))
        )
        fwd = eqx.filter_jit(lambda m, o: jax.vmap(m)(o))
        t_fwd = timeit(fwd, net, obs)
        search = eqx.filter_jit(
            lambda m, s, k: run_search(m, env, s, k, args.sims).action
        )
        t_s = timeit(search, net, state, key, reps=5)
        name = f"{kind} " + " ".join(f"{k}={v}" for k, v in kw.items())
        print(
            f"{name:<42} {n_params:>8,} {t_fwd * 1e3:>8.2f} {args.batch / t_fwd:>8.0f}"
            f" {t_s * 1e3:>10.1f} {args.batch / t_s:>8.0f}",
            flush=True,
        )


if __name__ == "__main__":
    sys.exit(main())
