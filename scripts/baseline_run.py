"""Baseline: train with the default Config for a wall-clock budget, log history.

    uv run python scripts/baseline_run.py --hours 2 --out runs/baseline7

Writes ``<out>/history.jsonl`` (one line per iteration, flushed as it goes),
``<out>/config.json`` and checkpoints every ``--ckpt-every`` iterations.
The training algorithm is the unmodified ``hex_rl.train.train``.
"""

import argparse
import json
from pathlib import Path

from hex_rl.train import Config, train


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hours", type=float, default=2.0)
    p.add_argument("--out", default="runs/baseline7")
    p.add_argument("--ckpt-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hist = open(out / "history.jsonl", "w")

    def cb(it, model, metrics):
        hist.write(json.dumps(metrics) + "\n")
        hist.flush()

    cfg = Config(
        seed=a.seed,
        iterations=100_000,
        time_budget_s=a.hours * 3600,
        eval_every=a.ckpt_every,
        checkpoint_dir=str(out),
    )
    train(cfg, callback=cb)


if __name__ == "__main__":
    main()
