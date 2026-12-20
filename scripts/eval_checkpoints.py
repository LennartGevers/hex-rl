"""Play every checkpoint of a run against hexlib opponents, in colour-exchanged pairs.

    cd hex && ../.venv/bin/python ../scripts/eval_checkpoints.py ../runs/baseline7 \
        --opponents bridge opponents/medium7.pt opponents/strong7.pt --sims 0 16

Agent "sims 0" = raw policy argmax; "sims N" = greedy Gumbel MCTS with N
simulations (the same search as self-play, gumbel_scale 0). Appends one JSON
line per (checkpoint, sims, opponent) to ``<run>/eval.jsonl``.
"""

import argparse
import json
import re
import time
from pathlib import Path

import equinox as eqx
import jax

from hex_rl.env import make_env
from hex_rl.hexlib_adapter import JaxAgent
from hex_rl.selfplay import run_search
from hex_rl.simple_agents import make_greedy_act
from hex_rl.train import Config, load_checkpoint
from hexlib.agents import make_agent
from hexlib.evaluate import play, summarize
from hexlib.game import HexConfig


def make_search_act(model, size: int, sims: int):
    env = make_env(size)

    @eqx.filter_jit
    def act(model, state, key):
        return run_search(model, env, state, key, sims, gumbel_scale=0.0).action

    return lambda state, key: act(model, state, key)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--opponents", nargs="+", default=["bridge", "opponents/medium7.pt", "opponents/strong7.pt"])
    p.add_argument("--sims", type=int, nargs="+", default=[0, 16])
    p.add_argument("--games", type=int, default=200)
    p.add_argument("--opening", type=int, default=2)
    p.add_argument("--every", type=int, default=1, help="evaluate every k-th checkpoint")
    a = p.parse_args()
    run = Path(a.run)
    cfg = Config.load(run / "config.json")
    hcfg = HexConfig(size=cfg.board_size)
    done = set()
    log = run / "eval.jsonl"
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            done.add((r["iteration"], r["sims"], r["opponent"]))
    ckpts = sorted(run.glob("model_*.eqx"))[:: a.every]
    opps = {o: make_agent(o, hcfg) for o in a.opponents}
    with open(log, "a") as f:
        for ck in ckpts:
            it = int(re.search(r"_(\d+)\.eqx$", ck.name).group(1))
            model = load_checkpoint(ck, cfg)
            for sims in a.sims:
                act = make_greedy_act(model) if sims == 0 else make_search_act(model, cfg.board_size, sims)
                agent = JaxAgent(act, cfg.board_size, name=f"it{it}-s{sims}")
                for name, opp in opps.items():
                    if (it, sims, name) in done:
                        continue
                    t = time.time()
                    stats, _ = summarize(*play(hcfg, [agent, opp], a.games, seed=0, opening=a.opening), 2)
                    s = stats[0]
                    r = dict(iteration=it, sims=sims, opponent=name, games=s["games"], win=s["win"],
                             win_se=s["win_se"], red=s["red"], blue=s["blue"], seconds=time.time() - t)
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                    print(r, flush=True)


if __name__ == "__main__":
    main()
