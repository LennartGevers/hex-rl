"""What `python tournament.py` runs: every agent against every other, then a table."""

import argparse

from .agents import board_of, make_agent
from .evaluate import play, print_table, summarize


def main(description: str = ""):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("agents", nargs="+", help="random, path, bridge, network files, or package.module:factory (e.g. a JAX agent)")
    parser.add_argument("--games", type=int, default=1000, help="per pairing, half with each colour")
    parser.add_argument("--opening", type=int, default=2, help="random stones at the start of a game")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="networks: 0 = best-scored move, 1 = sample from the softmax of the scores")
    parser.add_argument("--size", type=int, default=5, help="board size if only bots play (a network knows its own)")
    parser.add_argument("--device", default="cpu", help="cuda if you have a GPU")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if len(args.agents) < 2:
        parser.error("a tournament needs at least two agents")

    cfg = board_of(args.agents, args.size)
    print(f"{cfg.size} x {cfg.size} board, {args.games} games per pairing, {args.opening} random opening stones")
    agents = [make_agent(a, cfg, args.device, args.temperature) for a in args.agents]
    ctrl, winner = play(cfg, agents, args.games, args.device, args.seed, args.opening)
    print_table(args.agents, *summarize(ctrl, winner, len(agents)))
