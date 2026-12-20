"""Let agents play against each other and count who wins.

Moving first is a big advantage in Hex, and networks that always play their
best move would repeat the same game for ever. So a match is played in pairs:
a few random stones are put on the board (the "opening"), and that position
is played twice, with the colours exchanged the second time. An agent only
gets ahead by doing better than the opponent on both sides of the same
position.
"""

from __future__ import annotations

import torch

from .agents import Agent
from .game import BLUE, RED, HexConfig
from .vec_game import VecHex


@torch.no_grad()
def play(cfg: HexConfig, agents: list[Agent], n_games: int, device="cpu", seed=None,
         opening: int = 2):
    """Every pair of agents plays `n_games` games: n_games / 2 openings, each with both colours.

    Returns (ctrl [G, 2], winner [G]): ctrl[g, RED] and ctrl[g, BLUE] are the
    indices (into `agents`) of the two players of game g, winner[g] is RED or
    BLUE. Game g and game g + G/2 are the same opening with colours exchanged.
    All pairings play the same openings.
    """
    K, half = len(agents), n_games // 2
    pairs = torch.tensor([(i, j) for i in range(K) for j in range(i + 1, K)], device=device)
    first = pairs.repeat_interleave(half, 0)  # agent i is RED, agent j is BLUE ...
    ctrl = torch.cat([first, first.flip(1)])  # ... and the other way round
    env = VecHex(cfg, len(ctrl), device, seed)
    for _ in range(opening):
        env.step(env.random_moves()[:half].repeat(2 * len(pairs)), absolute=True)
    while not env.done.all():
        obs = env.observe()
        who = ctrl.gather(1, env.player[:, None]).squeeze(1)
        who[env.done] = -1
        moves = torch.zeros(len(ctrl), dtype=torch.long, device=env.device)
        for k, agent in enumerate(agents):
            idx = (who == k).nonzero().squeeze(1)
            if idx.numel():
                moves[idx] = agent.act(obs[idx])
        env.step(moves)
    return ctrl, env.winner


def summarize(ctrl: torch.Tensor, winner: torch.Tensor, n_agents: int):
    """(stats, pair): per agent a dict with games, win rate, its standard error
    and the win rates as RED and as BLUE; pair[i][j] is the win rate of agent
    i against agent j.

    The standard error treats the two games of an opening as ONE observation
    (0, 1/2 or 1 point), because they are far from independent.
    """
    won = torch.stack([winner == RED, winner == BLUE], 1).float()  # [G, 2] did that colour win?
    half = len(winner) // 2
    a, b = ctrl[:half, RED], ctrl[:half, BLUE]  # a: RED in the first game, BLUE in the second
    points = (won[:half, RED] + won[half:, BLUE]) / 2  # of a, per opening; b gets 1 - points
    stats = []
    pair = [[float("nan")] * n_agents for _ in range(n_agents)]
    for k in range(n_agents):
        mine = torch.cat([points[a == k], 1 - points[b == k]])
        n = max(len(mine), 1)
        stats.append(dict(games=2 * len(mine), win=mine.mean().item(),
                          win_se=(mine.std() / n ** 0.5).item() if n > 1 else float("nan"),
                          red=won[:, RED][ctrl[:, RED] == k].mean().item(),
                          blue=won[:, BLUE][ctrl[:, BLUE] == k].mean().item()))
        for j in range(n_agents):
            if ((a == k) & (b == j)).any() or ((a == j) & (b == k)).any():
                pair[k][j] = torch.cat([points[(a == k) & (b == j)],
                                        1 - points[(a == j) & (b == k)]]).mean().item()
    return stats, pair


def win_rate(cfg: HexConfig, agent: Agent, opponent: Agent, n_games: int, device="cpu", seed=None,
             opening: int = 2) -> float:
    """Share of games `agent` wins against `opponent` (half of them with each colour)."""
    return summarize(*play(cfg, [agent, opponent], n_games, device, seed, opening), 2)[0][0]["win"]


def print_table(names: list[str], stats: list[dict], pair: list[list[float]]) -> None:
    order = sorted(range(len(names)), key=lambda k: -stats[k]["win"])
    width = max(len(n) for n in names) + 3
    print(f"{'agent':<{width}}  {'games':>6}  {'win %':>11}  {'as red':>6}  {'as blue':>7}   win % against")
    print(" " * (width + 41) + "".join(f"{i + 1:>6}" for i in range(len(order))))
    for i, k in enumerate(order):
        s = stats[k]
        against = "".join("     -" if j == k else f"{100 * pair[k][j]:>6.1f}" for j in order)
        print(f"{f'{i + 1} {names[k]}':<{width}}  {s['games']:>6}  {100 * s['win']:>5.1f} ±{100 * s['win_se']:>4.1f}"
              f"  {100 * s['red']:>6.1f}  {100 * s['blue']:>7.1f}   {against}")
