"""Players: three hand-written bots and a wrapper for networks.

An agent is anything with

    act(obs: Obs) -> tensor [B] of cells (row * size + col)

It decides for a whole batch of games at once. `obs` is always given from
the point of view of the player to move: +1 are my stones and I connect top
to bottom (see `vec_game.py`). The cell must be empty, otherwise the
environment raises an error.
"""

from __future__ import annotations

import importlib
import os

import torch

from .files import load_network
from .game import HexConfig
from .vec_game import Obs


def swap_axes(per_cell: torch.Tensor, n: int) -> torch.Tensor:
    """[B, N] values per cell, rows and columns exchanged."""
    return per_cell.view(-1, n, n).transpose(1, 2).flatten(1)


class Agent:
    name = "agent"

    def act(self, obs: Obs) -> torch.Tensor:
        raise NotImplementedError


class RandomAgent(Agent):
    """Any empty cell."""

    name = "random"

    def act(self, obs):
        return (torch.rand(obs.legal().shape, device=obs.board.device) + ~obs.legal()).argmin(1)


class PathAgent(Agent):
    """Plays where the shortest paths of both players cross.

    `Obs.path_lengths` tells for every cell how many stones I still need for
    a chain through it. The same for the opponent says where they want to go.
    The bot takes the empty cell with the smallest weighted sum: a cell that
    helps me and is in the opponent's way. Before that it checks three
    things: can I win at once, must I stop the opponent from winning at once,
    and (with `bridges`) has the opponent stepped into one of my bridges.

    defence: 0 = only my own path counts, 1 = only blocking the opponent.
    bridges: measure paths with bridges (two stones that cannot be cut
             apart count as connected). Much stronger.
    noise:   random numbers of this size are added to the sums. A little
             noise only decides between equally good cells.
    """

    def __init__(self, defence: float = 0.5, bridges: bool = False, noise: float = 0.1):
        self.defence, self.bridges, self.noise = defence, bridges, noise
        self.name = "bridge" if bridges else "path"

    def act(self, obs):
        n = obs.cfg.size
        legal = obs.legal()
        other = obs.swapped()
        mine, theirs = obs.path_lengths(), swap_axes(other.path_lengths(), n)
        win, block = legal & (mine == 1), legal & (theirs == 1)
        urgent = torch.where(win.any(1, keepdim=True), win, block)
        if self.bridges:
            mine, theirs = obs.path_lengths(True), swap_axes(other.path_lengths(True), n)
            urgent = torch.where(urgent.any(1, keepdim=True), urgent, obs.bridges()[1])
        score = (1 - self.defence) * mine + self.defence * theirs
        score = score + self.noise * torch.rand(score.shape, device=score.device)
        score = score - 1e6 * urgent  # urgent cells first, the best of them if there are several
        return score.masked_fill(~legal, float("inf")).argmin(1)


class NetAgent(Agent):
    """Plays a network (boards [B, n, n] -> scores [B, n * n]) without any look-ahead.

    temperature 0 takes the empty cell with the highest score, 1 samples from
    the softmax of the scores, values in between sharpen it.
    """

    def __init__(self, model, temperature: float = 0.0, name: str = "net"):
        self.model, self.temperature, self.name = model, temperature, name

    @torch.no_grad()
    def act(self, obs):
        scores = self.model(obs.board).float().masked_fill(~obs.legal(), float("-inf"))
        if self.temperature == 0:
            return scores.argmax(1)
        return torch.distributions.Categorical(logits=scores / self.temperature).sample()


BOTS = {
    "random": RandomAgent,
    "path": PathAgent,
    "bridge": lambda: PathAgent(bridges=True),
}


def is_python(spec: str) -> bool:
    """'package.module:factory', e.g. a JAX agent: `hex_rl.hexlib_adapter:one_ply_agent`."""
    return ":" in spec and not os.path.exists(spec)


def is_file(spec: str) -> bool:
    return spec not in BOTS and not is_python(spec)


def board_of(specs: list[str], size: int) -> HexConfig:
    """The board for a list of players: the one the first network file was trained for, else `size`."""
    files = [spec for spec in specs if is_file(spec)]
    return load_network(files[0])[1] if files else HexConfig(size=size)


def make_agent(spec: str, cfg: HexConfig, device="cpu", temperature: float = 0.0) -> Agent:
    """'random', 'path', 'bridge', 'package.module:factory', or the path of a network file.

    A factory is called with `cfg` and returns an agent (see `Agent`).
    """
    if spec in BOTS:
        return BOTS[spec]()
    if is_python(spec):
        module, _, attr = spec.partition(":")
        agent = getattr(importlib.import_module(module), attr)(cfg)
        agent.name = spec
        return agent
    model, trained_for = load_network(spec, device)
    if trained_for != cfg:
        raise ValueError(f"{spec} plays on {trained_for.size} x {trained_for.size}, "
                         f"this game is {cfg.size} x {cfg.size}")
    return NetAgent(model, temperature, name=spec)
