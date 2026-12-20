"""Many games of Hex at once, as torch tensors (CPU or GPU).

Same rules as `game.HexGame`, but every piece of state gets a leading batch
dimension B, so one `step` advances B games. That is what makes training
fast: a few thousand games in parallel instead of one Python loop per game.

Shapes use  B = number of games,  n = cfg.size,  N = n * n cells.
A cell is the number `row * n + col`.

Two views of the board
----------------------
* absolute (`VecHex.board`): +1 is a RED stone, -1 a BLUE stone, 0 is empty.
* the view of the player to move (`Obs.board`): +1 are MY stones, -1 the
  opponent's, and the board is turned such that I ALWAYS CONNECT TOP TO
  BOTTOM. For RED this is the absolute board. For BLUE rows and columns are
  swapped (`mirror`) and the colours exchanged, which turns BLUE's job
  (left-right) into RED's job (top-bottom).

Agents only ever see the second view and answer with a cell of that view, so
an agent never needs to know which colour it plays.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .game import BLUE, NEIGHBOURS, RED, HexConfig  # noqa: F401  (re-exported)

FAR = 10_000  # "no path": larger than any real distance


def mirror(cells: torch.Tensor, n: int) -> torch.Tensor:
    """The same cells after swapping rows and columns."""
    return cells % n * n + cells // n


@dataclass(frozen=True)
class Geometry:
    """Index tables for one board size. Off-board neighbours point to the dummy cell N."""

    nbr: torch.Tensor  # [N, 6]     the six neighbours of every cell
    edge: torch.Tensor  # [2, 2, N]  bool, edge[p, i]: cells on the first / second edge of player p
    bridge: torch.Tensor  # [N, 6]     the six cells a "bridge" away (see `Obs.bridges`)
    carrier: torch.Tensor  # [N, 6, 2]  the two cells between a cell and its bridge partner


@functools.lru_cache(maxsize=None)
def geometry(n: int, device: str = "cpu") -> Geometry:
    N = n * n

    def index(r, c):
        return r * n + c if 0 <= r < n and 0 <= c < n else N

    ring = [(-1, 0), (-1, 1), (0, 1), (1, 0), (1, -1), (0, -1)]  # the neighbours, clockwise
    assert sorted(ring) == sorted(NEIGHBOURS)
    nbr, bridge, carrier = [], [], []
    for r in range(n):
        for c in range(n):
            nbr.append([index(r + dr, c + dc) for dr, dc in ring])
            pairs = [(ring[k], ring[(k + 1) % 6]) for k in range(6)]  # two adjacent neighbours ...
            bridge.append([index(r + a[0] + b[0], c + a[1] + b[1]) for a, b in pairs])  # ... and beyond
            carrier.append([[index(r + a[0], c + a[1]), index(r + b[0], c + b[1])] for a, b in pairs])
    row = torch.arange(N) // n
    col = torch.arange(N) % n
    edge = torch.stack([torch.stack([row == 0, row == n - 1]), torch.stack([col == 0, col == n - 1])])
    return Geometry(torch.tensor(nbr, device=device), edge.to(device),
                    torch.tensor(bridge, device=device), torch.tensor(carrier, device=device))


def place(board, group, player, cells, geo: Geometry):
    """Put a stone of `player` [B] on the absolute `cells` [B] of B boards.

    board [B, N]: +1 RED, -1 BLUE, 0 empty.
    group [B, N]: a number per stone, equal for stones of one connected chain
                  (0 on empty cells). This is what makes the win test cheap:
                  the new stone and all chains it touches get one new number,
                  and the game is won if that chain now reaches both edges.
    Returns the new (board, group, won [B]). The inputs are not changed.
    """
    rows = torch.arange(board.shape[0], device=board.device)
    colour = (1 - 2 * player).to(board.dtype)  # RED -> +1, BLUE -> -1
    around = geo.nbr[cells]  # [B, 6]
    friendly = F.pad(board, (0, 1)).gather(1, around) == colour[:, None]
    touched = torch.where(friendly, F.pad(group, (0, 1)).gather(1, around), -1)  # their chain numbers
    chain = (group[:, :, None] == touched[:, None, :]).any(2)  # [B, N] all stones of those chains
    chain[rows, cells] = True
    board = board.clone()
    board[rows, cells] = colour
    group = torch.where(chain, (cells + 1).to(group.dtype)[:, None], group)
    won = (chain[:, None, :] & geo.edge[player]).any(2).all(1)  # reaches the first AND the second edge
    return board, group, won


def label_groups(board: torch.Tensor, geo: Geometry) -> torch.Tensor:
    """Chain numbers [B, N] for arbitrary boards [B, N] (slow: spreads labels until nothing changes)."""
    N = board.shape[1]
    group = torch.where(board != 0, torch.arange(1, N + 1, device=board.device), 0).to(torch.int16)
    friendly = F.pad(board, (0, 1))[:, geo.nbr] == board[:, :, None]  # [B, N, 6]
    while True:
        around = torch.where(friendly, F.pad(group, (0, 1))[:, geo.nbr], 0)
        new = torch.maximum(group, around.max(2).values)
        if (new == group).all():
            return group
        group = new


@dataclass
class Obs:
    """What the player to move sees: the board with "me" connecting top to bottom."""

    cfg: HexConfig
    board: torch.Tensor  # [B, n, n] int8: +1 my stones, -1 the opponent's, 0 empty

    def __len__(self) -> int:
        return self.board.shape[0]

    def __getitem__(self, idx) -> "Obs":
        """Select a subset of the games (idx: index tensor or bool mask)."""
        return Obs(self.cfg, self.board[idx])

    def legal(self) -> torch.Tensor:
        """[B, N] bool: the empty cells."""
        return self.board.flatten(1) == 0

    def swapped(self) -> "Obs":
        """The same position as the opponent would see it if it were their turn."""
        return Obs(self.cfg, -self.board.transpose(1, 2))

    def path_lengths(self, bridges: bool = False) -> torch.Tensor:
        """[B, N]: how many more stones I need for a top-bottom chain THROUGH each cell.

        Counts the empty cells on the best path through the cell (the cell
        itself included); FAR if the opponent blocks every path. The minimum
        over the board is my distance to winning, and cells that attain it
        lie on a shortest path. With `bridges=True` two cells a bridge apart
        count as neighbours while both cells between them are empty, and so
        does the edge for a cell in the second row. For the opponent's
        (left-right) distances use `obs.swapped().path_lengths()` and swap
        rows and columns of the result (see `agents.PathAgent`).
        """
        n = self.cfg.size
        geo = geometry(n, str(self.board.device))
        board = self.board.flatten(1)
        cost = torch.where(board > 0, 0, torch.where(board < 0, FAR, 1))  # price of entering a cell
        links, usable = geo.nbr, None
        starts = [geo.edge[RED, 0].expand_as(board), geo.edge[RED, 1].expand_as(board)]
        if bridges:
            empty = F.pad(board == 0, (0, 1))  # the dummy cell N is not empty
            usable = empty[:, geo.carrier].all(3)  # [B, N, 6] bridge with both middle cells free
            links = torch.cat([geo.nbr, geo.bridge], 1)
            # second row: the edge is as good as reached if both edge cells next to me are free
            # (bridge 0 points straight up, bridge 3 straight down)
            starts[0] = starts[0] | (usable[:, :, 0] & geo.edge[RED, 0].roll(n))
            starts[1] = starts[1] | (usable[:, :, 3] & geo.edge[RED, 1].roll(-n))
        total = -cost
        for start in starts:  # distance from the top edge, then from the bottom edge
            first = torch.where(start, 0, FAR)
            dist = torch.full_like(cost, FAR)
            for _ in range(n * n):  # Bellman-Ford: relax all cells until nothing changes
                near = F.pad(dist, (0, 1), value=FAR)[:, links]  # [B, N, 6 or 12]
                if bridges:
                    near[:, :, 6:] = torch.where(usable, near[:, :, 6:], FAR)
                new = (cost + torch.minimum(first, near.min(2).values)).clamp(max=FAR)
                if (new == dist).all():
                    break
                dist = new
            total = total + dist
        return total.clamp(max=FAR)

    def bridges(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Two [B, N] bool maps of empty cells that matter for my bridges.

        A bridge is a pair of my stones with two common empty neighbours: the
        opponent cannot cut it, because whichever of the two cells they take,
        I take the other.
          make: an empty cell that would form a bridge with one of my stones.
          save: the opponent has taken one of the two cells of a bridge of
                mine, this is the other one. Play it to stay connected.
        For the opponent's bridges use `obs.swapped().bridges()`.
        """
        geo = geometry(self.cfg.size, str(self.board.device))
        board = F.pad(self.board.flatten(1), (0, 1), value=2)  # dummy cell: neither stone nor empty
        mine_far = board[:, geo.bridge] == 1  # [B, N, 6] my stone a bridge away
        between = board[:, geo.carrier]  # [B, N, 6, 2]
        empty = board[:, :-1] == 0
        make = empty & (mine_far & (between == 0).all(3)).any(2)
        # seen from one end stone: the other end is mine, one middle cell theirs, one empty
        broken = (board[:, :-1, None] == 1) & mine_far & ((between == -1).sum(3) == 1) \
            & ((between == 0).sum(3) == 1)
        cells = torch.where((between == 0) & broken[..., None], geo.carrier, self.cfg.n_cells)
        save = torch.zeros_like(board, dtype=torch.bool)
        save.scatter_(1, cells.flatten(1), True)
        return make, save[:, :-1]


class VecHex:
    """B independent games. Finished games simply ignore further steps."""

    def __init__(self, cfg: HexConfig, n_envs: int, device="cpu", seed: int | None = None):
        self.cfg, self.n_envs, self.device = cfg, n_envs, torch.device(device)
        self.gen = torch.Generator(device=self.device)
        if seed is not None:
            self.gen.manual_seed(seed)
        self.geo = geometry(cfg.size, str(self.device))
        self._rows = torch.arange(n_envs, device=self.device)
        B, N = n_envs, cfg.n_cells
        self.board = torch.zeros(B, N, dtype=torch.int8, device=self.device)  # +1 RED, -1 BLUE
        self.group = torch.zeros(B, N, dtype=torch.int16, device=self.device)  # see `place`
        self.player = torch.zeros(B, dtype=torch.long, device=self.device)  # whose turn it is
        self.winner = torch.full((B,), -1, dtype=torch.long, device=self.device)  # -1: still running

    def reset(self, idx=None) -> None:
        """Start new games everywhere, or only in the games `idx` (index tensor or bool mask)."""
        idx = slice(None) if idx is None else idx
        self.board[idx] = 0
        self.group[idx] = 0
        self.player[idx] = RED
        self.winner[idx] = -1

    @property
    def done(self) -> torch.Tensor:
        return self.winner >= 0

    @property
    def n_moves(self) -> torch.Tensor:
        return (self.board != 0).sum(1)

    def absolute(self, moves: torch.Tensor) -> torch.Tensor:
        """Translate cells from the view of the player to move to the absolute board."""
        return torch.where(self.player == RED, moves, mirror(moves, self.cfg.size))

    def step(self, moves: torch.Tensor, absolute: bool = False) -> None:
        """moves [B]: one cell per game, in the view of the player to move (what agents answer).

        `absolute=True` reads them as cells of the absolute board instead.
        """
        live = ~self.done
        cells = moves if absolute else self.absolute(moves)
        if (self.board[self._rows, cells] != 0)[live].any():
            raise ValueError("illegal move: the cell is not empty")
        board, group, won = place(self.board, self.group, self.player, cells, self.geo)
        self.board = torch.where(live[:, None], board, self.board)
        self.group = torch.where(live[:, None], group, self.group)
        self.winner = torch.where(live & won, self.player, self.winner)
        self.player = torch.where(live & ~won, 1 - self.player, self.player)  # as in HexGame.step

    def random_moves(self) -> torch.Tensor:
        """One uniformly random empty cell per game, as ABSOLUTE cells: `step(..., absolute=True)`."""
        noise = torch.rand(self.board.shape, generator=self.gen, device=self.device)
        return (noise + (self.board != 0)).argmin(1)

    def observe(self) -> Obs:
        """What the player to move sees (see the top of this file)."""
        n = self.cfg.size
        board = self.board.view(-1, n, n)
        return Obs(self.cfg, torch.where((self.player == RED)[:, None, None], board, -board.transpose(1, 2)))
