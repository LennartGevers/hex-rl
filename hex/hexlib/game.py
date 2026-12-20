"""The rules of Hex, written to be read.

This file is the *specification*: a plain-Python, one-game-at-a-time
implementation without any tensors. Training uses the batched twin in
`vec_game.py`, and `tests/test_game.py` checks that both agree move for move.

Rules
-----
* The board is a rhombus of `size` x `size` hexagonal cells, empty at the start.
* RED and BLUE take turns putting one stone of their colour on any empty
  cell. RED moves first. Stones never move and are never removed.
* RED wins by connecting the top edge with the bottom edge through a chain of
  neighbouring red stones, BLUE by connecting the left edge with the right edge.
* There are no draws: a full board always holds exactly one winning chain.

Cells are (row, col), or the single number `row * size + col`. On paper the
rows are shifted to the right, one half cell more per row:

     a b c
    1 . . .        the cell (r, c) touches   (r-1, c)  (r-1, c+1)
     2 . . .                              (r, c-1)        (r, c+1)
      3 . . .                                (r+1, c-1)  (r+1, c)

There is no swap rule here. Moving first is a big advantage, so a fair
comparison plays every pairing with both colours (`evaluate.play`).
"""

from __future__ import annotations

from dataclasses import dataclass

RED, BLUE = 0, 1  # RED: top <-> bottom, moves first.  BLUE: left <-> right.
EMPTY = -1
NEIGHBOURS = [(-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0)]


@dataclass(frozen=True)
class HexConfig:
    """Size of the game. 11 is the classic board, 7 trains much faster."""

    size: int = 7

    def __post_init__(self):
        assert 2 <= self.size <= 26

    @property
    def n_cells(self) -> int:
        return self.size * self.size


def cell_name(cell: int, size: int) -> str:
    """12 -> 'f2' on a 7x7 board: column letter, then row number."""
    return f"{chr(ord('a') + cell % size)}{cell // size + 1}"


def parse_cell(text: str, size: int) -> int | None:
    """'f2' -> 12, or None if `text` is not a cell of the board."""
    text = text.strip().lower()
    if len(text) < 2 or not text[0].isalpha() or not text[1:].isdigit():
        return None
    row, col = int(text[1:]) - 1, ord(text[0]) - ord("a")
    return row * size + col if 0 <= row < size and 0 <= col < size else None


class HexGame:
    """One game of Hex. Call `step(cell)` until `done`."""

    def __init__(self, cfg: HexConfig = HexConfig()):
        self.cfg = cfg
        n = cfg.size
        self.board = [[EMPTY] * n for _ in range(n)]  # board[row][col]
        self.player = RED  # whose turn it is
        self.winner = None
        self.moves: list[int] = []  # the cells played so far

    @property
    def done(self) -> bool:
        return self.winner is not None

    def legal_moves(self) -> list[int]:
        n = self.cfg.size
        return [r * n + c for r in range(n) for c in range(n) if self.board[r][c] == EMPTY]

    def step(self, cell: int) -> None:
        """The player to move puts a stone on `cell` (= row * size + col)."""
        assert not self.done
        row, col = divmod(cell, self.cfg.size)
        assert self.board[row][col] == EMPTY, f"cell {cell_name(cell, self.cfg.size)} is taken"
        self.board[row][col] = self.player
        self.moves.append(cell)
        if self.connects(self.player):  # only the player who just moved can have won
            self.winner = self.player
        else:
            self.player = 1 - self.player

    def connects(self, player: int) -> bool:
        """Has `player` joined their two edges? Flood fill from the first edge."""
        n = self.cfg.size
        if player == RED:
            start = [(0, c) for c in range(n)]  # top row
            arrived = lambda r, c: r == n - 1  # noqa: E731  bottom row
        else:
            start = [(r, 0) for r in range(n)]  # left column
            arrived = lambda r, c: c == n - 1  # noqa: E731  right column
        todo = [cell for cell in start if self.board[cell[0]][cell[1]] == player]
        seen = set(todo)
        while todo:
            r, c = todo.pop()
            if arrived(r, c):
                return True
            for dr, dc in NEIGHBOURS:
                rr, cc = r + dr, c + dc
                if (0 <= rr < n and 0 <= cc < n and self.board[rr][cc] == player
                        and (rr, cc) not in seen):
                    seen.add((rr, cc))
                    todo.append((rr, cc))
        return False

    def __str__(self) -> str:
        return self.draw()

    def draw(self) -> str:
        """The board as text, with a line between every two neighbouring cells.

        A line is coloured where it joins two stones of one colour, so chains
        stand out; the last stone is highlighted. The labels of an edge have
        the colour of the player who must reach it.
        """
        n = self.cfg.size
        ink = {RED: 91, BLUE: 94}  # terminal colour codes; 90 is grey
        top, side = RED, BLUE
        last = self.moves[-1] if self.moves else None

        def paint(text, code) -> str:
            return f"\033[{code}m{text}\033[0m"

        def at(r, c) -> int:
            return self.board[r][c]

        def stone(r, c) -> str:
            if at(r, c) == EMPTY:
                return "·"
            return paint("●", f"7;{ink[at(r, c)]}" if r * n + c == last else ink[at(r, c)])

        def link(r, c, rr, cc, char) -> str:
            joined = at(r, c) != EMPTY and at(r, c) == at(rr, cc)
            return paint(char, ink[at(r, c)] if joined else 90)

        letters = paint("   ".join(chr(ord("a") + c) for c in range(n)), ink[top])
        lines = [f"{paint('●', ink[RED])} red: top-bottom   {paint('●', ink[BLUE])} blue: left-right", "",
                 f"   {letters}"]
        for r in range(n):
            cells = stone(r, 0) + "".join(f" {link(r, c - 1, r, c, '-')} {stone(r, c)}" for c in range(1, n))
            lines.append(f"{' ' * (2 * r)}{paint(f'{r + 1:2d}', ink[side])}  {cells}  {paint(r + 1, ink[side])}")
            if r < n - 1:  # the lines down to the next row: every cell has two neighbours there
                down = link(r, 0, r + 1, 0, chr(92)) + "".join(
                    f" {link(r, c, r + 1, c - 1, '/')} {link(r, c, r + 1, c, chr(92))}" for c in range(1, n))
                lines.append(f"{' ' * (2 * r + 5)}{down}")
        lines += [f"{' ' * (2 * n + 3)}{letters}", ""]
        if self.done:
            lines.append(f"{'red' if self.winner == RED else 'blue'} wins after {len(self.moves)} moves")
        else:
            moved = f", last move {cell_name(last, n)}" if self.moves else ""
            lines.append(f"{'red' if self.player == RED else 'blue'} to move{moved}")
        return "\n".join(lines)
