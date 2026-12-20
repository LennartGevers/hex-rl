"""Greyscale dark-mode SVG rendering of pgx Hex states.

``render(state)`` returns an :class:`svgwrite.Drawing` of one position;
``animate(states)`` bundles a game into a scrubbable HTML player for Jupyter.

Board layout matches pgx (and ``hex_rl.hex_env``): cell ``i`` is row
``i // n``, column ``i % n``; row ``r`` is shifted right by half a hex per row.
The first player (pgx colour 0, "black") connects top and bottom, the second
player (colour 1, "white") connects left and right.

Everything sits in a narrow dark band; detail is carried by fine bright lines.

* **empty cell**       -- recessed near-black hexagon
* **first player**     -- solid light disc; its goal edges (top, bottom) are a
  solid bright band
* **second player**    -- thin bright ring; its goal edges (left, right) are a
  dashed line
* **last move**        -- small dot in the stone
* **winning chain**    -- fine inner ring on each stone of the connecting group
* **heat** (optional)  -- per-cell greyscale fill, e.g. MCTS visit counts or
  policy probabilities

Use ``render(state).tostring()`` / ``.saveas("board.svg")``, or in a notebook::

    from IPython.display import SVG
    SVG(render(state).tostring())
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import svgwrite

BG = "#191b1f"          # canvas
EMPTY = "#101114"       # empty cell (recessed)
GRID = "#303338"        # hairline cell outline
LINE = "#7d838c"        # structural detail (second player's edge)
BRIGHT = "#d6dae0"      # bright detail (stones, first player's edge, chain)
STONE = "#b4b9c0"       # first player's disc
HEAT = "#4a4f57"        # brightest heat fill
TEXT = "#aab0b8"
DIM = "#565b62"         # coordinate labels

FONT = "ui-sans-serif, sans-serif"
SQRT3 = math.sqrt(3.0)


# --------------------------------------------------------------------------
# State access


def _game_state(state: Any) -> Any:
    """The inner pgx ``GameState`` (``board``, ``step_count``, ``terminated``)."""
    return getattr(state, "_x", state)


def stone_board(state: Any, index: int | None = None) -> np.ndarray:
    """Absolute stone colours as an ``(n, n)`` int array: ``+1`` first player
    (top-bottom), ``-1`` second player (left-right), ``0`` empty.

    ``state`` is a pgx Hex ``State`` (or its inner ``GameState``). For a batched
    state pass ``index`` to pick one game."""
    x = _game_state(state)
    board = np.asarray(x.board)
    step = np.asarray(x.step_count)
    if board.ndim == 2:
        if index is None:
            raise ValueError("batched state: pass index= to pick a game")
        board, step = board[index], step[index]
    elif board.ndim != 1:
        raise ValueError(f"expected a single or batched state, got board shape {board.shape}")
    n = math.isqrt(board.size)
    if n * n != board.size:
        raise ValueError(f"board of {board.size} cells is not square")
    # pgx stores the board from the mover's view: >0 own stones, <0 opponent's.
    # The mover's colour is step_count % 2 (0 = first player).
    sign = 1 if int(step) % 2 == 0 else -1
    return (np.sign(board) * sign).reshape(n, n).astype(np.int8)


def _neighbours(r: int, c: int, n: int):
    for dr, dc in ((0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1)):
        rr, cc = r + dr, c + dc
        if 0 <= rr < n and 0 <= cc < n:
            yield rr, cc


def winning_chain(stones: np.ndarray) -> tuple[int, set[tuple[int, int]]]:
    """``(colour, cells)`` of a group connecting its player's two edges, or
    ``(0, set())`` if nobody has won."""
    n = stones.shape[0]
    for colour, starts, done in (
        (1, [(0, c) for c in range(n)], lambda r, c: r == n - 1),
        (-1, [(r, 0) for r in range(n)], lambda r, c: c == n - 1),
    ):
        seen: set[tuple[int, int]] = set()
        for start in starts:
            if stones[start] != colour or start in seen:
                continue
            group, stack, won = {start}, [start], False
            while stack:
                r, c = stack.pop()
                won |= done(r, c)
                for nb in _neighbours(r, c, n):
                    if stones[nb] == colour and nb not in group:
                        group.add(nb)
                        stack.append(nb)
            seen |= group
            if won:
                return colour, group
    return 0, set()


# --------------------------------------------------------------------------
# Geometry


class _Geom:
    """Pointy-top hexes, radius ``R`` (centre to corner)."""

    def __init__(self, n: int, cell: float, coords: bool):
        self.n = n
        self.R = cell / 2.0
        self.w = SQRT3 * self.R            # hex width
        self.pad = cell * (0.9 if coords else 0.45)
        self.width = self.w * (n + (n - 1) / 2) + 2 * self.pad
        self.height = self.R * (1.5 * (n - 1) + 2) + self.pad + cell * 0.45

    def center(self, r: int, c: int) -> tuple[float, float]:
        x = self.pad + self.w / 2 + (c + r / 2) * self.w
        y = self.pad + self.R + 1.5 * self.R * r
        return x, y

    def corner(self, r: int, c: int, k: int, scale: float = 1.0) -> tuple[float, float]:
        """Corner ``k`` of cell (r, c): 0 top, 1 upper-right, 2 lower-right,
        3 bottom, 4 lower-left, 5 upper-left."""
        cx, cy = self.center(r, c)
        a = math.radians(-90 + 60 * k)
        return cx + scale * self.R * math.cos(a), cy + scale * self.R * math.sin(a)

    def hexagon(self, r: int, c: int, scale: float = 1.0) -> list[tuple[float, float]]:
        return [self.corner(r, c, k, scale) for k in range(6)]

    def edges(self):
        """Outline of the board as four polylines: top, bottom, left, right."""
        n = self.n
        top = [self.corner(0, c, k) for c in range(n) for k in (5, 0)] + [self.corner(0, n - 1, 1)]
        bottom = [self.corner(n - 1, 0, 4)] + [
            self.corner(n - 1, c, k) for c in range(n) for k in (3, 2)
        ]
        left = [self.corner(r, 0, k) for r in range(n) for k in (5, 4)]
        right = [self.corner(r, n - 1, k) for r in range(n) for k in (1, 2)]
        return top, bottom, left, right


# --------------------------------------------------------------------------
# Rendering


def _heat_colour(v: float) -> str:
    lo = np.array([int(EMPTY[i:i + 2], 16) for i in (1, 3, 5)], float)
    hi = np.array([int(HEAT[i:i + 2], 16) for i in (1, 3, 5)], float)
    rgb = np.rint(lo + (hi - lo) * float(np.clip(v, 0.0, 1.0))).astype(int)
    return "#" + "".join(f"{x:02x}" for x in rgb)


def _heat_grid(heat: Any, n: int) -> np.ndarray:
    h = np.asarray(heat, dtype=float).reshape(-1)
    if h.size == n * n + 1:      # action vector incl. the (unused) swap action
        h = h[:-1]
    if h.size != n * n:
        raise ValueError(f"heat has {h.size} values, expected {n * n} or {n * n + 1}")
    top = h.max()
    return (h / top if top > 0 else h).reshape(n, n)


def _action_cell(action: int | None, n: int) -> tuple[int, int] | None:
    if action is None or not 0 <= int(action) < n * n:
        return None
    return divmod(int(action), n)


def render(
    state: Any,
    *,
    index: int | None = None,
    cell: int = 32,
    last_action: int | None = None,
    heat: Any = None,
    coords: bool = True,
    caption: bool = True,
) -> svgwrite.Drawing:
    """Draw a Hex position as a greyscale dark-mode SVG.

    ``state``        pgx Hex ``State`` (any board size), or its inner ``GameState``.
    ``index``        game to draw from a batched state.
    ``cell``         hex size in pixels (corner-to-corner height).
    ``last_action``  action to mark as the last move (``animate`` fills this in).
    ``heat``         optional per-action values, shape ``(n*n,)``, ``(n*n+1,)`` or
                     ``(n, n)``: shaded on empty cells, scaled to the maximum.
                     Handy for MCTS visit counts or policy probabilities.
    ``coords``       column letters and row numbers around the board.
    ``caption``      a status line below the board.
    """
    stones = stone_board(state, index)
    n = stones.shape[0]
    g = _Geom(n, cell, coords)
    cap_h = cell * 0.75 if caption else 0.0
    width, height = g.width, g.height + cap_h

    dwg = svgwrite.Drawing(size=(f"{width:.0f}px", f"{height:.0f}px"))
    dwg.viewbox(0, 0, width, height)
    dwg.add(dwg.rect((0, 0), (width, height), fill=BG))

    _edges(dwg, g, cell)

    heat_grid = None if heat is None else _heat_grid(heat, n)
    for r in range(n):
        for c in range(n):
            fill = EMPTY
            if heat_grid is not None and stones[r, c] == 0:
                fill = _heat_colour(heat_grid[r, c])
            dwg.add(dwg.polygon(g.hexagon(r, c), fill=fill, stroke=GRID, stroke_width=0.8))

    winner, chain = winning_chain(stones)
    _stones(dwg, g, stones, cell)
    _chain(dwg, g, chain, winner, cell)
    _last_move(dwg, g, stones, _action_cell(last_action, n), cell)
    if coords:
        _coords(dwg, g, cell)
    if caption:
        _caption(dwg, state, index, stones, winner, g, cell)
    return dwg


def _edges(dwg: svgwrite.Drawing, g: _Geom, cell: int) -> None:
    top, bottom, left, right = g.edges()
    # First player (top-bottom): solid bright band. Drawn before the cells, so
    # only its outer half shows.
    for pts in (top, bottom):
        dwg.add(dwg.polyline(pts, fill="none", stroke=BRIGHT, stroke_width=cell * 0.16,
                             stroke_linejoin="round", stroke_linecap="round"))
    # Second player (left-right): dashed line just outside the board.
    for pts, side in ((left, -1), (right, 1)):
        off = [(x + side * cell * 0.12, y) for x, y in pts]
        line = dwg.polyline(off, fill="none", stroke=LINE, stroke_width=1.2,
                            stroke_linejoin="round")
        line["stroke-dasharray"] = f"{cell * 0.12:.1f},{cell * 0.08:.1f}"
        dwg.add(line)


def _stones(dwg: svgwrite.Drawing, g: _Geom, stones: np.ndarray, cell: int) -> None:
    rad = cell * 0.33
    for (r, c), s in np.ndenumerate(stones):
        if s == 0:
            continue
        cx, cy = g.center(r, c)
        if s > 0:
            dwg.add(dwg.circle((cx, cy), r=rad, fill=STONE, stroke=BRIGHT, stroke_width=1))
        else:
            dwg.add(dwg.circle((cx, cy), r=rad, fill=BG, stroke=BRIGHT, stroke_width=1.4))


def _chain(dwg: svgwrite.Drawing, g: _Geom, chain: set[tuple[int, int]], winner: int,
           cell: int) -> None:
    # Winning stones get a fine inner ring: dark on the light discs, bright in the rings.
    colour = BG if winner > 0 else BRIGHT
    for r, c in chain:
        dwg.add(dwg.circle(g.center(r, c), r=cell * 0.2, fill="none", stroke=colour,
                           stroke_width=1.2))


def _last_move(dwg, g: _Geom, stones: np.ndarray, rc: tuple[int, int] | None, cell: int) -> None:
    if rc is None or stones[rc] == 0:
        return
    cx, cy = g.center(*rc)
    fill = BG if stones[rc] > 0 else BRIGHT
    dwg.add(dwg.circle((cx, cy), r=cell * 0.08, fill=fill))


def _coords(dwg: svgwrite.Drawing, g: _Geom, cell: int) -> None:
    fs = cell * 0.3
    for c in range(g.n):
        x, y = g.center(0, c)
        dwg.add(dwg.text(chr(ord("a") + c), insert=(x, y - g.R - cell * 0.32),
                         text_anchor="middle", font_size=fs, font_family=FONT, fill=DIM))
    for r in range(g.n):
        x, y = g.center(r, 0)
        dwg.add(dwg.text(str(r + 1), insert=(x - g.w / 2 - cell * 0.4, y + fs * 0.35),
                         text_anchor="middle", font_size=fs, font_family=FONT, fill=DIM))


def _scalar(state: Any, name: str, index: int | None):
    v = getattr(state, name, None)
    if v is None:
        return None
    v = np.asarray(v)
    if v.ndim >= 1 and index is not None:
        v = v[index]
    return v


def _caption(dwg, state, index, stones: np.ndarray, winner: int, g: _Geom, cell: int) -> None:
    moves = int(np.count_nonzero(stones))
    names = {1: "\u25cf top-bottom", -1: "\u25cb left-right"}
    if winner:
        status = f"{names[winner]} wins"
    else:
        status = f"{names[1 if moves % 2 == 0 else -1]} to move"
    order = _scalar(state, "_player_order", index)
    if order is not None and order.shape == (2,):
        status += f"   (\u25cf is player {int(order[0])})"
    dwg.add(dwg.text(f"move {moves}   {status}", insert=(g.pad, g.height + cell * 0.3),
                     font_size=cell * 0.32, font_family=FONT, fill=TEXT))


# --------------------------------------------------------------------------
# Animation


def _unstack(states: Any, index: int | None) -> list[Any]:
    """Turn a list of states, or one state stacked along a leading time axis
    (as ``lax.scan`` returns it), into a list of single positions."""
    import jax

    if isinstance(states, (list, tuple)) or not hasattr(_game_state(states), "board"):
        out = list(states)
        if index is not None:
            out = [jax.tree.map(lambda a: a[index], s) if np.ndim(_game_state(s).board) == 2 else s
                   for s in out]
        return out
    board = np.asarray(_game_state(states).board)
    if board.ndim == 1:
        return [states]
    if board.ndim == 3:   # (time, batch, cells)
        if index is None:
            raise ValueError("states are (time, batch, ...): pass index= to pick a game")
        states = jax.tree.map(lambda a: a[:, index], states)
    T = board.shape[0]
    return [jax.tree.map(lambda a, t=t: a[t], states) for t in range(T)]


def animate(
    states: Iterable[Any] | Any,
    *,
    index: int | None = None,
    cell: int = 26,
    fps: float = 2.0,
    heats: Sequence[Any] | None = None,
    trim: bool = True,
):
    """Bundle a Hex game into one self-contained, scrubbable SVG animation for
    a notebook.

    ``states`` is a list of pgx Hex states (single or batched, pick the game with
    ``index``), or one state stacked along a leading time axis as ``lax.scan``
    returns it: board shape ``(T, cells)`` or ``(T, batch, cells)``.
    ``heats`` optionally gives one heat array per frame (see :func:`render`).
    With ``trim``, frames after the game ended (pgx auto-reset) are dropped.

    The last move of each frame is found by diffing consecutive boards.
    Returns an ``IPython.display.HTML`` with a play/pause button and a frame
    slider; every frame is inlined as vector SVG, so it survives
    ``nbconvert --to html``.
    """
    from IPython.display import HTML

    seq = _unstack(states, index)
    if not seq:
        raise ValueError("no states to animate")
    boards = [stone_board(s) for s in seq]
    if trim:
        for t, b in enumerate(boards):
            if winning_chain(b)[0] != 0:
                seq, boards = seq[: t + 1], boards[: t + 1]
                break
    if heats is not None and len(heats) < len(seq):
        raise ValueError(f"{len(heats)} heats for {len(seq)} frames")

    frames = []
    for t, (s, b) in enumerate(zip(seq, boards)):
        last = None
        if t > 0:
            new = np.flatnonzero((boards[t - 1].reshape(-1) == 0) & (b.reshape(-1) != 0))
            last = int(new[0]) if new.size == 1 else None
        heat = None if heats is None else heats[t]
        frames.append(render(s, cell=cell, last_action=last, heat=heat).tostring())

    uid = "hex" + uuid.uuid4().hex[:8]
    last = len(frames) - 1
    interval = max(1, round(1000.0 / fps))
    divs = "".join(
        f'<div class="{uid}f" style="display:{"block" if i == 0 else "none"}">{svg}</div>'
        for i, svg in enumerate(frames)
    )
    return HTML(f"""
<div id="{uid}" style="display:inline-block;background:{BG};padding:6px;border-radius:4px">
  {divs}
  <div style="margin-top:6px;font:12px ui-sans-serif,system-ui;color:{TEXT}">
    <button id="{uid}b" style="width:2em">&#9208;</button>
    <input id="{uid}r" type="range" min="0" max="{last}" value="0"
           style="width:{max(180, (last + 1) * 6)}px;vertical-align:middle">
    <span id="{uid}l">0 / {last}</span>
  </div>
</div>
<script>
(function(){{
  var root=document.getElementById("{uid}");
  var f=root.getElementsByClassName("{uid}f");
  var r=document.getElementById("{uid}r"), l=document.getElementById("{uid}l"),
      b=document.getElementById("{uid}b");
  var i=0, playing=true;
  function show(k){{
    f[i].style.display="none";
    i=((k % f.length) + f.length) % f.length;
    f[i].style.display="block"; r.value=i; l.textContent=i+" / {last}";
  }}
  r.addEventListener("input", function(e){{ playing=false; b.innerHTML="&#9654;";
    show(parseInt(e.target.value,10)); }});
  b.addEventListener("click", function(){{ playing=!playing;
    b.innerHTML=playing?"&#9208;":"&#9654;"; }});
  setInterval(function(){{ if(playing) show(i+1); }}, {interval});
}})();
</script>
""")


def play_random_game(size: int = 7, seed: int = 0) -> list[Any]:
    """States of one uniformly random game (no swap), for trying the renderer::

        animate(play_random_game(7))
    """
    import jax

    from hex_rl.env import make_env

    env = make_env(size)
    key = jax.random.PRNGKey(seed)
    key, k = jax.random.split(key)
    state = env.init(k)
    out = [state]
    step = jax.jit(env.step)
    while not bool(state.terminated):
        key, k = jax.random.split(key)
        logits = jax.numpy.where(state.legal_action_mask, 0.0, -jax.numpy.inf)
        state = step(state, jax.random.categorical(k, logits))
        out.append(state)
    return out
