"""Dark-mode SVG rendering of pgx Hex states, neon (default) or greyscale.

``render(state)`` returns an :class:`svgwrite.Drawing` of one position;
``animate(states)`` bundles a game into a scrubbable HTML player for Jupyter.

Board layout matches pgx (and ``hex_rl.hex_env``): cell ``i`` is row
``i // n``, column ``i % n``; row ``r`` is shifted right by half a hex per row.
The first player (pgx colour 0, "black") connects top and bottom, the second
player (colour 1, "white") connects left and right.

The board sits in a narrow dark band; detail is carried by fine lines. With
``style="neon"`` the accents are cyan / magenta / yellow with a soft glow; with
``style="grey"`` everything stays greyscale.

* **empty cell**       -- recessed near-black hexagon
* **first player**     -- filled disc (cyan rim); its goal edges (top, bottom)
  are a solid band
* **second player**    -- thin ring (magenta); its goal edges (left, right) are
  a dashed line
* **last move**        -- small dot in the stone (yellow)
* **winning path**     -- glowing line from one goal edge through the stones to
  the other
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
from dataclasses import dataclass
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


@dataclass(frozen=True)
class Style:
    """Colours for :func:`render`. ``p1`` is the first player (top-bottom),
    ``p2`` the second (left-right). ``glow`` adds a soft blur halo to accents."""

    p1_edge: str
    p1_fill: str
    p1_rim: str
    p2_edge: str
    p2_rim: str
    path: tuple[str, str]       # winning line colour for (p1, p2)
    last: str                   # last-move dot
    glow: bool


GREY = Style(p1_edge=BRIGHT, p1_fill=STONE, p1_rim=BRIGHT, p2_edge=LINE, p2_rim=BRIGHT,
             path=(BG, BRIGHT), last=BG, glow=False)

# Cyberpunk: the same dark board, with neon cyan / magenta accents and a glow.
CYAN = "#00f0ff"
MAGENTA = "#ff2bd6"
YELLOW = "#f8ff3a"
NEON = Style(p1_edge=CYAN, p1_fill="#0b3a44", p1_rim=CYAN, p2_edge=MAGENTA, p2_rim=MAGENTA,
             path=(CYAN, MAGENTA), last=YELLOW, glow=True)

STYLES = {"neon": NEON, "grey": GREY}


def winning_path(stones: np.ndarray) -> tuple[int, list[tuple[int, int]]]:
    """``(colour, cells)``: a shortest edge-to-edge path through the winning
    group, in order, or ``(0, [])`` if nobody has won."""
    colour, chain = winning_chain(stones)
    if not colour:
        return 0, []
    n = stones.shape[0]
    axis = 0 if colour > 0 else 1          # top-bottom uses rows, left-right columns
    frontier = sorted(rc for rc in chain if rc[axis] == 0)
    prev: dict[tuple[int, int], tuple[int, int] | None] = {rc: None for rc in frontier}
    while frontier:
        nxt = []
        for rc in frontier:
            if rc[axis] == n - 1:
                path = [rc]
                while prev[path[-1]] is not None:
                    path.append(prev[path[-1]])
                return colour, path[::-1]
            for nb in _neighbours(*rc, n):
                if nb in chain and nb not in prev:
                    prev[nb] = rc
                    nxt.append(nb)
        frontier = nxt
    return colour, []  # unreachable: the chain touches both edges


def render(
    state: Any,
    *,
    index: int | None = None,
    cell: int = 32,
    last_action: int | None = None,
    heat: Any = None,
    coords: bool = True,
    caption: bool = True,
    style: str | Style = "neon",
) -> svgwrite.Drawing:
    """Draw a Hex position as a dark-mode SVG.

    ``state``        pgx Hex ``State`` (any board size), or its inner ``GameState``.
    ``index``        game to draw from a batched state.
    ``cell``         hex size in pixels (corner-to-corner height).
    ``last_action``  action to mark as the last move (``animate`` fills this in).
    ``heat``         optional per-action values, shape ``(n*n,)``, ``(n*n+1,)`` or
                     ``(n, n)``: shaded on empty cells, scaled to the maximum.
                     Handy for MCTS visit counts or policy probabilities.
    ``coords``       column letters and row numbers around the board.
    ``caption``      a status line below the board.
    ``style``        ``"neon"`` (cyan / magenta accents with glow), ``"grey"``
                     (plain greyscale), or a :class:`Style`.
    """
    st = STYLES[style] if isinstance(style, str) else style
    stones = stone_board(state, index)
    n = stones.shape[0]
    g = _Geom(n, cell, coords)
    cap_h = cell * 0.75 if caption else 0.0
    width, height = g.width, g.height + cap_h

    dwg = svgwrite.Drawing(size=(f"{width:.0f}px", f"{height:.0f}px"))
    dwg.viewbox(0, 0, width, height)
    # Ids are unique per drawing: in animate() most frames are display:none, and
    # a filter referenced from a hidden <svg> would not render.
    glow = _glow_filter(dwg, cell) if st.glow else None
    dwg.add(dwg.rect((0, 0), (width, height), fill=BG))

    _edges(dwg, g, cell, st, glow)

    heat_grid = None if heat is None else _heat_grid(heat, n)
    for r in range(n):
        for c in range(n):
            fill = EMPTY
            if heat_grid is not None and stones[r, c] == 0:
                fill = _heat_colour(heat_grid[r, c])
            dwg.add(dwg.polygon(g.hexagon(r, c), fill=fill, stroke=GRID, stroke_width=0.8))

    winner, path = winning_path(stones)
    _stones(dwg, g, stones, cell, st)
    _path(dwg, g, path, winner, cell, st, glow)
    _last_move(dwg, g, stones, _action_cell(last_action, n), cell, st, glow)
    if coords:
        _coords(dwg, g, cell)
    if caption:
        _caption(dwg, state, index, stones, winner, g, cell)
    return dwg


def _glow_filter(dwg: svgwrite.Drawing, cell: int) -> str:
    fid = "glow" + uuid.uuid4().hex[:8]
    f = dwg.defs.add(dwg.filter(id=fid, start=("-50%", "-50%"), size=("200%", "200%")))
    f.feGaussianBlur(in_="SourceGraphic", stdDeviation=cell * 0.09, result="blur")
    f.feMerge(["blur", "blur", "SourceGraphic"])
    return f"url(#{fid})"


def _glowing(el, glow: str | None):
    if glow:
        el["filter"] = glow
    return el


def _edges(dwg: svgwrite.Drawing, g: _Geom, cell: int, st: Style, glow: str | None) -> None:
    top, bottom, left, right = g.edges()
    # First player (top-bottom): solid band. Drawn before the cells, so only
    # its outer half shows.
    for pts in (top, bottom):
        dwg.add(_glowing(dwg.polyline(pts, fill="none", stroke=st.p1_edge,
                                      stroke_width=cell * 0.16, stroke_linejoin="round",
                                      stroke_linecap="round"), glow))
    # Second player (left-right): dashed line just outside the board.
    for pts, side in ((left, -1), (right, 1)):
        off = [(x + side * cell * 0.12, y) for x, y in pts]
        line = dwg.polyline(off, fill="none", stroke=st.p2_edge, stroke_width=1.4,
                            stroke_linejoin="round")
        line["stroke-dasharray"] = f"{cell * 0.12:.1f},{cell * 0.08:.1f}"
        dwg.add(_glowing(line, glow))


def _stones(dwg: svgwrite.Drawing, g: _Geom, stones: np.ndarray, cell: int, st: Style) -> None:
    rad = cell * 0.33
    for (r, c), s in np.ndenumerate(stones):
        if s == 0:
            continue
        cx, cy = g.center(r, c)
        if s > 0:
            dwg.add(dwg.circle((cx, cy), r=rad, fill=st.p1_fill, stroke=st.p1_rim,
                               stroke_width=1.2))
        else:
            dwg.add(dwg.circle((cx, cy), r=rad, fill=BG, stroke=st.p2_rim, stroke_width=1.4))


def _path(dwg: svgwrite.Drawing, g: _Geom, path: list[tuple[int, int]], winner: int,
          cell: int, st: Style, glow: str | None) -> None:
    """The connecting line: from one goal edge, through the stones' centres,
    to the other goal edge."""
    if not path:
        return
    pts = [g.center(*rc) for rc in path]
    # Extend both ends out to the goal edges.
    if winner > 0:
        (x0, y0), (x1, y1) = pts[0], pts[-1]
        pts = [(x0, y0 - g.R), *pts, (x1, y1 + g.R)]
    else:
        (x0, y0), (x1, y1) = pts[0], pts[-1]
        pts = [(x0 - g.w / 2, y0), *pts, (x1 + g.w / 2, y1)]
    colour = st.path[0 if winner > 0 else 1]
    dwg.add(_glowing(dwg.polyline(pts, fill="none", stroke=colour, stroke_width=cell * 0.11,
                                  stroke_linejoin="round", stroke_linecap="round"), glow))
    if st.glow:   # bright core
        dwg.add(dwg.polyline(pts, fill="none", stroke="#ffffff", stroke_width=cell * 0.035,
                             stroke_linejoin="round", stroke_linecap="round",
                             stroke_opacity=0.85))


def _last_move(dwg, g: _Geom, stones: np.ndarray, rc: tuple[int, int] | None, cell: int,
               st: Style, glow: str | None) -> None:
    if rc is None or stones[rc] == 0:
        return
    cx, cy = g.center(*rc)
    fill = st.last if st.glow else (BG if stones[rc] > 0 else BRIGHT)
    dwg.add(_glowing(dwg.circle((cx, cy), r=cell * 0.08, fill=fill), glow))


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
    style: str | Style = "neon",
):
    """Bundle a Hex game into one self-contained, scrubbable SVG animation for
    a notebook.

    ``states`` is a list of pgx Hex states (single or batched, pick the game with
    ``index``), or one state stacked along a leading time axis as ``lax.scan``
    returns it: board shape ``(T, cells)`` or ``(T, batch, cells)``.
    ``heats`` optionally gives one heat array per frame, ``style`` the look
    (see :func:`render`).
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
        frames.append(render(s, cell=cell, last_action=last, heat=heat, style=style).tostring())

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
