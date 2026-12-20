"""Hex knowledge computed from the rules: distances, bridges, dead cells.

These are the "inductive bias" mechanisms from the HPO plan. Every function
takes ONE pgx-style observation of shape ``(n, n, 4)`` (bool, current
player's view, as produced by ``hex_rl.env``) and is pure JAX, so it can be
jitted and vmapped inside self-play and search.

Board layout (from pgx): ``action = r * n + c`` and ``obs[r, c]``.
Colour 0 (pgx's first player) connects row 0 to row n-1; colour 1 connects
column 0 to column n-1 (checked against real pgx games in the tests).
Observation planes: 0 = my stones, 1 = opponent stones, 2 = my colour.

Main entry points:
    * :func:`features` -- extra input planes for the network.
    * :func:`distance_targets` -- auxiliary regression targets.
    * :func:`winning_chain` -- per-cell auxiliary target from a finished game.
    * :func:`prune_mask` -- legal-action mask with provably dead cells removed.
"""

import jax
import jax.numpy as jnp

# Neighbour directions (dr, dc) in cyclic order around a cell: consecutive
# entries are adjacent to each other. Matches pgx's neighbour set.
DIRS = ((0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1), (1, 0))

# Bridge offsets: the sum of two consecutive directions; the carrier is those
# two neighbour cells.
BRIDGES = tuple(
    (
        (DIRS[i][0] + DIRS[(i + 1) % 6][0], DIRS[i][1] + DIRS[(i + 1) % 6][1]),
        DIRS[i],
        DIRS[(i + 1) % 6],
    )
    for i in range(6)
)

# Cell codes used internally.
EMPTY, MINE, OPP, NONE = 0, 1, 2, 3

BIG = 1e3  # "unreachable" distance


def _shift(x: jax.Array, dr: int, dc: int, fill) -> jax.Array:
    """``out[r, c] = x[r + dr, c + dc]``, with ``fill`` off the board."""
    n0, n1 = x.shape
    pad = jnp.pad(x, ((1 + 2, 1 + 2), (1 + 2, 1 + 2)), constant_values=fill)
    return jax.lax.dynamic_slice(pad, (3 + dr, 3 + dc), (n0, n1))


def _split(obs: jax.Array):
    mine = obs[..., 0].astype(bool)
    opp = obs[..., 1].astype(bool)
    my_color = obs[0, 0, 2].astype(jnp.int32)
    return mine, opp, my_color


def _codes(obs: jax.Array) -> jax.Array:
    mine, opp, _ = _split(obs)
    return jnp.where(mine, MINE, jnp.where(opp, OPP, EMPTY)).astype(jnp.int32)


def _edge_owner_codes(my_color: jax.Array):
    """Code of the off-board 'stone' past a row edge and past a column edge.

    Colour 0 owns the row edges (r < 0, r >= n), colour 1 the column edges.
    """
    row_edge = jnp.where(my_color == 0, MINE, OPP)
    col_edge = jnp.where(my_color == 1, MINE, OPP)
    return row_edge, col_edge


def neighbour_codes(obs: jax.Array) -> jax.Array:
    """``(n, n, 6)`` codes of the six neighbours in cyclic order.

    Off-board neighbours count as a stone of the player who owns that edge.
    A neighbour that is off-board past both a row and a column edge (the two
    acute corners) is ``NONE``, which matches no colour, to stay sound.
    """
    codes = _codes(obs)
    n = codes.shape[0]
    _, _, my_color = _split(obs)
    row_edge, col_edge = _edge_owner_codes(my_color)
    r = jnp.arange(n)[:, None]
    c = jnp.arange(n)[None, :]
    out = []
    for dr, dc in DIRS:
        rr, cc = r + dr, c + dc
        off_r = (rr < 0) | (rr >= n)
        off_c = (cc < 0) | (cc >= n)
        inner = _shift(codes, dr, dc, NONE)
        v = jnp.where(
            off_r & off_c,
            NONE,
            jnp.where(off_r, row_edge, jnp.where(off_c, col_edge, inner)),
        )
        out.append(v)
    return jnp.stack(out, -1)


def dead_cells(obs: jax.Array) -> jax.Array:
    """Empty cells that provably cannot affect the result, ``(n, n)`` bool.

    Two classic local patterns (Henderson, MoHex inferior-cell analysis):
      * four or more consecutive neighbours of one colour;
      * three consecutive neighbours of one colour and the other three of
        the other colour.
    In both, each colour's neighbours already form one connected group (edges
    count as stones of their owner), so a stone here connects nothing new for
    either player. GUESS: these two patterns only; captured and dominated
    cells are a later step.
    """
    nb = neighbour_codes(obs)
    empty = _codes(obs) == EMPTY
    dead = jnp.zeros(empty.shape, bool)
    for colour in (MINE, OPP):
        is_c = nb == colour
        for start in range(6):
            run4 = jnp.all(
                jnp.stack([is_c[..., (start + k) % 6] for k in range(4)], -1), -1
            )
            dead = dead | run4
    # 3 + 3 split.
    for start in range(6):
        a = [nb[..., (start + k) % 6] for k in range(3)]
        b = [nb[..., (start + 3 + k) % 6] for k in range(3)]
        for ca, cb in ((MINE, OPP), (OPP, MINE)):
            split = jnp.all(
                jnp.stack([x == ca for x in a] + [x == cb for x in b], -1), -1
            )
            dead = dead | split
    return dead & empty


def prune_mask(obs: jax.Array, legal: jax.Array) -> jax.Array:
    """Legal-action mask (``n*n + 1``) with dead cells removed.

    Falls back to ``legal`` if pruning would leave no move.
    """
    dead = dead_cells(obs).reshape(-1)
    pruned = legal.at[: dead.shape[0]].set(legal[: dead.shape[0]] & ~dead)
    return jnp.where(pruned.any(), pruned, legal)


def bridge_planes(obs: jax.Array) -> jax.Array:
    """``(n, n, 4)`` float planes about bridges.

    0: carrier cells of my intact bridges (both carrier cells empty)
    1: my save points: the empty carrier cell of my bridge whose other carrier
       the opponent just took (must answer there or lose the link)
    2, 3: the same for the opponent's bridges.
    Edge templates (a stone on the second row with two empty cells to its
    edge) count as bridges to the edge.
    """
    codes = _codes(obs)
    n = codes.shape[0]
    _, _, my_color = _split(obs)
    row_edge, col_edge = _edge_owner_codes(my_color)
    r = jnp.arange(n)[:, None]
    c = jnp.arange(n)[None, :]

    def at(dr, dc):
        rr, cc = r + dr, c + dc
        off_r = (rr < 0) | (rr >= n)
        off_c = (cc < 0) | (cc >= n)
        inner = _shift(codes, dr, dc, NONE)
        return jnp.where(
            off_r & off_c,
            NONE,
            jnp.where(off_r, row_edge, jnp.where(off_c, col_edge, inner)),
        )

    planes = []
    for colour, other in ((MINE, OPP), (OPP, MINE)):
        carrier = jnp.zeros((n, n), jnp.float32)
        save = jnp.zeros((n, n), jnp.float32)
        # For each cell x, ask: is x a carrier cell of a bridge of `colour`?
        # A bridge a--b with carrier {x, y}: x = a + d1, y = a + d2, b = a + d1 + d2.
        # Seen from x: a = x - d1, b = x + d2, y = x - d1 + d2.
        for _, d1, d2 in BRIDGES:
            for p, q in ((d1, d2), (d2, d1)):
                a = at(-p[0], -p[1])
                b = at(q[0], q[1])
                y = at(q[0] - p[0], q[1] - p[1])
                x = codes
                ends = (a == colour) & (b == colour)
                # At least one end must be a real stone (not two edges).
                a_real = (
                    ((r - p[0]) >= 0)
                    & ((r - p[0]) < n)
                    & ((c - p[1]) >= 0)
                    & ((c - p[1]) < n)
                )
                b_real = (
                    ((r + q[0]) >= 0)
                    & ((r + q[0]) < n)
                    & ((c + q[1]) >= 0)
                    & ((c + q[1]) < n)
                )
                ends = ends & (a_real | b_real)
                y_real = (
                    ((r + q[0] - p[0]) >= 0)
                    & ((r + q[0] - p[0]) < n)
                    & ((c + q[1] - p[1]) >= 0)
                    & ((c + q[1] - p[1]) < n)
                )
                intact = ends & (x == EMPTY) & (y == EMPTY) & y_real
                threatened = ends & (x == EMPTY) & (y == other) & y_real
                carrier = jnp.maximum(carrier, intact.astype(jnp.float32))
                save = jnp.maximum(save, threatened.astype(jnp.float32))
        planes += [carrier, save]
    return jnp.stack(planes, -1)


def _relax(cost: jax.Array, source: jax.Array, iters: int) -> jax.Array:
    """Shortest path where entering a cell costs ``cost`` (BIG = blocked).

    ``source[r, c]`` is True for cells adjacent to the start edge; their
    distance starts at their own cost. Returns the distance to every cell,
    including the cell's own cost.
    """
    dist = jnp.where(source, cost, BIG)

    def step(d):
        best = d
        for dr, dc in DIRS:
            best = jnp.minimum(best, _shift(d, dr, dc, BIG) + cost)
        return jnp.minimum(best, BIG)

    # Iterate to a fixed point (at most ``iters`` sweeps; usually ~2n).
    def cond(carry):
        i, _d, changed = carry
        return changed & (i < iters)

    def body(carry):
        i, d, _ = carry
        nd = step(d)
        return i + 1, nd, jnp.any(nd != d)

    _, dist, _ = jax.lax.while_loop(cond, body, (0, dist, jnp.array(True)))
    return dist


def distance_maps(obs: jax.Array) -> jax.Array:
    """``(n, n, 4)``: for me and the opponent, the number of stones still to
    place to reach each cell from each of the player's two edges.

    Own stones cost 0, empty cells 1, opponent stones block. Plain one-step
    adjacency (no bridges): GUESS that the bridge planes carry that signal.
    """
    mine, opp, my_color = _split(obs)
    n = mine.shape[0]
    idx = jnp.arange(n)
    out = []
    for me, them, colour in ((mine, opp, my_color), (opp, mine, 1 - my_color)):
        cost = jnp.where(me, 0.0, jnp.where(them, BIG, 1.0))
        # colour 0: rows 0 and n-1; colour 1: columns 0 and n-1.
        first = jnp.where(colour == 1, idx[None, :] == 0, idx[:, None] == 0)
        last = jnp.where(colour == 1, idx[None, :] == n - 1, idx[:, None] == n - 1)
        first = jnp.broadcast_to(first, (n, n))
        last = jnp.broadcast_to(last, (n, n))
        out.append(_relax(cost, first, n * n))
        out.append(_relax(cost, last, n * n))
    return jnp.stack(out, -1)


def distance_targets(obs: jax.Array) -> jax.Array:
    """``(2,)``: stones I still need to connect, and stones the opponent needs,
    each divided by ``n`` and clipped to ``[0, 1]`` (blocked = 1)."""
    d = distance_maps(obs)
    mine, opp, _ = _split(obs)
    n = mine.shape[0]
    cost_me = jnp.where(mine, 0.0, jnp.where(opp, BIG, 1.0))
    cost_opp = jnp.where(opp, 0.0, jnp.where(mine, BIG, 1.0))
    through_me = d[..., 0] + d[..., 1] - cost_me
    through_opp = d[..., 2] + d[..., 3] - cost_opp
    return jnp.clip(jnp.stack([through_me.min(), through_opp.min()]) / n, 0.0, 1.0)


def features(obs: jax.Array) -> jax.Array:
    """Extra input planes, ``(n, n, FEATURE_PLANES)`` float32:

    0-3: distance maps (me from edge A, B; opponent from edge A, B), / n, clipped
    4-5: cells on one of my / the opponent's shortest connections
    6-9: bridge planes (my carriers, my save points, opponent's carriers, saves)
    10: dead cells
    """
    mine, opp, _ = _split(obs)
    n = mine.shape[0]
    d = distance_maps(obs)
    cost_me = jnp.where(mine, 0.0, jnp.where(opp, BIG, 1.0))
    cost_opp = jnp.where(opp, 0.0, jnp.where(mine, BIG, 1.0))
    t_me = d[..., 0] + d[..., 1] - cost_me
    t_opp = d[..., 2] + d[..., 3] - cost_opp
    on_me = (t_me <= t_me.min()) & (t_me < BIG / 2)
    on_opp = (t_opp <= t_opp.min()) & (t_opp < BIG / 2)
    dist = jnp.clip(d / n, 0.0, 1.0)
    planes = [
        dist,
        on_me[..., None].astype(jnp.float32),
        on_opp[..., None].astype(jnp.float32),
        bridge_planes(obs),
        dead_cells(obs)[..., None].astype(jnp.float32),
    ]
    return jnp.concatenate(planes, -1)


FEATURE_PLANES = 11


def with_features(obs: jax.Array) -> jax.Array:
    """Raw pgx planes (as float) followed by :func:`features`: ``(n, n, 4 + 11)``."""
    return jnp.concatenate([obs.astype(jnp.float32), features(obs)], -1)


def winning_chain(obs: jax.Array) -> jax.Array:
    """Per-cell target from a finished position, ``(n, n)`` float32.

    1 on stones that belong to a group touching both of its owner's edges
    (the winning chain), 0 elsewhere. Use the observation of the final
    position, from any player's view.
    """
    mine, opp, my_color = _split(obs)
    n = mine.shape[0]
    idx = jnp.arange(n)
    out = jnp.zeros((n, n), bool)
    for stones, colour in ((mine, my_color), (opp, 1 - my_color)):
        cost = jnp.where(stones, 0.0, BIG)
        first = jnp.broadcast_to(
            jnp.where(colour == 1, idx[None, :] == 0, idx[:, None] == 0), (n, n)
        )
        last = jnp.broadcast_to(
            jnp.where(colour == 1, idx[None, :] == n - 1, idx[:, None] == n - 1), (n, n)
        )
        a = _relax(cost, first & stones, n * n)
        b = _relax(cost, last & stones, n * n)
        out = out | (stones & (a < 0.5) & (b < 0.5))
    return out.astype(jnp.float32)
