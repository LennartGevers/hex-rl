import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hex_rl import knowledge as K
from hex_rl.env import make_env


def make_obs(n, mine=(), opp=(), my_color=0):
    obs = np.zeros((n, n, 4), bool)
    for r, c in mine:
        obs[r, c, 0] = True
    for r, c in opp:
        obs[r, c, 1] = True
    obs[..., 2] = bool(my_color)
    return jnp.asarray(obs)


NB = [(0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1), (1, 0)]


def winner(board, n):
    """board: (n, n) int, 1 = colour 0 (rows), 2 = colour 1 (columns). Full board."""
    for colour, val in ((0, 1), (1, 2)):
        if colour == 1:
            start = [(r, 0) for r in range(n) if board[r, 0] == val]
            goal = lambda r, c: c == n - 1
        else:
            start = [(0, c) for c in range(n) if board[0, c] == val]
            goal = lambda r, c: r == n - 1
        seen, stack = set(start), list(start)
        while stack:
            r, c = stack.pop()
            if goal(r, c):
                return colour
            for dr, dc in NB:
                rr, cc = r + dr, c + dc
                if (
                    0 <= rr < n
                    and 0 <= cc < n
                    and board[rr, cc] == val
                    and (rr, cc) not in seen
                ):
                    seen.add((rr, cc))
                    stack.append((rr, cc))
    raise AssertionError("full Hex board without a winner")


def test_empty_board_distances():
    n = 7
    t = K.distance_targets(make_obs(n))
    np.testing.assert_allclose(t, [1.0, 1.0])


def test_distance_counts_own_stones_and_blocks():
    n = 5
    # Colour 1 connects columns: my stones on row 2, columns 0..2 -> 2 to go.
    obs = make_obs(n, mine=[(2, 0), (2, 1), (2, 2)], my_color=1)
    np.testing.assert_allclose(K.distance_targets(obs)[0] * n, 2)
    # Opponent (colour 0, rows) can go around: still needs n stones.
    np.testing.assert_allclose(K.distance_targets(obs)[1] * n, 5)


def test_winning_chain():
    n = 5
    chain = [(2, c) for c in range(n)]
    obs = make_obs(n, mine=chain + [(0, 0)], opp=[(4, 4)], my_color=1)
    w = np.asarray(K.winning_chain(obs))
    for r, c in chain:
        assert w[r, c] == 1
    assert w.sum() == n


def test_bridge_carrier_and_save():
    n = 7
    a, b = (3, 2), (2, 4)  # offset (-1, 2): carrier (3, 3) and (2, 3)
    p = np.asarray(K.bridge_planes(make_obs(n, mine=[a, b])))
    assert p[3, 3, 0] == 1 and p[2, 3, 0] == 1
    assert p[..., 0].sum() == 2 and p[..., 1].sum() == 0
    p = np.asarray(K.bridge_planes(make_obs(n, mine=[a, b], opp=[(3, 3)])))
    assert p[2, 3, 1] == 1 and p[..., 1].sum() == 1
    # Seen from the opponent's side the same bridge is planes 2/3.
    p = np.asarray(K.bridge_planes(make_obs(n, opp=[a, b])))
    assert p[3, 3, 2] == 1 and p[2, 3, 2] == 1


def test_edge_template_counts_as_bridge():
    n = 7
    # Colour 0 (rows) stone on row 1: the two cells between it and row 0.
    p = np.asarray(K.bridge_planes(make_obs(n, mine=[(1, 3)], my_color=0)))
    assert p[0, 3, 0] == 1 and p[0, 4, 0] == 1


def test_four_in_a_row_neighbours_is_dead():
    n = 7
    c = (3, 3)
    ring = [(c[0] + dr, c[1] + dc) for dr, dc in NB]
    obs = make_obs(n, mine=ring[:4])
    assert bool(K.dead_cells(obs)[c])
    obs = make_obs(n, mine=ring[:3])
    assert not bool(K.dead_cells(obs)[c])


@pytest.mark.parametrize("seed", range(40))
def test_dead_cells_are_sound(seed):
    """Brute force on 4x4: the colour of a dead cell never changes the winner."""
    n = 4
    rng = np.random.default_rng(seed)
    cells = [(r, c) for r in range(n) for c in range(n)]
    k = rng.integers(6, 11)
    filled = rng.permutation(len(cells))[:k]
    board = np.zeros((n, n), int)
    for i in filled:
        board[cells[i]] = rng.integers(1, 3)
    my_color = int(rng.integers(0, 2))
    mine_val = 1 if my_color == 0 else 2
    mine = [x for x in cells if board[x] == mine_val]
    opp = [x for x in cells if board[x] not in (0, mine_val)]
    dead = np.asarray(K.dead_cells(make_obs(n, mine, opp, my_color)))
    empties = [x for x in cells if board[x] == 0]
    for d in [x for x in empties if dead[x]]:
        rest = [x for x in empties if x != d]
        for fill in itertools.product((1, 2), repeat=len(rest)):
            b = board.copy()
            for x, v in zip(rest, fill):
                b[x] = v
            b1, b2 = b.copy(), b.copy()
            b1[d], b2[d] = 1, 2
            assert winner(b1, n) == winner(b2, n)


def test_prune_mask_falls_back():
    n = 3
    legal = jnp.ones(n * n + 1, bool).at[-1].set(False)
    obs = make_obs(n)
    np.testing.assert_array_equal(K.prune_mask(obs, legal), legal)
    none_legal = jnp.zeros(n * n + 1, bool).at[4].set(True)
    # Even if cell 4 were dead, the only legal move stays.
    assert K.prune_mask(obs, none_legal)[4]


def test_features_jit_vmap_on_env_states():
    env = make_env(7)
    state = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(0), 8))
    for a in (24, 10, 30):
        state = jax.vmap(env.step)(state, jnp.full(8, a))
    f = jax.jit(jax.vmap(K.with_features))(state.observation)
    assert f.shape == (8, 7, 7, 4 + K.FEATURE_PLANES)
    assert jnp.isfinite(f).all()
    t = jax.jit(jax.vmap(K.distance_targets))(state.observation)
    assert t.shape == (8, 2)


def test_conventions_match_env_on_random_games():
    """At the end of real pgx games, the winner has distance 0 and a chain."""
    env = make_env(5)
    step = jax.jit(jax.vmap(env.step))
    key = jax.random.PRNGKey(1)
    state = jax.vmap(env.init)(jax.random.split(key, 16))
    done = np.zeros(16, bool)
    final_obs = np.zeros((16, 5, 5, 4), bool)
    for t in range(26):
        key, k = jax.random.split(key)
        logits = jnp.where(state.legal_action_mask, 0.0, -jnp.inf)
        a = jax.random.categorical(k, logits)
        state = step(state, a)
        newly = np.asarray(state.terminated) & ~done
        final_obs[newly] = np.asarray(state.observation)[newly]
        done |= newly
    assert done.all()
    for obs in final_obs:
        obs = jnp.asarray(obs)
        # Observation is from the player to move next, i.e. the loser.
        t = K.distance_targets(obs)
        assert float(t[1]) == 0.0 and float(t[0]) > 0.0
        chain = np.asarray(K.winning_chain(obs))
        assert chain.sum() >= 5 and (chain <= np.asarray(obs[..., 1])).all()
