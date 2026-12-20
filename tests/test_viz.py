import itertools

import jax
import numpy as np
import pytest

from hex_rl.env import make_env
from hex_rl.viz import animate, play_random_game, render, stone_board, winning_chain


@pytest.mark.parametrize("size,seed", [(5, 0), (7, 1), (7, 2), (9, 3)])
def test_winner_matches_pgx(size, seed):
    game = play_random_game(size, seed)
    for s in game[:-1]:
        assert winning_chain(stone_board(s))[0] == 0
    end = game[-1]
    assert bool(end.terminated)
    colour, chain = winning_chain(stone_board(end))
    # pgx: the player who just moved won; its colour is (moves - 1) % 2.
    moves = len(game) - 1
    assert colour == (1 if (moves - 1) % 2 == 0 else -1)
    winner_id = int(end._player_order[0 if colour == 1 else 1])
    assert float(end.rewards[winner_id]) == 1.0
    assert chain


def test_stone_board_alternates_colours():
    game = play_random_game(7, 4)
    for t in range(1, len(game)):
        b0, b1 = stone_board(game[t - 1]), stone_board(game[t])
        new = b1[b0 != b1]
        assert new.tolist() == [1 if (t - 1) % 2 == 0 else -1]


def test_render_single_and_batched():
    env = make_env(7)
    state = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(0), 3))
    state = jax.vmap(env.step)(state, jax.numpy.array([0, 24, 48]))
    with pytest.raises(ValueError):
        render(state)
    svg = render(state, index=1, last_action=24, heat=np.arange(50)).tostring()
    assert svg.startswith("<svg") and svg.count("<polygon") == 49


def test_animate_list_and_stacked():
    game = play_random_game(5, 0)
    html = animate(game).data
    assert html.count("<svg") == len(game)
    stacked = jax.tree.map(lambda *a: np.stack(a), *game)
    assert animate(stacked).data.count("<svg") == len(game)


@pytest.mark.parametrize("size,seed", [(5, 0), (7, 1), (7, 5), (9, 3)])
def test_winning_path_connects_edges(size, seed):
    from hex_rl.viz import winning_path

    stones = stone_board(play_random_game(size, seed)[-1])
    colour, path = winning_path(stones)
    axis = 0 if colour > 0 else 1
    assert path[0][axis] == 0 and path[-1][axis] == size - 1
    assert all(stones[rc] == colour for rc in path)
    for (r0, c0), (r1, c1) in itertools.pairwise(path):
        assert (r1 - r0, c1 - c0) in {(0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1)}


def test_styles():
    end = play_random_game(5, 0)[-1]
    neon, grey = render(end).tostring(), render(end, style="grey").tostring()
    assert "filter" in neon and "#00f0ff" in neon
    assert "filter" not in grey and "#00f0ff" not in grey
