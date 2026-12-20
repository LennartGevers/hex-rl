"""The JAX <-> hexlib adapter: rebuilt pgx states must match the states pgx builds itself."""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "hex"))  # hexlib lives in hex/
from hexlib import HexConfig, VecHex, win_rate
from hexlib.agents import make_agent

from hex_rl.hex_env import make_env
from hex_rl.hexlib_adapter import JaxAgent
from hex_rl.simple_agents import make_one_ply_act, random_act

B = 64


@pytest.mark.parametrize("n", [3, 5, 7])
def test_rebuilt_states_match_pgx(n):
    """Play the same random games in pgx and hexlib; compare every position and the step after it."""
    env = make_env(n)
    step = jax.jit(jax.vmap(env.step))
    state = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(0), B))
    vec = VecHex(HexConfig(size=n), B, seed=0)
    agent = JaxAgent(random_act, n)
    rng = np.random.default_rng(0)
    for _ in range(n * n):
        live = ~np.asarray(state.terminated)
        assert (live == ~vec.done.numpy()).all()
        if not live.any():
            break
        rebuilt = agent.states(vec.observe().board)
        obs = np.asarray(state.observation).copy()
        obs[..., 3] = False  # swap rule off: the adapter never shows "can swap"
        np.testing.assert_array_equal(np.asarray(rebuilt.observation)[live], obs[live])
        assert not np.asarray(rebuilt.observation)[..., 3].any()
        mask = np.asarray(state.legal_action_mask).copy()
        mask[:, -1] = False  # pgx offers the swap on move 2, the adapter does not
        np.testing.assert_array_equal(np.asarray(rebuilt.legal_action_mask)[live], mask[live])
        # absolute cells: same in pgx and in hexlib's real board
        actions = np.array([rng.choice(np.flatnonzero(m[:-1])) if m[:-1].any() else 0 for m in mask])
        a = jnp.asarray(actions, dtype=jnp.int32)
        after_rebuilt, state = step(rebuilt, a), step(state, a)
        np.testing.assert_array_equal(np.asarray(after_rebuilt.terminated)[live], np.asarray(state.terminated)[live])
        np.testing.assert_array_equal(np.asarray(after_rebuilt.observation)[live],
                                      np.asarray(state.observation)[live])
        vec.step(torch.as_tensor(actions), absolute=True)


def test_cells_come_back_in_hexlib_view():
    """An agent that plays absolute cell 1 (row 0, col 1) must put a stone there for both colours."""
    n = 5
    agent = JaxAgent(lambda s, k: jnp.full(s.current_player.shape, 1, jnp.int32), n)
    vec = VecHex(HexConfig(size=n), 2)
    vec.step(torch.tensor([0, 0]), absolute=True)  # red at 0, blue to move
    vec.step(agent.act(vec.observe()))
    assert (vec.board[:, 1] == -1).all()  # a blue stone on absolute cell 1


def test_tournament_specs_and_strength():
    cfg = HexConfig(size=5)
    agent = make_agent("hex_rl.simple_agents:one_ply_agent", cfg)
    assert win_rate(cfg, agent, make_agent("random", cfg), 200, seed=0) > 0.8
    assert win_rate(cfg, JaxAgent(make_one_ply_act(5), 5), make_agent("hex_rl.simple_agents:random_agent", cfg),
                    200, seed=1) > 0.8


def test_greedy_act_masks_occupied_cells_and_swap():
    """A fake network that prefers the swap, then cell 0: must never play either once illegal."""
    from hex_rl.simple_agents import make_greedy_act

    n = 5
    pref = jnp.arange(n * n + 1, 0, -1.0).at[-1].set(100.0)  # swap best, then cell 0, 1, ...
    agent = JaxAgent(make_greedy_act(lambda obs: (pref, 0.0)), n)
    vec = VecHex(HexConfig(size=n), 3)
    vec.step(torch.tensor([0, 1, 2]), absolute=True)  # move 2: pgx would allow the swap here
    cells = vec.absolute(agent.act(vec.observe()))
    assert cells.tolist() == [1, 0, 0]


def test_greedy_act_with_the_real_network():
    """An untrained hex_rl.network.Network plays full 7 x 7 games through the adapter."""
    from hex_rl.network import Network
    from hex_rl.simple_agents import make_greedy_act

    n = 7
    net = Network(n, channels=16, num_blocks=1, key=jax.random.PRNGKey(0))
    agent = JaxAgent(make_greedy_act(net), n)
    cfg = HexConfig(size=n)
    assert 0.0 <= win_rate(cfg, agent, make_agent("random", cfg), 20, seed=0) <= 1.0
