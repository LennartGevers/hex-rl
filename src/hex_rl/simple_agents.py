"""Simple JAX agents: templates for `act_fn`, and to check the adapter.

Use them in the tournament as `package.module:factory`, from `hex/`:

    ../.venv/bin/python tournament.py bridge hex_rl.simple_agents:one_ply_agent hex_rl.simple_agents:random_agent
"""

import jax
import jax.numpy as jnp
import pgx.hex

from .hex_env import make_env
from .hexlib_adapter import ActFn, JaxAgent


def random_act(state: pgx.hex.State, key: jax.Array) -> jax.Array:
    """A uniformly random legal action."""
    logits = jnp.where(state.legal_action_mask, 0.0, -jnp.inf)
    return jax.random.categorical(key, logits)


def make_one_ply_act(size: int) -> ActFn:
    """Wins at once if it can, else blocks an immediate win of the opponent, else random.

    Uses only `env.step` on the rebuilt state, like the `recurrent_fn` of an
    MCTS would: if the chain ids were rebuilt wrongly, it would miss wins.
    """
    env = make_env(size)
    N = size * size

    def one(state, key):
        cells = jnp.arange(N)
        legal = state.legal_action_mask[:N]
        win = jax.vmap(lambda a: env.step(state, a).terminated)(cells) & legal
        # the opponent's wins: let me "pass" by giving the move to the opponent on the same board
        x = state._x
        them = state.replace(_x=x._replace(board=-x.board, step_count=x.step_count + 1))
        block = jax.vmap(lambda a: env.step(them, a).terminated)(cells) & legal
        urgent = jnp.where(win.any(), win, block)
        pick = jnp.where(urgent.any(), urgent, legal)
        return jax.random.categorical(key, jnp.where(pick, 0.0, -jnp.inf))

    step = jax.jit(jax.vmap(one))
    return lambda state, key: step(state, jax.random.split(key, state.current_player.shape[0]))


def make_greedy_act(net) -> ActFn:
    """For a network `obs [n, n, 4] -> (logits [n * n + 1], value)`: the legal action with the highest logit.

    Fits `hex_rl.network.Network`. No search: this measures the raw policy.
    """

    @jax.jit
    def act(state, key):
        logits, _ = jax.vmap(net)(state.observation)
        return jnp.where(state.legal_action_mask, logits, -jnp.inf).argmax(1)

    return act


def random_agent(cfg) -> JaxAgent:
    return JaxAgent(jax.jit(random_act), cfg.size, name="jax-random")


def one_ply_agent(cfg) -> JaxAgent:
    return JaxAgent(make_one_ply_act(cfg.size), cfg.size, name="jax-one-ply")
