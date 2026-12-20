"""Score a trained network by playing fixed opponents.

The HPO objective is the score against fixed anchors at a fixed play-time
search (16 simulations, decided 2026-12-20). In-process JAX opponents are
used here so trials stay fast on the GPU:

* ``one_ply`` -- wins at once if it can, else blocks, else random
* ``random``

GUESS / TODO: add the hexlib ``bridge`` bot and ``strong7.pt`` through
``hex_rl.hexlib_adapter`` for the final rung once the torch extra is
installed on the HPO machine; they are stronger yardsticks.
"""

import equinox as eqx
import jax
import jax.numpy as jnp

from hex_rl.env import make_env
from hex_rl.selfplay import run_search


# Same logic as hex_rl.simple_agents, copied so HPO does not need torch
# (simple_agents imports the hexlib adapter, which imports torch).
def random_act(state, key):
    """A uniformly random legal action."""
    return jax.random.categorical(
        key, jnp.where(state.legal_action_mask, 0.0, -jnp.inf)
    )


def make_one_ply_act(size: int):
    """Wins at once if it can, else blocks an immediate win, else random."""
    env = make_env(size)
    n = size * size

    def one(state, key):
        cells = jnp.arange(n)
        legal = state.legal_action_mask[:n]
        win = jax.vmap(lambda a: env.step(state, a).terminated)(cells) & legal
        x = state._x
        them = state.replace(_x=x._replace(board=-x.board, step_count=x.step_count + 1))
        block = jax.vmap(lambda a: env.step(them, a).terminated)(cells) & legal
        urgent = jnp.where(win.any(), win, block)
        pick = jnp.where(urgent.any(), urgent, legal)
        return jax.random.categorical(key, jnp.where(pick, 0.0, -jnp.inf))

    step = jax.jit(jax.vmap(one))
    return lambda state, key: step(
        state, jax.random.split(key, state.current_player.shape[0])
    )


def make_search_act(model, env, num_simulations: int):
    """Greedy Gumbel search (no noise); ``num_simulations=0`` = raw policy argmax."""

    @eqx.filter_jit
    def act(model, state, key):
        if num_simulations == 0:
            logits, _ = jax.vmap(model)(state.observation)
            return jnp.where(state.legal_action_mask, logits, -jnp.inf).argmax(-1)
        return run_search(
            model, env, state, key, num_simulations, gumbel_scale=0.0
        ).action

    return lambda state, key: act(model, state, key)


def opponent(name: str, size: int):
    if name == "one_ply":
        return make_one_ply_act(size)
    if name == "random":
        step = jax.jit(jax.vmap(random_act))
        return lambda state, key: step(
            state, jax.random.split(key, state.current_player.shape[0])
        )
    raise ValueError(f"unknown opponent {name!r}")


def play_match(env, agent_act, opp_act, num_games: int, key) -> float:
    """Score of ``agent_act`` in [0, 1] over ``num_games`` games.

    The agent is pgx player 0; pgx picks who moves first at random per game,
    so the agent plays both colours.
    """
    key, sub = jax.random.split(key)
    state = jax.vmap(env.init)(jax.random.split(sub, num_games))
    step = jax.jit(jax.vmap(env.step))
    score = jnp.zeros(num_games)
    for _ in range(env.size * env.size):
        if bool(state.terminated.all()):
            break
        key, k1, k2 = jax.random.split(key, 3)
        a = jnp.where(
            state.current_player == 0, agent_act(state, k1), opp_act(state, k2)
        )
        # Finished games: play any legal-looking action; pgx ignores steps after the end.
        state = step(state, a)
        score = score + state.rewards[:, 0]
    return float(((score + 1) / 2).mean())


def score(
    model,
    env,
    opponents=("one_ply",),
    num_games: int = 128,
    num_simulations: int = 16,
    seed: int = 0,
) -> dict:
    """Score against each opponent, plus their mean under ``"mean"``."""
    key = jax.random.PRNGKey(seed)
    agent = make_search_act(model, env, num_simulations)
    out = {}
    for name in opponents:
        key, k = jax.random.split(key)
        out[name] = play_match(env, agent, opponent(name, env.size), num_games, k)
    out["mean"] = sum(out[n] for n in opponents) / len(opponents)
    return out
