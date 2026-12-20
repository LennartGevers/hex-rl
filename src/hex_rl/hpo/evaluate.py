"""Score a trained network by playing fixed opponents.

The HPO objective is the score against fixed anchors at a fixed play-time
search (16 simulations, decided 2026-12-20). In-process JAX opponents are
used here so trials stay fast on the GPU:

* ``one_ply`` -- wins at once if it can, else blocks, else random
* ``path_bridge`` -- a scripted shortest-path + bridge bot (stronger; the
  default anchor at every rung, see ``make_path_bridge_act``)
* ``random``

Stronger anchors from the PyTorch engine in ``hex/`` (need the ``hexlib``
extra: ``uv sync --extra hexlib``), used at the final rung:

* ``bridge``, ``path`` -- hexlib's scripted bots
* ``strong7``, ``medium7`` (or any ``strongN`` / ``mediumN``) -- the trained
  networks in ``hex/opponents/``
* a path to any other hexlib network file

hexlib games are played in pairs from the same 2-stone random opening with
colours exchanged (``hexlib.evaluate``), and the JAX agent plays through
``hex_rl.hexlib_adapter.JaxAgent``.
"""

import functools
import re
import sys
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp

from hex_rl import knowledge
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


@functools.cache
def _search_fn(size: int, num_simulations: int, prune: bool):
    """One jitted search per (board, sims, prune), shared by every rung and trial.

    The model is an argument, so a new model of the same architecture reuses
    the compiled code instead of compiling again at every rung.
    """
    env = make_env(size)

    @eqx.filter_jit
    def act(model, state, key):
        if num_simulations == 0:
            logits, _ = jax.vmap(model)(state.observation)
            return jnp.where(state.legal_action_mask, logits, -jnp.inf).argmax(-1)
        return run_search(
            model, env, state, key, num_simulations, gumbel_scale=0.0, prune=prune
        ).action

    return act


def make_path_bridge_act(size: int, defence: float = 0.5, noise: float = 0.1):
    """A scripted bot in JAX, in the spirit of hexlib's ``bridge`` bot.

    In order: win at once; block an immediate win; save one of its own bridges
    the opponent just cut into; otherwise play where its own shortest
    connection and the opponent's cross (minimise my distance through the
    cell + ``defence`` x the opponent's), with a little noise to vary games.
    Runs in-process on the GPU, so trials need no torch to meet a real anchor.
    """
    env = make_env(size)
    n = size * size

    def one(state, key):
        cells = jnp.arange(n)
        legal = state.legal_action_mask[:n]
        win = jax.vmap(lambda a: env.step(state, a).terminated)(cells) & legal
        x = state._x
        them = state.replace(_x=x._replace(board=-x.board, step_count=x.step_count + 1))
        block = jax.vmap(lambda a: env.step(them, a).terminated)(cells) & legal
        obs = state.observation
        save = knowledge.bridge_planes(obs)[..., 1].reshape(n) > 0
        save = save & legal
        d = knowledge.distance_maps(obs)
        through_me = (d[..., 0] + d[..., 1] - 1.0).reshape(n)
        through_opp = (d[..., 2] + d[..., 3] - 1.0).reshape(n)
        cost = through_me + defence * through_opp
        cost = cost + noise * jax.random.uniform(key, (n,))
        cost = jnp.where(legal, cost, jnp.inf)
        best = cells == jnp.argmin(cost)
        pick = jnp.where(
            win.any(),
            win,
            jnp.where(block.any(), block, jnp.where(save.any(), save, best)),
        )
        k2 = jax.random.fold_in(key, 1)
        return jax.random.categorical(k2, jnp.where(pick, 0.0, -jnp.inf))

    step = jax.jit(jax.vmap(one))
    return lambda state, key: step(
        state, jax.random.split(key, state.current_player.shape[0])
    )


def make_search_act(model, env, num_simulations: int, prune: bool = False):
    """Greedy Gumbel search (no noise); ``num_simulations=0`` = raw policy argmax."""
    act = _search_fn(env.size, num_simulations, prune)
    return lambda state, key: act(model, state, key)


@functools.cache
def _step_fn(size: int):
    return jax.jit(jax.vmap(make_env(size).step))


@functools.cache
def opponent(name: str, size: int):
    if name == "one_ply":
        return make_one_ply_act(size)
    if name == "path_bridge":
        return make_path_bridge_act(size)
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
    step = _step_fn(env.size)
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


JAX_OPPONENTS = ("one_ply", "random", "path_bridge")
HEX_DIR = Path(__file__).resolve().parents[3] / "hex"


def _hexlib():
    """Import hexlib from ``hex/`` (it is not an installed package)."""
    if str(HEX_DIR) not in sys.path:
        sys.path.insert(0, str(HEX_DIR))
    import hexlib
    from hexlib.agents import make_agent

    return hexlib, make_agent


def hexlib_spec(name: str) -> str:
    """``strong7`` -> ``hex/opponents/strong7.pt``; bots and paths pass through."""
    if re.fullmatch(r"(strong|medium)\d+", name):
        return str(HEX_DIR / "opponents" / f"{name}.pt")
    return name


def hexlib_match(act_fn, size: int, name: str, num_games: int, seed: int = 0) -> float:
    """Win rate of a JAX ``act_fn`` against a hexlib bot or network."""
    hexlib, make_agent = _hexlib()
    from hex_rl.hexlib_adapter import JaxAgent

    cfg = hexlib.HexConfig(size=size)
    spec = hexlib_spec(name)
    if spec.endswith(".pt"):
        trained_for = hexlib.load_network(spec)[1].size
        if trained_for != size:
            raise ValueError(
                f"{spec} plays {trained_for}x{trained_for}, not {size}x{size}"
            )
    agent = JaxAgent(act_fn, size, seed=seed, name="hpo-agent")
    opp = make_agent(spec, cfg)
    return hexlib.win_rate(cfg, agent, opp, num_games, seed=seed)


def score(
    model,
    env,
    opponents=("one_ply",),
    num_games: int = 128,
    num_simulations: int = 16,
    seed: int = 0,
    prune: bool = False,
) -> dict:
    """Score against each opponent, plus their mean under ``"mean"``.

    Names in ``JAX_OPPONENTS`` play in-process; anything else (``bridge``,
    ``strong7``, a ``.pt`` path) plays through hexlib.
    """
    key = jax.random.PRNGKey(seed)
    agent = make_search_act(model, env, num_simulations, prune=prune)
    out = {}
    for name in opponents:
        key, k = jax.random.split(key)
        if name in JAX_OPPONENTS:
            out[name] = play_match(env, agent, opponent(name, env.size), num_games, k)
        else:
            out[name] = hexlib_match(agent, env.size, name, num_games, seed)
    out["mean"] = sum(out[n] for n in opponents) / len(opponents)
    return out
