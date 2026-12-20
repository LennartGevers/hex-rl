"""Batched self-play with mctx.gumbel_muzero_policy.

Structure follows pgx's AlphaZero example: the pgx state itself is the MCTS
embedding, and the true environment is the dynamics model (no learned model).
"""

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import mctx
import numpy as np
import pgx
from pgx.experimental import auto_reset

from hex_rl import knowledge
from hex_rl.network import Network
from hex_rl.replay import Sample


def _legal(state, prune: bool) -> jax.Array:
    """Legal mask, minus provably dead cells when ``prune`` (static)."""
    if not prune:
        return state.legal_action_mask
    return jax.vmap(knowledge.prune_mask)(state.observation, state.legal_action_mask)


def batched_forward(model: Network, obs: jax.Array) -> tuple[jax.Array, jax.Array]:
    return jax.vmap(model)(obs)


def _masked_logits(logits: jax.Array, legal: jax.Array) -> jax.Array:
    logits = logits - jnp.max(logits, axis=-1, keepdims=True)
    return jnp.where(legal, logits, jnp.finfo(logits.dtype).min)


def make_recurrent_fn(env: pgx.Env, static, prune: bool = False):
    """``params`` passed to mctx are the array leaves of the model; ``static``
    is the non-array rest (from eqx.partition)."""

    def recurrent_fn(params, rng_key, action, state):
        del rng_key
        model = eqx.combine(params, static)
        mover = state.current_player
        state = jax.vmap(env.step)(state, action)
        logits, value = batched_forward(model, state.observation)
        logits = _masked_logits(logits, _legal(state, prune))
        batch = action.shape[0]
        reward = state.rewards[jnp.arange(batch), mover]
        # Two-player zero-sum: value is from the next mover's view, so flip sign.
        value = jnp.where(state.terminated, 0.0, value)
        discount = jnp.where(state.terminated, 0.0, -1.0) * jnp.ones_like(value)
        out = mctx.RecurrentFnOutput(
            reward=reward, discount=discount, prior_logits=logits, value=value
        )
        return out, state

    return recurrent_fn


def run_search(
    model: Network,
    env: pgx.Env,
    state,
    key,
    num_simulations: int,
    gumbel_scale: float = 1.0,
    prune: bool = False,
):
    """Gumbel MuZero search. ``prune=True`` removes dead cells (see
    ``hex_rl.knowledge.dead_cells``) from the moves considered, at the root and
    inside the tree."""
    params, static = eqx.partition(model, eqx.is_array)
    logits, value = batched_forward(model, state.observation)
    legal = _legal(state, prune)
    root = mctx.RootFnOutput(
        prior_logits=_masked_logits(logits, legal),
        value=value,
        embedding=state,
    )
    return mctx.gumbel_muzero_policy(
        params=params,
        rng_key=key,
        root=root,
        recurrent_fn=make_recurrent_fn(env, static, prune),
        num_simulations=num_simulations,
        invalid_actions=~legal,
        qtransform=mctx.qtransform_completed_by_mix_value,
        gumbel_scale=gumbel_scale,
    )


class Trajectory(NamedTuple):
    obs: jax.Array  # (T, B, H, W, C)
    policy_tgt: jax.Array  # (T, B, A)
    reward: jax.Array  # (T, B)
    terminated: jax.Array  # (T, B)
    discount: jax.Array  # (T, B)
    # (T, B, n, n) bool: winning chain of the game this step belongs to, or
    # None when chain targets are off
    chain: jax.Array | None = None


def make_selfplay(
    env: pgx.Env,
    batch_size: int,
    num_steps: int,
    num_simulations: int,
    *,
    prune: bool = False,
    chain_targets: bool = False,
):
    """Returns a jitted ``selfplay(model, key) -> (Trajectory, value_tgt, value_mask)``.

    Runs ``batch_size`` games in parallel for ``num_steps`` moves, resetting
    finished games. Samples whose game did not finish inside the window get
    ``value_mask == False``. ``prune`` drops dead cells from the search;
    ``chain_targets`` fills ``Trajectory.chain`` with each game's final
    winning chain (for the auxiliary chain head).
    """
    step_fn = jax.vmap(auto_reset(env.step, env.init))
    plain_step = jax.vmap(env.step)

    @eqx.filter_jit
    def selfplay(model: Network, key: jax.Array):
        key, sub = jax.random.split(key)
        state = jax.vmap(env.init)(jax.random.split(sub, batch_size))

        def body(state, key):
            k1, k2 = jax.random.split(key)
            out = run_search(
                model, env, state, k1, num_simulations, gumbel_scale=1.0, prune=prune
            )
            mover = state.current_player
            next_state = step_fn(state, out.action, jax.random.split(k2, batch_size))
            chain = None
            if chain_targets:
                # The position right after the move, before auto-reset wipes it.
                after = plain_step(state, out.action)
                chain = jax.vmap(knowledge.winning_chain)(after.observation) > 0
            data = Trajectory(
                obs=state.observation,
                policy_tgt=out.action_weights,
                reward=next_state.rewards[jnp.arange(batch_size), mover],
                terminated=next_state.terminated,
                discount=jnp.where(next_state.terminated, 0.0, -1.0)
                * jnp.ones(batch_size),
                chain=chain,
            )
            return next_state, data

        _, traj = jax.lax.scan(body, state, jax.random.split(key, num_steps))

        # Backward pass: value target from the mover's view at each step.
        def back(carry, t):
            v = traj.reward[t] + traj.discount[t] * carry
            return v, v

        _, value_tgt = jax.lax.scan(
            back, jnp.zeros(batch_size), jnp.arange(num_steps)[::-1]
        )
        value_tgt = value_tgt[::-1]
        # Valid iff the game this step belongs to finished inside the window.
        value_mask = jnp.cumsum(traj.terminated[::-1], axis=0)[::-1] >= 1
        if chain_targets:
            # Spread each game's final chain back over its earlier moves.
            def back_chain(carry, t):
                c = jnp.where(traj.terminated[t][:, None, None], traj.chain[t], carry)
                return c, c

            _, chain = jax.lax.scan(
                back_chain, jnp.zeros_like(traj.chain[0]), jnp.arange(num_steps)[::-1]
            )
            traj = traj._replace(chain=chain[::-1])
        return traj, value_tgt, value_mask

    return selfplay


def to_samples(traj: Trajectory, value_tgt: jax.Array, value_mask: jax.Array) -> Sample:
    mask = np.asarray(value_mask).reshape(-1)
    obs = np.asarray(traj.obs)
    obs = obs.reshape(-1, *obs.shape[2:])[mask]
    pol = np.asarray(traj.policy_tgt)
    pol = pol.reshape(-1, pol.shape[-1])[mask]
    val = np.asarray(value_tgt).reshape(-1)[mask]
    chain = None
    if traj.chain is not None:
        chain = np.asarray(traj.chain)
        chain = chain.reshape(-1, *chain.shape[2:])[mask]
    return Sample(obs, pol, val, chain)
