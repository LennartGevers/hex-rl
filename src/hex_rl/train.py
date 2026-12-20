"""AlphaZero-style training loop for Hex: self-play -> replay buffer -> SGD.

Run with ``uv run hex-rl --help``.
"""

import argparse
import dataclasses
import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from hex_rl.env import make_env
from hex_rl.network import BOARD_SIZE, Network, make_network
from hex_rl.replay import ReplayBuffer, Sample
from hex_rl.selfplay import batched_forward, make_selfplay, run_search, to_samples


@dataclasses.dataclass
class Config:
    # All defaults below are GUESSES for a quick 7x7 run on CPU, not tuned.
    board_size: int = BOARD_SIZE
    seed: int = 0
    iterations: int = 100
    # self-play
    selfplay_batch: int = 64  # parallel games
    selfplay_steps: int = 0  # moves per rollout; 0 = 2 * (cells + 1)
    num_simulations: int = 16
    # replay / training
    buffer_capacity: int = 100_000
    min_buffer: int = 2_000
    train_batch: int = 256
    train_steps_per_iter: int = 50
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    value_loss_weight: float = 1.0
    # network: "resnet" or "transformer"; only that kind's fields below are used
    network: str = "resnet"
    channels: int = 64  # resnet
    num_blocks: int = 4  # resnet
    d_model: int = 64  # transformer
    num_layers: int = 4  # transformer
    num_heads: int = 4  # transformer
    mlp_ratio: int = 2  # transformer
    # evaluation / checkpoints
    eval_every: int = 10
    eval_games: int = 128
    eval_simulations: int = 16
    checkpoint_dir: str = "checkpoints"


def loss_fn(model: Network, batch: Sample, value_weight: float):
    logits, value = batched_forward(model, batch.obs)
    policy_loss = optax.softmax_cross_entropy(logits, batch.policy_tgt).mean()
    value_loss = optax.l2_loss(value, batch.value_tgt).mean()
    return policy_loss + value_weight * value_loss, (policy_loss, value_loss)


def make_train_step(optimizer: optax.GradientTransformation, value_weight: float):
    @eqx.filter_jit
    def train_step(model, opt_state, batch: Sample):
        (loss, (pl, vl)), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(
            model, batch, value_weight
        )
        updates, opt_state = optimizer.update(
            grads, opt_state, eqx.filter(model, eqx.is_array)
        )
        model = eqx.apply_updates(model, updates)
        return model, opt_state, {"loss": loss, "policy_loss": pl, "value_loss": vl}

    return train_step


def make_eval_vs_random(env, num_games: int, num_simulations: int):
    """Win rate of (network + greedy Gumbel search) against a uniform random player.

    pgx randomises which player moves first, so the agent plays both colours.
    """
    max_steps = env.size * env.size + 2

    @eqx.filter_jit
    def evaluate(model: Network, key: jax.Array):
        key, sub = jax.random.split(key)
        state = jax.vmap(env.init)(jax.random.split(sub, num_games))
        agent = 0  # agent is player id 0; pgx assigns colours randomly

        def body(carry, key):
            state, ret = carry
            k1, k2 = jax.random.split(key)
            out = run_search(model, env, state, k1, num_simulations, gumbel_scale=0.0)
            rand_logits = jnp.where(state.legal_action_mask, 0.0, -jnp.inf)
            rand_action = jax.random.categorical(k2, rand_logits)
            action = jnp.where(state.current_player == agent, out.action, rand_action)
            state = jax.vmap(env.step)(state, action)
            return (state, ret + state.rewards[:, agent]), None

        (state, ret), _ = jax.lax.scan(
            body, (state, jnp.zeros(num_games)), jax.random.split(key, max_steps)
        )
        return (ret > 0).mean()

    return evaluate


def build_network(cfg: Config, in_channels: int, key: jax.Array):
    """The network selected by ``cfg.network``, with that kind's size fields."""
    if cfg.network == "resnet":
        kwargs = {"channels": cfg.channels, "num_blocks": cfg.num_blocks}
    else:
        kwargs = {
            "d_model": cfg.d_model,
            "num_layers": cfg.num_layers,
            "num_heads": cfg.num_heads,
            "mlp_ratio": cfg.mlp_ratio,
        }
    return make_network(
        cfg.network, cfg.board_size, in_channels=in_channels, key=key, **kwargs
    )


def train(cfg: Config) -> Network:
    env = make_env(cfg.board_size)
    num_actions = env.num_actions
    obs_shape = env.observation_shape
    steps = cfg.selfplay_steps or 2 * (cfg.board_size**2 + 1)

    key = jax.random.PRNGKey(cfg.seed)
    key, init_key = jax.random.split(key)
    model = build_network(cfg, obs_shape[-1], init_key)
    assert model.num_actions == num_actions
    optimizer = optax.adamw(cfg.learning_rate, weight_decay=cfg.weight_decay)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    selfplay = make_selfplay(env, cfg.selfplay_batch, steps, cfg.num_simulations)
    train_step = make_train_step(optimizer, cfg.value_loss_weight)
    evaluate = make_eval_vs_random(env, cfg.eval_games, cfg.eval_simulations)
    buffer = ReplayBuffer(cfg.buffer_capacity, obs_shape, num_actions)
    np_rng = np.random.default_rng(cfg.seed)
    ckpt_dir = Path(cfg.checkpoint_dir)

    print(
        f"Hex {cfg.board_size}x{cfg.board_size}, {num_actions} actions, obs {obs_shape}, rollout {steps} moves"
    )
    for it in range(1, cfg.iterations + 1):
        t0 = time.time()
        key, sp_key = jax.random.split(key)
        traj, value_tgt, value_mask = selfplay(model, sp_key)
        samples = to_samples(traj, value_tgt, value_mask)
        buffer.add(samples)
        n_games = int(np.asarray(traj.terminated).sum())
        t_sp = time.time() - t0

        metrics = {}
        if len(buffer) >= cfg.min_buffer:
            for _ in range(cfg.train_steps_per_iter):
                batch = buffer.sample(np_rng, cfg.train_batch)
                model, opt_state, metrics = train_step(model, opt_state, batch)
        metrics = {k: float(v) for k, v in metrics.items()}
        msg = f"iter {it:4d} | games {n_games:4d} | buffer {len(buffer):6d} | selfplay {t_sp:5.1f}s"
        if metrics:
            msg += f" | loss {metrics['loss']:.3f} (pol {metrics['policy_loss']:.3f}, val {metrics['value_loss']:.3f})"
        print(msg, flush=True)

        if it % cfg.eval_every == 0 or it == cfg.iterations:
            key, ev_key = jax.random.split(key)
            win = float(evaluate(model, ev_key))
            print(f"           eval vs random: win rate {win:.3f}", flush=True)
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            eqx.tree_serialise_leaves(
                ckpt_dir / f"model_{cfg.board_size}x{cfg.board_size}_{it:05d}.eqx",
                model,
            )

    return model


def parse_args(argv=None) -> Config:
    parser = argparse.ArgumentParser(
        description="AlphaZero-style self-play training for Hex"
    )
    for f in dataclasses.fields(Config):
        parser.add_argument(
            f"--{f.name.replace('_', '-')}", type=type(f.default), default=f.default
        )
    return Config(**vars(parser.parse_args(argv)))


def main(argv=None) -> None:
    train(parse_args(argv))
