"""AlphaZero-style training loop for Hex: self-play -> replay buffer -> SGD.

From the shell: ``uv run hex-rl --help``. From Python (notebooks, HPO)::

    from hex_rl import Config, train

    result = train(Config(iterations=20), checkpoint_dir="")
    result.model           # trained Network
    result.history         # one metrics dict per iteration
    result.final_win_rate  # last eval vs. random
"""

import argparse
import dataclasses
import json
import time
from collections.abc import Callable
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from hex_rl import knowledge
from hex_rl.env import make_env
from hex_rl.knowledge_net import FEATURED_CHANNELS, KnowledgeNet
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
    # Hex knowledge (hex_rl.knowledge); all OFF by default = the plain baseline
    use_features: bool = False  # extra input planes: distances, bridges, dead cells
    prune_dead_cells: bool = False  # drop provably dead cells from the search
    aux_distance_weight: float = 0.0  # aux head: stones each player still needs
    aux_chain_weight: float = 0.0  # aux head: final winning chain per cell
    # evaluation / checkpoints
    eval_every: int = 10
    eval_games: int = 128
    eval_simulations: int = 16
    checkpoint_dir: str = "checkpoints"  # "" = no checkpoints
    # stop after this many seconds of wall time (0 = no limit); the run always
    # finishes its current iteration and evaluates before stopping
    time_budget_s: float = 0.0

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Config:
        """Build a Config, rejecting unknown keys (catches typos in HPO spaces)."""
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown Config fields: {sorted(unknown)}")
        return cls(**d)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> Config:
        return cls.from_dict(json.loads(Path(path).read_text()))


def loss_fn(
    model: Network,
    batch: Sample,
    value_weight: float,
    dist_weight: float = 0.0,
    chain_weight: float = 0.0,
):
    """Policy + value loss, plus the auxiliary losses when their weight is > 0.

    Returns ``(total, parts)`` with ``parts`` a dict of the individual losses.
    """
    use_aux = dist_weight > 0 or chain_weight > 0  # static Python floats
    if use_aux:
        logits, value, dist, chain = jax.vmap(model.aux)(batch.obs)
    else:
        logits, value = batched_forward(model, batch.obs)
    policy_loss = optax.softmax_cross_entropy(logits, batch.policy_tgt).mean()
    value_loss = optax.l2_loss(value, batch.value_tgt).mean()
    total = policy_loss + value_weight * value_loss
    parts = {"policy_loss": policy_loss, "value_loss": value_loss}
    if dist_weight > 0:
        # Computed from the stored observation, so nothing extra is stored.
        dist_tgt = jax.vmap(knowledge.distance_targets)(batch.obs)
        parts["aux_distance_loss"] = optax.l2_loss(dist, dist_tgt).mean()
        total = total + dist_weight * parts["aux_distance_loss"]
    if chain_weight > 0:
        # +1 on the mover's winning chain, -1 on the opponent's, 0 elsewhere.
        sign = jnp.sign(batch.value_tgt)[:, None, None]
        chain_tgt = batch.chain_tgt.astype(jnp.float32) * sign
        parts["aux_chain_loss"] = optax.l2_loss(chain, chain_tgt).mean()
        total = total + chain_weight * parts["aux_chain_loss"]
    return total, parts


def make_train_step(
    optimizer: optax.GradientTransformation,
    value_weight: float,
    dist_weight: float = 0.0,
    chain_weight: float = 0.0,
):
    @eqx.filter_jit
    def train_step(model, opt_state, batch: Sample):
        (loss, parts), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(
            model, batch, value_weight, dist_weight, chain_weight
        )
        updates, opt_state = optimizer.update(
            grads, opt_state, eqx.filter(model, eqx.is_array)
        )
        model = eqx.apply_updates(model, updates)
        return model, opt_state, {"loss": loss, **parts}

    return train_step


def make_eval_vs_random(env, num_games: int, num_simulations: int, prune: bool = False):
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
            out = run_search(
                model, env, state, k1, num_simulations, gumbel_scale=0.0, prune=prune
            )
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


@dataclasses.dataclass
class TrainResult:
    """What :func:`train` returns.

    ``history`` has one dict per iteration with keys ``iteration``, ``games``,
    ``buffer``, ``train_steps`` (cumulative SGD steps), ``selfplay_s``,
    ``train_s``, ``elapsed_s`` and, once training has started, ``loss``,
    ``policy_loss``, ``value_loss``. Iterations that ran an evaluation also carry
    ``win_rate`` (vs. uniform random).
    """

    model: Network
    config: Config
    history: list[dict] = dataclasses.field(default_factory=list)
    checkpoints: list[Path] = dataclasses.field(default_factory=list)
    stopped_early: bool = False

    @property
    def evals(self) -> list[dict]:
        """The iterations that ran an evaluation."""
        return [h for h in self.history if "win_rate" in h]

    @property
    def final_win_rate(self) -> float | None:
        evals = self.evals
        return evals[-1]["win_rate"] if evals else None


# Called after every iteration as ``callback(iteration, model, metrics)``.
# Return True to stop training (e.g. an HPO pruner); anything else continues.
Callback = Callable[[int, Network, dict], bool | None]


def init_model(cfg: Config, key: jax.Array) -> Network:
    """The untrained network that ``cfg`` describes.

    With Hex knowledge switched on (``use_features`` or an aux weight > 0) it
    is the base network wrapped in a :class:`hex_rl.knowledge_net.KnowledgeNet`;
    otherwise the plain base network, as before.
    """
    env = make_env(cfg.board_size)
    aux = cfg.aux_distance_weight > 0 or cfg.aux_chain_weight > 0
    if not (cfg.use_features or aux):
        return build_network(cfg, env.observation_shape[-1], key)
    k_base, k_aux = jax.random.split(key)
    in_ch = FEATURED_CHANNELS if cfg.use_features else env.observation_shape[-1]
    base = build_network(cfg, in_ch, k_base)
    return KnowledgeNet(base, use_features=cfg.use_features, aux_heads=aux, key=k_aux)


def save_checkpoint(path: str | Path, model: Network) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    eqx.tree_serialise_leaves(path, model)
    return path


def load_checkpoint(path: str | Path, cfg: Config | None = None) -> Network:
    """Load a ``.eqx`` checkpoint written by :func:`train`.

    The architecture comes from ``cfg``; without one, from the ``config.json``
    that :func:`train` writes next to its checkpoints.
    """
    path = Path(path)
    if cfg is None:
        cfg = Config.load(path.parent / "config.json")
    skeleton = init_model(cfg, jax.random.PRNGKey(0))
    return eqx.tree_deserialise_leaves(path, skeleton)


def train(
    cfg: Config | dict | None = None,
    /,
    *,
    callback: Callback | None = None,
    verbose: bool = True,
    model: Network | None = None,
    **overrides,
) -> TrainResult:
    """Run AlphaZero-style training and return the trained net plus its metrics.

    ``train(Config(iterations=20))``, ``train(iterations=20)`` and
    ``train(cfg, iterations=20)`` all work: keyword overrides are applied on top
    of ``cfg`` (default ``Config()``); ``cfg`` may also be a plain dict of field
    values, e.g. hyperparameters sampled by an HPO library. Pass ``model`` to continue from an existing
    network (it must match ``cfg``'s architecture). ``verbose=False`` silences the
    per-iteration log. Checkpoints are written only if ``cfg.checkpoint_dir`` is
    non-empty; training stops early once ``cfg.time_budget_s`` (if > 0) is spent
    or ``callback`` returns True.
    """
    if isinstance(cfg, dict):
        cfg = Config.from_dict(cfg)
    cfg = dataclasses.replace(cfg or Config(), **overrides)
    log = print if verbose else (lambda *a, **k: None)
    env = make_env(cfg.board_size)
    num_actions = env.num_actions
    obs_shape = env.observation_shape
    steps = cfg.selfplay_steps or 2 * (cfg.board_size**2 + 1)

    key = jax.random.PRNGKey(cfg.seed)
    key, init_key = jax.random.split(key)
    if model is None:
        model = init_model(cfg, init_key)
    assert model.num_actions == num_actions
    optimizer = optax.adamw(cfg.learning_rate, weight_decay=cfg.weight_decay)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    selfplay = make_selfplay(
        env,
        cfg.selfplay_batch,
        steps,
        cfg.num_simulations,
        prune=cfg.prune_dead_cells,
        chain_targets=cfg.aux_chain_weight > 0,
    )
    train_step = make_train_step(
        optimizer, cfg.value_loss_weight, cfg.aux_distance_weight, cfg.aux_chain_weight
    )
    evaluate = make_eval_vs_random(
        env, cfg.eval_games, cfg.eval_simulations, prune=cfg.prune_dead_cells
    )
    buffer = ReplayBuffer(cfg.buffer_capacity, obs_shape, num_actions)
    np_rng = np.random.default_rng(cfg.seed)
    ckpt_dir = Path(cfg.checkpoint_dir) if cfg.checkpoint_dir else None
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        cfg.save(ckpt_dir / "config.json")

    result = TrainResult(model=model, config=cfg)
    log(
        f"Hex {cfg.board_size}x{cfg.board_size}, {num_actions} actions, obs {obs_shape}, rollout {steps} moves"
    )
    start = time.time()
    total_train_steps = 0
    for it in range(1, cfg.iterations + 1):
        t0 = time.time()
        key, sp_key = jax.random.split(key)
        traj, value_tgt, value_mask = selfplay(model, sp_key)
        samples = to_samples(traj, value_tgt, value_mask)
        buffer.add(samples)
        n_games = int(np.asarray(traj.terminated).sum())
        t_sp = time.time() - t0

        t1 = time.time()
        losses = {}
        if len(buffer) >= cfg.min_buffer:
            total_train_steps += cfg.train_steps_per_iter
            for _ in range(cfg.train_steps_per_iter):
                batch = buffer.sample(np_rng, cfg.train_batch)
                model, opt_state, losses = train_step(model, opt_state, batch)
        losses = {k: float(v) for k, v in losses.items()}
        t_train = time.time() - t1

        metrics = {
            "iteration": it,
            "games": n_games,
            "buffer": len(buffer),
            "train_steps": total_train_steps,
            "selfplay_s": t_sp,
            "train_s": t_train,
            **losses,
        }
        msg = f"iter {it:4d} | games {n_games:4d} | buffer {len(buffer):6d} | selfplay {t_sp:5.1f}s"
        if losses:
            msg += f" | loss {losses['loss']:.3f} (pol {losses['policy_loss']:.3f}, val {losses['value_loss']:.3f})"
        log(msg, flush=True)

        out_of_time = cfg.time_budget_s > 0 and time.time() - start >= cfg.time_budget_s
        last = it == cfg.iterations or out_of_time
        if it % cfg.eval_every == 0 or last:
            key, ev_key = jax.random.split(key)
            metrics["win_rate"] = float(evaluate(model, ev_key))
            log(
                f"           eval vs random: win rate {metrics['win_rate']:.3f}",
                flush=True,
            )
            if ckpt_dir is not None:
                name = f"model_{cfg.board_size}x{cfg.board_size}_{it:05d}.eqx"
                result.checkpoints.append(save_checkpoint(ckpt_dir / name, model))

        metrics["elapsed_s"] = time.time() - start
        result.history.append(metrics)
        result.model = model
        if out_of_time:
            log(
                f"time budget of {cfg.time_budget_s:.0f}s used up after {it} iterations"
            )
            result.stopped_early = it < cfg.iterations
            break
        if callback is not None and callback(it, model, metrics):
            log(f"stopped by callback after {it} iterations")
            result.stopped_early = it < cfg.iterations
            break

    return result


def parse_args(argv=None) -> Config:
    parser = argparse.ArgumentParser(
        description="AlphaZero-style self-play training for Hex"
    )
    for f in dataclasses.fields(Config):
        kind = type(f.default)
        if kind is bool:  # argparse's type=bool treats "False" as True
            kind = lambda v: v.lower() in ("1", "true", "yes", "on")
        parser.add_argument(
            f"--{f.name.replace('_', '-')}", type=kind, default=f.default
        )
    return Config(**vars(parser.parse_args(argv)))


def main(argv=None) -> None:
    train(parse_args(argv))  # the CLI is just argparse around train()
