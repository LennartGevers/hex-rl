import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hex_rl import knowledge
from hex_rl.env import make_env
from hex_rl.knowledge_net import KnowledgeNet
from hex_rl.network import Network
from hex_rl.selfplay import make_selfplay, to_samples
from hex_rl.train import Config, init_model, parse_args, train

TINY = {
    "board_size": 5,
    "iterations": 2,
    "selfplay_batch": 8,
    "num_simulations": 2,
    "min_buffer": 16,
    "train_batch": 16,
    "train_steps_per_iter": 2,
    "channels": 8,
    "num_blocks": 1,
    "d_model": 16,
    "num_layers": 1,
    "num_heads": 2,
    "eval_every": 2,
    "eval_games": 4,
    "eval_simulations": 2,
    "checkpoint_dir": "",
}
ALL_ON = {
    "use_features": True,
    "prune_dead_cells": True,
    "aux_distance_weight": 1.0,
    "aux_chain_weight": 1.0,
}


def test_defaults_are_the_plain_baseline():
    cfg = Config()
    assert not cfg.use_features and not cfg.prune_dead_cells
    assert cfg.aux_distance_weight == 0 and cfg.aux_chain_weight == 0
    assert isinstance(init_model(cfg, jax.random.PRNGKey(0)), Network)


@pytest.mark.parametrize("network", ["resnet", "transformer"])
def test_train_with_all_knowledge_on(network):
    result = train(Config(**TINY, **ALL_ON, network=network), verbose=False)
    assert isinstance(result.model, KnowledgeNet)
    last = result.history[-1]
    for k in ("loss", "aux_distance_loss", "aux_chain_loss"):
        assert np.isfinite(last[k])
    assert "win_rate" in last


@pytest.mark.parametrize("switch", list(ALL_ON))
def test_each_switch_alone(switch):
    result = train(Config(**TINY, **{switch: ALL_ON[switch]}), verbose=False)
    assert np.isfinite(result.history[-1]["loss"])


def test_chain_targets_and_pruned_policy():
    env = make_env(5)
    model = Network(5, channels=8, num_blocks=1, key=jax.random.PRNGKey(0))
    selfplay = make_selfplay(env, 8, 40, 4, prune=True, chain_targets=True)
    traj, value_tgt, value_mask = selfplay(model, jax.random.PRNGKey(1))
    s = to_samples(traj, value_tgt, value_mask)
    assert len(s.value_tgt) > 0
    # Every finished game has a chain of at least n stones.
    assert (s.chain_tgt.reshape(len(s.chain_tgt), -1).sum(1) >= 5).all()
    # The search never puts weight on a dead cell (unless all moves are dead).
    dead = np.asarray(jax.vmap(knowledge.dead_cells)(jnp.asarray(s.obs))).reshape(
        len(s.obs), -1
    )
    legal = ~(s.obs[..., 0] | s.obs[..., 1]).reshape(len(s.obs), -1)
    some_alive = (legal & ~dead).any(1)
    assert dead.any()
    assert np.all(s.policy_tgt[:, :25][some_alive] * dead[some_alive] == 0)


def test_cli_bool_flags():
    cfg = parse_args(["--use-features", "true", "--prune-dead-cells", "False"])
    assert cfg.use_features is True and cfg.prune_dead_cells is False
