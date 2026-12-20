import jax
import numpy as np

from hex_rl.env import make_env
from hex_rl.network import Network
from hex_rl.replay import ReplayBuffer, Sample
from hex_rl.selfplay import make_selfplay, to_samples
from hex_rl.train import Config, train


def test_sized_env_plays_to_the_end():
    env = make_env(3)
    state = env.init(jax.random.PRNGKey(0))
    assert state.observation.shape == (3, 3, 4)
    assert env.num_actions == 10
    for a in [
        0,
        1,
        3,
        2,
        6,
    ]:  # first player fills the left column (one of the two goals)
        state = env.step(state, a)
    assert bool(state.terminated)
    assert sorted(np.asarray(state.rewards).tolist()) == [-1.0, 1.0]


def test_swap_rule_is_off():
    env = make_env(3)
    state = env.step(env.init(jax.random.PRNGKey(0)), 4)
    assert not bool(state.legal_action_mask[-1])
    assert not bool(state.observation[..., 3].any())


def test_selfplay_value_targets_are_game_outcomes():
    env = make_env(3)
    model = Network(3, channels=8, num_blocks=1, key=jax.random.PRNGKey(0))
    selfplay = make_selfplay(env, batch_size=4, num_steps=24, num_simulations=4)
    traj, value_tgt, value_mask = selfplay(model, jax.random.PRNGKey(1))
    assert traj.obs.shape == (24, 4, 3, 3, 4)
    assert traj.policy_tgt.shape == (24, 4, 10)
    np.testing.assert_allclose(traj.policy_tgt.sum(-1), 1.0, atol=1e-5)
    # Hex has no draws: every finished position's target is +-1.
    v = np.asarray(value_tgt)[np.asarray(value_mask)]
    assert v.size > 0 and np.all(np.abs(v) == 1.0)
    # The move that ends a game is always a win for the mover.
    term = np.asarray(traj.terminated)
    assert np.all(np.asarray(value_tgt)[term] == 1.0)
    samples = to_samples(traj, value_tgt, value_mask)
    assert len(samples.value_tgt) == int(np.asarray(value_mask).sum())


def test_replay_buffer_wraps():
    buf = ReplayBuffer(5, (2, 2, 4), 5)
    for i in range(3):
        n = 3
        buf.add(
            Sample(
                np.zeros((n, 2, 2, 4), bool),
                np.full((n, 5), 0.2, np.float32),
                np.full(n, i, np.float32),
            )
        )
    assert len(buf) == 5
    assert sorted(buf.value_tgt.tolist()) == [1, 1, 2, 2, 2]
    batch = buf.sample(np.random.default_rng(0), 7)
    assert batch.obs.shape == (7, 2, 2, 4)


def test_train_smoke(tmp_path):
    cfg = Config(
        board_size=3,
        iterations=2,
        selfplay_batch=8,
        num_simulations=4,
        min_buffer=1,
        train_batch=16,
        train_steps_per_iter=2,
        channels=8,
        num_blocks=1,
        eval_every=2,
        eval_games=8,
        eval_simulations=4,
        checkpoint_dir=str(tmp_path),
    )
    train(cfg)
    assert len(list(tmp_path.glob("*.eqx"))) == 1


def _tiny(**kw):
    base = {
        "board_size": 3,
        "iterations": 3,
        "selfplay_batch": 8,
        "num_simulations": 4,
        "min_buffer": 1,
        "train_batch": 16,
        "train_steps_per_iter": 2,
        "channels": 8,
        "num_blocks": 1,
        "eval_every": 2,
        "eval_games": 8,
        "eval_simulations": 4,
    }
    base.update(kw)
    return Config(**base)


def test_train_returns_result_and_reloads(tmp_path):
    import equinox as eqx

    import hex_rl

    result = hex_rl.train(_tiny(), checkpoint_dir=str(tmp_path), verbose=False)
    assert isinstance(result, hex_rl.TrainResult)
    assert [h["iteration"] for h in result.history] == [1, 2, 3]
    assert [h["iteration"] for h in result.evals] == [2, 3]
    assert 0.0 <= result.final_win_rate <= 1.0
    assert "loss" in result.history[-1]
    assert len(result.checkpoints) == 2 and all(p.exists() for p in result.checkpoints)
    assert hex_rl.Config.load(tmp_path / "config.json") == result.config
    loaded = hex_rl.load_checkpoint(result.checkpoints[-1])
    assert eqx.tree_equal(
        eqx.filter(loaded, eqx.is_array), eqx.filter(result.model, eqx.is_array)
    )


def test_train_callback_stops_and_no_checkpoints(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen = []

    def cb(it, model, metrics):
        seen.append(metrics["iteration"])
        return it == 1

    result = train(_tiny().to_dict(), checkpoint_dir="", callback=cb, verbose=False)
    assert seen == [1] and result.stopped_early and len(result.history) == 1
    assert result.history[0]["train_steps"] == 2
    assert result.checkpoints == [] and not any(tmp_path.iterdir())


def test_time_budget_stops_and_evaluates():
    result = train(
        _tiny(iterations=50, time_budget_s=1e-9), checkpoint_dir="", verbose=False
    )
    assert len(result.history) == 1 and result.stopped_early
    assert "win_rate" in result.history[0]


def test_config_from_dict_rejects_typos():
    import pytest

    with pytest.raises(ValueError, match="num_simulation"):
        Config.from_dict({"num_simulation": 8})


def test_cli_parses_into_config():
    from hex_rl.train import parse_args

    cfg = parse_args(
        ["--iterations", "3", "--checkpoint-dir", "", "--time-budget-s", "60"]
    )
    assert cfg == Config(iterations=3, checkpoint_dir="", time_budget_s=60.0)
