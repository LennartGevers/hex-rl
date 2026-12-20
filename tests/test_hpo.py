import dataclasses

import jax
import optuna
import pytest

from hex_rl.env import make_env
from hex_rl.hpo import space
from hex_rl.hpo.cost import CostModel, SimClock, forward_flops
from hex_rl.hpo.evaluate import make_search_act, opponent, play_match
from hex_rl.hpo.run import make_objective
from hex_rl.network import Network


def test_flops_grow_with_width():
    env = make_env(7)
    small = Network(7, channels=16, num_blocks=2, key=jax.random.PRNGKey(0))
    big = Network(7, channels=64, num_blocks=2, key=jax.random.PRNGKey(0))
    fs, fb = (
        forward_flops(small, env.observation_shape),
        forward_flops(big, env.observation_shape),
    )
    assert 0 < fs < fb


def test_sim_clock():
    cm = CostModel(a_move=0.01, b_move=1e-9, a_train=0.02, b_train=1e-9)
    clock = SimClock(cm, flops=1e6, budget_s=10.0)
    clock.add_selfplay(moves=10, batch=10, sims=9)  # 10 * (0.01 + 0.1) = 1.1
    clock.add_train(steps=10, batch=100)  # 10 * (0.02 + 0.1) = 1.2
    assert clock.seconds == pytest.approx(2.3)
    assert not clock.done


def test_space_only_returns_known_fields():
    fields = {"num_simulations", "channels", "num_blocks", "learning_rate"}
    trial = optuna.trial.FixedTrial(
        {
            "num_simulations": 8,
            "selfplay_batch": 32,
            "buffer_capacity": 10_000,
            "min_buffer": 500,
            "train_batch": 64,
            "train_steps_per_iter": 10,
            "learning_rate": 1e-3,
            "weight_decay": 1e-4,
            "value_loss_weight": 1.0,
            "channels": 32,
            "num_blocks": 3,
        }
    )
    out = space.suggest(trial, fields)
    assert set(out) == fields


def test_play_match_one_ply_beats_random():
    env = make_env(5)
    key = jax.random.PRNGKey(0)
    s = play_match(env, opponent("one_ply", 5), opponent("random", 5), 64, key)
    assert s > 0.6
    s = play_match(env, opponent("random", 5), opponent("random", 5), 128, key)
    assert 0.3 < s < 0.7


def test_search_act_runs():
    env = make_env(5)
    net = Network(5, channels=8, num_blocks=1, key=jax.random.PRNGKey(0))
    s = play_match(
        env,
        make_search_act(net, env, 4),
        opponent("random", 5),
        8,
        jax.random.PRNGKey(1),
    )
    assert 0.0 <= s <= 1.0


@dataclasses.dataclass
class FakeConfig:
    board_size: int = 5
    seed: int = 0
    iterations: int = 1
    selfplay_batch: int = 16
    selfplay_steps: int = 0
    num_simulations: int = 4
    train_batch: int = 64
    train_steps_per_iter: int = 10
    learning_rate: float = 1e-3
    channels: int = 8
    num_blocks: int = 1
    eval_every: int = 1
    checkpoint_dir: str = "x"

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


def fake_api():
    def train(cfg, callback, verbose):
        model = Network(
            cfg.board_size,
            channels=cfg.channels,
            num_blocks=cfg.num_blocks,
            key=jax.random.PRNGKey(0),
        )
        for it in range(1, 10_000):
            if callback(
                it, model, {"train_steps": it * cfg.train_steps_per_iter, "games": it}
            ):
                return
        raise AssertionError("clock never ran out")

    return FakeConfig, train


def test_objective_runs_to_budget_and_reports_rungs():
    cm = CostModel(
        a_move=0.0, b_move=0.0, a_train=1.0, b_train=0.0
    )  # 1 s per train step
    # Score rises with the learning rate so TPE has something to see.
    scorer = lambda model, env, opps, games, sims, seed, **kw: {"mean": 0.5}
    obj = make_objective(cm, budget_s=160.0, train_api=fake_api, scorer=scorer)
    study = optuna.create_study(direction="maximize")
    study.optimize(obj, n_trials=2)
    t = study.trials[0]
    assert t.state == optuna.trial.TrialState.COMPLETE
    assert t.value == 0.5
    assert sorted(t.intermediate_values) == [5, 20, 80, 160]


class FakeWandb:
    def __init__(self):
        self.started, self.logged, self.finished = [], [], []

    def start(self, name, config, out_dir):
        self.started.append(name)
        return f"run-{len(self.started)}"

    def log(self, metrics, step=None):
        self.logged.append((step, metrics))

    def summary(self, **kv):
        pass

    def finish(self, state):
        self.finished.append(state)


def test_objective_writes_run_folder(tmp_path):
    import json

    from hex_rl.hpo.storage import make_storage

    cm = CostModel(a_move=0.0, b_move=0.0, a_train=1.0, b_train=0.0)
    scores = iter([0.2, 0.9, 0.3, 0.5] * 2)
    scorer = lambda *a, **k: {"mean": next(scores)}
    wb = FakeWandb()
    obj = make_objective(
        cm,
        budget_s=160.0,
        train_api=fake_api,
        scorer=scorer,
        run_dir=tmp_path,
        keep_checkpoints=2,
        wandb=wb,
    )
    storage = make_storage(str(tmp_path / "optuna.journal"))
    study = optuna.create_study(direction="maximize", storage=storage)
    study.optimize(obj, n_trials=1)

    d = tmp_path / "trial_0000"
    assert json.loads((d / "config.json").read_text())["board_size"] == 5
    info = json.loads((d / "trial.json").read_text())
    assert info["state"] == "COMPLETE" and info["wandb_run_id"] == "run-1"
    # Rung scores 0.2, 0.9, 0.3, 0.5: only the best two are kept.
    assert sorted(p.name for p in d.glob("*.eqx")) == [
        "model_rung2_00020s.eqx",
        "model_rung4_00160s.eqx",
    ]
    lines = (d / "metrics.jsonl").read_text().splitlines()
    assert len(lines) == len(wb.logged) and "sim_cpu_s" in json.loads(lines[0])
    assert wb.finished == ["COMPLETE"]
    # The journal file holds the study; a second process could load it.
    again = optuna.load_study(study_name=study.study_name, storage=storage)
    assert again.trials[0].value == 0.5


def test_knowledge_factors_scale_the_clock():
    cm = CostModel(
        a_move=1.0,
        b_move=0.0,
        a_train=1.0,
        b_train=0.0,
        feature_factor=1.5,
        prune_factor=1.1,
        knowledge_train_factor=2.0,
    )
    clock = SimClock(
        cm, flops=1.0, budget_s=100.0, features=True, prune=True, aux=False
    )
    clock.add_selfplay(moves=1, batch=1, sims=1)
    clock.add_train(steps=1, batch=1)
    assert clock.seconds == pytest.approx(1.5 * 1.1 + 2.0)


def test_final_opponents_only_at_last_rung():
    cm = CostModel(a_move=0.0, b_move=0.0, a_train=1.0, b_train=0.0)
    seen = []

    def scorer(model, env, opps, games, sims, seed, **kw):
        seen.append(opps)
        return {"mean": 0.5}

    obj = make_objective(
        cm,
        budget_s=160.0,
        train_api=fake_api,
        scorer=scorer,
        final_opponents=("bridge",),
    )
    optuna.create_study(direction="maximize").optimize(obj, n_trials=1)
    assert seen == [("one_ply",)] * 3 + [("one_ply", "bridge")]


def test_hexlib_anchors():
    pytest.importorskip("torch")
    from hex_rl.hpo.evaluate import hexlib_match, score

    rand = opponent("random", 7)
    # Orientation sanity: a random mover must lose badly to the bridge bot.
    assert hexlib_match(rand, 7, "bridge", 32, seed=0) < 0.2
    assert hexlib_match(opponent("one_ply", 7), 7, "path", 32, seed=0) >= 0.0
    net = Network(7, channels=8, num_blocks=1, key=jax.random.PRNGKey(0))
    s = score(net, make_env(7), ("one_ply", "strong7"), num_games=8, num_simulations=2)
    assert 0.0 <= s["strong7"] <= 1.0 and set(s) == {"one_ply", "strong7", "mean"}
    with pytest.raises(ValueError):
        hexlib_match(rand, 7, "strong5", 4)


def test_eval_functions_are_compiled_once():
    from hex_rl.hpo.evaluate import _search_fn

    env = make_env(5)
    a = Network(5, channels=8, num_blocks=1, key=jax.random.PRNGKey(0))
    b = Network(5, channels=8, num_blocks=1, key=jax.random.PRNGKey(1))
    play_match(
        env, make_search_act(a, env, 2), opponent("random", 5), 4, jax.random.PRNGKey(0)
    )
    n = (
        _search_fn(5, 2, False)._cached_size()
        if hasattr(_search_fn(5, 2, False), "_cached_size")
        else None
    )
    play_match(
        env, make_search_act(b, env, 2), opponent("random", 5), 4, jax.random.PRNGKey(0)
    )
    assert _search_fn(5, 2, False) is _search_fn(5, 2, False)
    assert opponent("random", 5) is opponent("random", 5)
    if n is not None:
        assert _search_fn(5, 2, False)._cached_size() == n


def test_path_bridge_is_a_graded_anchor():
    env = make_env(7)
    key = jax.random.PRNGKey(0)
    pb = opponent("path_bridge", 7)
    assert play_match(env, pb, opponent("random", 7), 32, key) > 0.9
    assert play_match(env, pb, opponent("one_ply", 7), 64, key) > 0.6
