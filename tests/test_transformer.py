import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pgx
import pytest

from hex_rl.env import make_env
from hex_rl.network import Network, make_network
from hex_rl.selfplay import make_selfplay
from hex_rl.train import Config, build_network, load_checkpoint, train
from hex_rl.transformer import (
    TransformerNetwork,
    alibi_init,
    hex_distance,
    relative_offset_index,
)


@pytest.fixture(scope="module")
def key():
    return jax.random.PRNGKey(0)


def small(size=7, key=None, **kw):
    key = jax.random.PRNGKey(0) if key is None else key
    kw = {"d_model": 16, "num_layers": 2, "num_heads": 2} | kw
    return TransformerNetwork(size, key=key, **kw)


def test_hex_distance_matches_pgx_neighbours():
    # pgx's six neighbours of (x, y), from pgx._src.games.hex._neighbour.
    pgx_neighbours = {(0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1)}
    at_one = {
        (dx, dy)
        for dx in range(-2, 3)
        for dy in range(-2, 3)
        if hex_distance(dx, dy) == 1
    }
    assert at_one == pgx_neighbours
    assert hex_distance(0, 0) == 0
    assert hex_distance(1, 1) == 2  # not adjacent on the pgx board
    assert hex_distance(3, -3) == 3


def test_relative_index_is_offset_table():
    n = 5
    idx = relative_offset_index(n)
    assert idx.shape == (n * n, n * n)
    assert idx.min() >= 0 and idx.max() < (2 * n - 1) ** 2
    # same offset -> same entry, anywhere on the board
    a, b = 0 * n + 0, 1 * n + 2  # (0,0) -> (1,2)
    c, d = 2 * n + 1, 3 * n + 3  # (2,1) -> (3,3)
    assert idx[a, b] == idx[c, d]
    # the diagonal is the zero offset
    assert len(set(np.diag(idx).tolist())) == 1


def test_alibi_init_slopes():
    bias = alibi_init(7, 4)
    assert bias.shape == (4, 13 * 13)
    assert np.all(bias <= 0)
    assert np.all(bias[-1] == 0)  # last head is global
    assert bias[0].min() < bias[1].min()  # steeper head is more local


@pytest.mark.parametrize("size", [3, 5, 7, 9])
def test_shapes(key, size):
    net = small(size, key)
    logits, value = net(jnp.zeros((size, size, 4), dtype=bool))
    assert net.num_actions == size * size + 1
    assert logits.shape == (size * size + 1,)
    assert value.shape == ()


def test_matches_pgx_env(key):
    env = pgx.make("hex")
    net = small(11, key)
    assert net.num_actions == env.num_actions
    logits, value = net(env.init(key).observation)
    assert logits.shape == (env.num_actions,)
    assert -1.0 <= float(value) <= 1.0


def test_policy_logit_follows_the_cell(key):
    # With zero positional terms the model is permutation-equivariant, so a
    # stone at cell (x, y) must move logit x * n + y, i.e. pgx's action index.
    n = 5
    net = small(n, key)
    net = eqx.tree_at(lambda m: m.pos, net, jnp.zeros_like(net.pos))
    net = eqx.tree_at(
        lambda m: [b.attn.rel_bias for b in m.blocks],
        net,
        [jnp.zeros_like(b.attn.rel_bias) for b in net.blocks],
    )
    empty, _ = net(jnp.zeros((n, n, 4), dtype=bool))
    obs = jnp.zeros((n, n, 4), dtype=bool).at[1, 3, 0].set(True)
    logits, _ = net(obs)
    changed = np.flatnonzero(np.abs(np.asarray(logits - empty))[:-1] > 1e-5)
    assert 1 * n + 3 in changed
    # all other cells moved by the same amount (equivariance)
    others = np.delete(np.asarray(logits - empty)[:-1], 1 * n + 3)
    np.testing.assert_allclose(others, others[0], atol=1e-5)


def test_batched_jit_and_bounds(key):
    obs = jax.random.bernoulli(key, 0.3, (8, 7, 7, 4))
    logits, value = eqx.filter_jit(eqx.filter_vmap(small()))(obs)
    assert logits.shape == (8, 50)
    assert value.shape == (8,)
    assert jnp.all(jnp.isfinite(logits))
    assert jnp.all(jnp.abs(value) <= 1.0)


def test_gradients_reach_position_terms(key):
    net = small(5, key)
    obs = jax.random.bernoulli(key, 0.3, (5, 5, 4))

    @eqx.filter_grad
    def grad_fn(model):
        logits, value = model(obs)
        return jnp.sum(logits**2) + value

    grads = grad_fn(net)
    leaves = jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_array))
    assert leaves and all(jnp.all(jnp.isfinite(g)) for g in leaves)
    assert jnp.any(grads.pos != 0)
    assert jnp.any(grads.blocks[0].attn.rel_bias != 0)


def test_rejects_bad_head_count(key):
    with pytest.raises(ValueError):
        TransformerNetwork(d_model=30, num_heads=4, key=key)


def test_make_network(key):
    assert isinstance(
        make_network("resnet", 5, channels=8, num_blocks=1, key=key), Network
    )
    t = make_network("transformer", 5, d_model=16, num_layers=1, num_heads=2, key=key)
    assert isinstance(t, TransformerNetwork)
    with pytest.raises(ValueError):
        make_network("mlp", 5, key=key)


def test_config_selects_network(key):
    assert isinstance(build_network(Config(), 4, key), Network)
    net = build_network(Config(network="transformer", num_layers=3), 4, key)
    assert isinstance(net, TransformerNetwork) and len(net.blocks) == 3


def test_selfplay_with_transformer():
    env = make_env(3)
    selfplay = make_selfplay(env, batch_size=4, num_steps=12, num_simulations=4)
    traj, _, _ = selfplay(small(3), jax.random.PRNGKey(1))
    np.testing.assert_allclose(traj.policy_tgt.sum(-1), 1.0, atol=1e-5)


def test_train_smoke_transformer(tmp_path):
    cfg = Config(
        board_size=3,
        iterations=2,
        selfplay_batch=8,
        num_simulations=4,
        min_buffer=1,
        train_batch=16,
        train_steps_per_iter=2,
        network="transformer",
        d_model=16,
        num_layers=1,
        num_heads=2,
        eval_every=2,
        eval_games=8,
        eval_simulations=4,
        checkpoint_dir=str(tmp_path),
    )
    result = train(cfg, verbose=False)
    (ckpt,) = tmp_path.glob("*.eqx")
    loaded = load_checkpoint(ckpt)  # architecture from config.json
    assert isinstance(loaded, TransformerNetwork)
    obs = jnp.zeros((3, 3, 4), dtype=bool)
    np.testing.assert_allclose(loaded(obs)[0], result.model(obs)[0], atol=1e-6)
