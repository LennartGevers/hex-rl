import equinox as eqx
import jax
import jax.numpy as jnp
import pgx
import pytest

from hex_rl.network import BOARD_SIZE, ActorHead, CriticHead, Network, ResNetBlock


@pytest.fixture(scope="module")
def key():
    return jax.random.PRNGKey(0)


def test_resnet_block_preserves_shape(key):
    block = ResNetBlock(16, key=key)
    x = jnp.ones((16, 7, 7))
    assert block(x).shape == (16, 7, 7)


def test_heads_shapes(key):
    x = jnp.ones((16, 5, 5))
    assert ActorHead(16, 5, key=key)(x).shape == (26,)
    v = CriticHead(16, 5, key=key)(x)
    assert v.shape == ()


def test_network_matches_pgx_env(key):
    # pgx Hex only works at 11x11 (its State is hard-coded to 121 cells), so the
    # real-env check runs at 11; other sizes are checked on synthetic input below.
    env = pgx.make("hex")
    state = env.init(key)
    net = Network(11, channels=16, num_blocks=2, key=key)
    assert net.num_actions == env.num_actions
    logits, value = net(state.observation)
    assert logits.shape == (env.num_actions,)
    assert value.shape == ()
    assert -1.0 <= float(value) <= 1.0


@pytest.mark.parametrize("size", [5, 7, 9])
def test_network_other_board_sizes(key, size):
    net = Network(size, channels=16, num_blocks=2, key=key)
    logits, value = net(jnp.zeros((size, size, 4), dtype=bool))
    assert logits.shape == (size * size + 1,)
    assert value.shape == ()


def test_default_board_size_is_7(key):
    net = Network(key=key)
    assert BOARD_SIZE == 7
    assert net.board_size == 7
    assert net.num_actions == 7 * 7 + 1


def test_network_batched_jit(key):
    obs = jax.random.bernoulli(key, 0.3, (8, 7, 7, 4))
    net = Network(channels=16, num_blocks=2, key=key)
    logits, value = eqx.filter_jit(eqx.filter_vmap(net))(obs)
    assert logits.shape == (8, 50)
    assert value.shape == (8,)
    assert jnp.all(jnp.isfinite(logits))
    assert jnp.all(jnp.abs(value) <= 1.0)


@pytest.mark.parametrize("channels,num_blocks", [(8, 0), (32, 1), (64, 4)])
def test_network_is_configurable(key, channels, num_blocks):
    net = Network(channels=channels, num_blocks=num_blocks, key=key)
    assert len(net.blocks) == num_blocks
    logits, value = net(jnp.zeros((7, 7, 4), dtype=bool))
    assert logits.shape == (50,)
    assert value.shape == ()


def test_network_is_differentiable(key):
    net = Network(5, channels=8, num_blocks=1, key=key)
    obs = jnp.zeros((5, 5, 4), dtype=bool)

    @eqx.filter_grad
    def grad_fn(model):
        logits, value = model(obs)
        return jnp.sum(logits) + value

    grads = grad_fn(net)
    leaves = jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_array))
    assert leaves and all(jnp.all(jnp.isfinite(g)) for g in leaves)


@pytest.mark.parametrize("kernel,padding", [(3, 1), (1, 0)])
def test_nhwc_conv_matches_equinox(key, kernel, padding):
    from hex_rl.network import _conv

    conv = eqx.nn.Conv2d(4, 8, kernel, padding=padding, key=key)
    x = jax.random.normal(key, (4, 7, 7))
    assert jnp.allclose(_conv(conv, x), conv(x), atol=1e-5)
