"""Small transformer policy/value network for pgx Hex, written in Equinox.

Drop-in alternative to :class:`hex_rl.network.Network` (the ResNet): same
constructor style, same attributes (``board_size``, ``num_actions``) and the same
call signature::

    logits, value = net(obs)   # obs: (n, n, c) pgx observation, unbatched

* Every cell is one token (``n * n`` tokens, 49 on 7x7). There is no CLS token.
* Pre-LayerNorm blocks: ``x + MHA(LN(x))`` then ``x + MLP(LN(x))``.
* Policy: one logit per cell token from a shared linear layer, plus a swap
  logit from the mean-pooled tokens, so ``n * n + 1`` logits in pgx action
  order. Logits are NOT masked; mctx masks them (swap is never legal here).
* Value: mean-pooled tokens -> LayerNorm -> MLP -> tanh, from the view of the
  player to move.

Hex-aware positions, two parts:

* a learned absolute embedding per cell (the model needs to know where the
  edges are, which matter in Hex);
* a learned relative attention bias per head, indexed by the offset
  ``(dx, dy)`` between two cells, so it is shared across the board. It is
  initialised ALiBi-style to ``-slope_h * hex_distance(dx, dy)``, with one
  slope per head and the last head at slope 0 (global attention). At
  initialisation the heads therefore look at hex neighbourhoods of different
  radii rather than at the square grid.

pgx's cell index is ``a = x * n + y`` (obs[x, y]); its six neighbours are
``(dx, dy) in {(0,-1), (1,-1), (-1,0), (1,0), (-1,1), (0,1)}``, which are the
axial hex coordinates where ``hex_distance = (|dx| + |dy| + |dx + dy|) / 2``.
"""

import functools
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, PRNGKeyArray, Shaped

from hex_rl.network import BOARD_SIZE, PGX_HEX_CHANNELS


def hex_distance(dx, dy):
    """Hex distance for pgx's axial offsets (works on ints and numpy arrays)."""
    return (abs(dx) + abs(dy) + abs(dx + dy)) // 2


@functools.cache
def relative_offset_index(board_size: int) -> np.ndarray:
    """``(n*n, n*n)`` int array: index of the offset ``(dx, dy)`` between token
    i and token j in a ``(2n-1) * (2n-1)`` table."""
    n = board_size
    x, y = np.divmod(np.arange(n * n), n)
    dx = x[None, :] - x[:, None] + (n - 1)
    dy = y[None, :] - y[:, None] + (n - 1)
    return (dx * (2 * n - 1) + dy).astype(np.int32)


def alibi_init(board_size: int, num_heads: int) -> np.ndarray:
    """``(num_heads, (2n-1)**2)`` initial bias: ``-slope_h * hex_distance``.

    Slopes are geometric (1, 1/2, 1/4, ...) with the last head at 0, so one
    head starts out attending to the whole board uniformly.
    """
    n = board_size
    d = np.arange(-(n - 1), n)
    dist = hex_distance(d[:, None], d[None, :]).reshape(-1).astype(np.float32)
    slopes = np.array([2.0**-h for h in range(num_heads)], dtype=np.float32)
    slopes[-1] = 0.0
    return -slopes[:, None] * dist[None, :]


class Attention(eqx.Module):
    """Multi-head self-attention with a learned relative (hex offset) bias."""

    num_heads: int = eqx.field(static=True)
    qkv: eqx.nn.Linear
    out: eqx.nn.Linear
    board_size: int = eqx.field(static=True)
    rel_bias: Float[Array, "h r"]

    def __init__(self, dim: int, num_heads: int, board_size: int, *, key: PRNGKeyArray):
        if dim % num_heads:
            raise ValueError(f"d_model={dim} is not divisible by num_heads={num_heads}")
        k1, k2 = jax.random.split(key)
        self.num_heads = num_heads
        self.qkv = eqx.nn.Linear(dim, 3 * dim, key=k1)
        self.out = eqx.nn.Linear(dim, dim, key=k2)
        self.board_size = board_size
        self.rel_bias = jnp.asarray(alibi_init(board_size, num_heads))

    def __call__(self, x: Float[Array, "t d"]) -> Float[Array, "t d"]:
        t, dim = x.shape
        h = self.num_heads
        qkv = jax.vmap(self.qkv)(x).reshape(t, 3, h, dim // h)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # (t, h, dh)
        scores = jnp.einsum("thd,shd->hts", q, k) / math.sqrt(dim // h)
        # The index is a trace-time numpy constant, so this is one gather.
        scores = scores + self.rel_bias[:, relative_offset_index(self.board_size)]
        attn = jax.nn.softmax(scores, axis=-1)
        y = jnp.einsum("hts,shd->thd", attn, v).reshape(t, dim)
        return jax.vmap(self.out)(y)


class TransformerBlock(eqx.Module):
    """Pre-LN block: x + attn(LN(x)); x + MLP(LN(x))."""

    norm1: eqx.nn.LayerNorm
    attn: Attention
    norm2: eqx.nn.LayerNorm
    fc1: eqx.nn.Linear
    fc2: eqx.nn.Linear

    def __init__(
        self,
        dim: int,
        num_heads: int,
        board_size: int,
        *,
        mlp_ratio: int = 2,
        key: PRNGKeyArray,
    ):
        k1, k2, k3 = jax.random.split(key, 3)
        self.norm1 = eqx.nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads, board_size, key=k1)
        self.norm2 = eqx.nn.LayerNorm(dim)
        self.fc1 = eqx.nn.Linear(dim, mlp_ratio * dim, key=k2)
        self.fc2 = eqx.nn.Linear(mlp_ratio * dim, dim, key=k3)

    def __call__(self, x: Float[Array, "t d"]) -> Float[Array, "t d"]:
        x = x + self.attn(jax.vmap(self.norm1)(x))
        y = jax.vmap(self.norm2)(x)
        y = jax.vmap(self.fc2)(jax.nn.gelu(jax.vmap(self.fc1)(y)))
        return x + y


class TransformerNetwork(eqx.Module):
    """Transformer policy/value network for pgx Hex (cells as tokens).

    Defaults are a GUESS at a CPU-cheap net for 7x7: d_model 64, 4 layers,
    4 heads, MLP ratio 2 (about 0.14M parameters). Tune via HPO.
    """

    board_size: int = eqx.field(static=True)
    embed: eqx.nn.Linear
    pos: Float[Array, "t d"]
    blocks: tuple[TransformerBlock, ...]
    norm: eqx.nn.LayerNorm
    policy: eqx.nn.Linear
    swap: eqx.nn.Linear
    value_hidden: eqx.nn.Linear
    value_out: eqx.nn.Linear

    def __init__(
        self,
        board_size: int = BOARD_SIZE,
        *,
        d_model: int = 64,
        num_layers: int = 4,
        num_heads: int = 4,
        mlp_ratio: int = 2,
        in_channels: int = PGX_HEX_CHANNELS,
        value_hidden_size: int = 64,
        key: PRNGKeyArray,
    ):
        keys = jax.random.split(key, 7)
        n2 = board_size * board_size
        self.board_size = board_size
        self.embed = eqx.nn.Linear(in_channels, d_model, key=keys[0])
        self.pos = 0.02 * jax.random.normal(keys[1], (n2, d_model))
        self.blocks = tuple(
            TransformerBlock(d_model, num_heads, board_size, mlp_ratio=mlp_ratio, key=k)
            for k in jax.random.split(keys[2], num_layers)
        )
        self.norm = eqx.nn.LayerNorm(d_model)
        self.policy = eqx.nn.Linear(d_model, "scalar", key=keys[3])
        self.swap = eqx.nn.Linear(d_model, "scalar", key=keys[4])
        self.value_hidden = eqx.nn.Linear(d_model, value_hidden_size, key=keys[5])
        self.value_out = eqx.nn.Linear(value_hidden_size, "scalar", key=keys[6])

    @property
    def num_actions(self) -> int:
        return self.board_size * self.board_size + 1

    def __call__(
        self, obs: Shaped[Array, "n n c"]
    ) -> tuple[Float[Array, " a"], Float[Array, ""]]:
        return self.heads(self.trunk(obs))

    def trunk(self, obs: Shaped[Array, "n n c"]) -> Float[Array, "t d"]:
        """Shared body: embedding + transformer blocks (for auxiliary heads)."""
        # obs[x, y] -> token x * n + y, matching pgx's action index.
        tokens = obs.astype(jnp.float32).reshape(-1, obs.shape[-1])
        x = jax.vmap(self.embed)(tokens) + self.pos
        for block in self.blocks:
            x = block(x)
        return jax.vmap(self.norm)(x)

    @staticmethod
    def cells(x: Float[Array, "t d"]) -> Float[Array, "t d"]:
        return x

    def heads(
        self, x: Float[Array, "t d"]
    ) -> tuple[Float[Array, " a"], Float[Array, ""]]:
        pooled = jnp.mean(x, axis=0)
        cell_logits = jax.vmap(self.policy)(x)
        logits = jnp.append(cell_logits, self.swap(pooled))
        value = jnp.tanh(self.value_out(jax.nn.relu(self.value_hidden(pooled))))
        return logits, value
