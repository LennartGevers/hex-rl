"""Policy/value network for pgx Hex, written in Equinox.

The network is an AlphaZero-style ResNet:

    observation -> stem conv -> N residual blocks -> policy head / value head

Input is a single, unbatched pgx-style Hex observation of shape ``(n, n, 4)``,
with ``n = BOARD_SIZE = 7`` by default
(channels last, as pgx returns it). Use ``jax.vmap`` for batches.

Outputs:
    * policy logits of shape ``(n * n + 1,)``: one per cell plus the swap move,
      in pgx action order (pgx ``hex`` has ``num_actions == n * n + 1``).
      Logits are NOT masked; pass ``state.legal_action_mask`` to mctx, which
      masks invalid actions itself.
    * a scalar value in ``[-1, 1]`` from the point of view of the player to move.

Width (``channels``) and depth (``num_blocks``) plus the head sizes are
constructor arguments so a hyperparameter search can vary them.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray, Shaped

# pgx Hex observation has 4 feature planes per cell.
PGX_HEX_CHANNELS = 4

# Project board size, decided 2026-12-20. Note: stock pgx Hex only runs at 11x11,
# so 7x7 training needs a patched or custom env producing (7, 7, 4) observations.
BOARD_SIZE = 7


def _conv(conv: eqx.nn.Conv2d, x: Float[Array, "c n n"]) -> Float[Array, "o n n"]:
    """Apply an ``eqx.nn.Conv2d`` (stride 1) through an NHWC convolution.

    Same parameters and result as ``conv(x)``, but XLA:CPU runs NCHW
    convolutions inside loops (``lax.scan`` / ``while``, i.e. inside mctx
    search) on a very slow path: measured ~100x slower than NHWC on a 4-core
    CPU, 2026-12-20. Channels-last avoids that; the transposes are cheap.
    """
    y = jax.lax.conv_general_dilated(
        jnp.transpose(x, (1, 2, 0))[None],
        jnp.transpose(conv.weight, (2, 3, 1, 0)),
        window_strides=(1, 1),
        padding=conv.padding,
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )[0]
    y = jnp.transpose(y, (2, 0, 1))
    return y if conv.bias is None else y + conv.bias


def _norm(channels: int, groups: int) -> eqx.nn.GroupNorm:
    # GUESS: GroupNorm instead of BatchNorm. BatchNorm in Equinox needs explicit
    # state threading through vmap/mctx, which is awkward for search. GroupNorm is
    # stateless and behaves the same at train and inference time.
    return eqx.nn.GroupNorm(groups=min(groups, channels), channels=channels)


class ResNetBlock(eqx.Module):
    """Pre-activation residual block: (norm -> relu -> conv3x3) x 2 + skip."""

    norm1: eqx.nn.GroupNorm
    conv1: eqx.nn.Conv2d
    norm2: eqx.nn.GroupNorm
    conv2: eqx.nn.Conv2d

    def __init__(self, channels: int, *, norm_groups: int = 8, key: PRNGKeyArray):
        k1, k2 = jax.random.split(key)
        self.norm1 = _norm(channels, norm_groups)
        self.conv1 = eqx.nn.Conv2d(channels, channels, 3, padding=1, key=k1)
        self.norm2 = _norm(channels, norm_groups)
        self.conv2 = eqx.nn.Conv2d(channels, channels, 3, padding=1, key=k2)

    def __call__(self, x: Float[Array, "c n n"]) -> Float[Array, "c n n"]:
        y = _conv(self.conv1, jax.nn.relu(self.norm1(x)))
        y = _conv(self.conv2, jax.nn.relu(self.norm2(y)))
        return x + y


class ActorHead(eqx.Module):
    """Policy head: 1x1 conv -> flatten -> linear to n*n + 1 logits (incl. swap)."""

    norm: eqx.nn.GroupNorm
    conv: eqx.nn.Conv2d
    linear: eqx.nn.Linear

    def __init__(
        self,
        channels: int,
        board_size: int,
        *,
        head_channels: int = 2,
        norm_groups: int = 8,
        key: PRNGKeyArray,
    ):
        k1, k2 = jax.random.split(key)
        self.norm = _norm(channels, norm_groups)
        self.conv = eqx.nn.Conv2d(channels, head_channels, 1, key=k1)
        # GUESS: a dense layer over the whole board (AlphaZero style). It ties the
        # network to one board size; a fully convolutional head would not.
        self.linear = eqx.nn.Linear(
            head_channels * board_size * board_size,
            board_size * board_size + 1,
            key=k2,
        )

    def __call__(self, x: Float[Array, "c n n"]) -> Float[Array, " a"]:
        y = _conv(self.conv, jax.nn.relu(self.norm(x)))
        return self.linear(jnp.ravel(jax.nn.relu(y)))


class CriticHead(eqx.Module):
    """Value head: 1x1 conv -> flatten -> MLP -> tanh scalar."""

    norm: eqx.nn.GroupNorm
    conv: eqx.nn.Conv2d
    hidden: eqx.nn.Linear
    out: eqx.nn.Linear

    def __init__(
        self,
        channels: int,
        board_size: int,
        *,
        hidden_size: int = 64,
        norm_groups: int = 8,
        key: PRNGKeyArray,
    ):
        k1, k2, k3 = jax.random.split(key, 3)
        self.norm = _norm(channels, norm_groups)
        self.conv = eqx.nn.Conv2d(channels, 1, 1, key=k1)
        self.hidden = eqx.nn.Linear(board_size * board_size, hidden_size, key=k2)
        self.out = eqx.nn.Linear(hidden_size, "scalar", key=k3)

    def __call__(self, x: Float[Array, "c n n"]) -> Float[Array, ""]:
        y = _conv(self.conv, jax.nn.relu(self.norm(x)))
        y = jax.nn.relu(self.hidden(jnp.ravel(jax.nn.relu(y))))
        return jnp.tanh(self.out(y))


class Network(eqx.Module):
    """ResNet policy/value network for pgx Hex.

    Defaults are a GUESS at a "small" net for 7x7: 64 channels, 6 blocks
    (about 0.46M parameters). Tune via hyperparameter search.
    """

    board_size: int = eqx.field(static=True)
    stem: eqx.nn.Conv2d
    blocks: tuple[ResNetBlock, ...]
    actor: ActorHead
    critic: CriticHead

    def __init__(
        self,
        board_size: int = BOARD_SIZE,
        *,
        channels: int = 64,
        num_blocks: int = 6,
        in_channels: int = PGX_HEX_CHANNELS,
        policy_head_channels: int = 2,
        value_hidden_size: int = 64,
        norm_groups: int = 8,
        key: PRNGKeyArray,
    ):
        k_stem, k_blocks, k_actor, k_critic = jax.random.split(key, 4)
        self.board_size = board_size
        self.stem = eqx.nn.Conv2d(in_channels, channels, 3, padding=1, key=k_stem)
        self.blocks = tuple(
            ResNetBlock(channels, norm_groups=norm_groups, key=k)
            for k in jax.random.split(k_blocks, num_blocks)
        )
        self.actor = ActorHead(
            channels,
            board_size,
            head_channels=policy_head_channels,
            norm_groups=norm_groups,
            key=k_actor,
        )
        self.critic = CriticHead(
            channels,
            board_size,
            hidden_size=value_hidden_size,
            norm_groups=norm_groups,
            key=k_critic,
        )

    @property
    def num_actions(self) -> int:
        return self.board_size * self.board_size + 1

    def __call__(
        self, obs: Shaped[Array, "n n c"]
    ) -> tuple[Float[Array, " a"], Float[Array, ""]]:
        return self.heads(self.trunk(obs))

    def trunk(self, obs: Shaped[Array, "n n c"]) -> Float[Array, "c n n"]:
        """Shared body: stem + residual blocks (for auxiliary heads)."""
        # pgx gives bool, channels-last; Equinox convs want float, channels-first.
        x = jnp.transpose(obs.astype(jnp.float32), (2, 0, 1))
        x = _conv(self.stem, x)
        for block in self.blocks:
            x = block(x)
        return x

    def heads(
        self, x: Float[Array, "c n n"]
    ) -> tuple[Float[Array, " a"], Float[Array, ""]]:
        return self.actor(x), self.critic(x)

    @staticmethod
    def cells(x: Float[Array, "c n n"]) -> Float[Array, "t c"]:
        """Trunk output as one feature vector per cell, in action order."""
        return x.reshape(x.shape[0], -1).T


NETWORK_KINDS = ("resnet", "transformer")


def make_network(
    kind: str = "resnet",
    board_size: int = BOARD_SIZE,
    *,
    in_channels: int = PGX_HEX_CHANNELS,
    key: PRNGKeyArray,
    **kwargs,
) -> eqx.Module:
    """Build a policy/value network by name, for config files and HPO.

    ``kind="resnet"`` -> :class:`Network` (kwargs: ``channels``, ``num_blocks``, ...).
    ``kind="transformer"`` -> :class:`hex_rl.transformer.TransformerNetwork`
    (kwargs: ``d_model``, ``num_layers``, ``num_heads``, ``mlp_ratio``, ...).
    Both take an ``(n, n, c)`` observation and return ``(logits, value)``.
    """
    if kind == "resnet":
        return Network(board_size, in_channels=in_channels, key=key, **kwargs)
    if kind == "transformer":
        from hex_rl.transformer import TransformerNetwork

        return TransformerNetwork(
            board_size, in_channels=in_channels, key=key, **kwargs
        )
    raise ValueError(f"unknown network {kind!r}; expected one of {NETWORK_KINDS}")
