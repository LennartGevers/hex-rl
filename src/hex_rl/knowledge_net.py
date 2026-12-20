"""Wrap a policy/value network with Hex knowledge: feature planes and aux heads.

``KnowledgeNet(base, ...)`` behaves like ``base`` for search and play
(``net(obs) -> (logits, value)`` on a raw pgx observation), and adds

* ``use_features``: the base net sees ``knowledge.with_features(obs)``
  (4 raw planes + ``knowledge.FEATURE_PLANES``) instead of the raw planes;
  build ``base`` with ``in_channels=FEATURED_CHANNELS``.
* ``aux_heads``: two small heads on the shared trunk, used only in training:
    - distance: stones I / the opponent still need to connect, / n (sigmoid)
    - chain: per cell, +1 if it ends in the mover's winning chain, -1 if in
      the opponent's (tanh)

``base`` must provide ``trunk(obs)``, ``heads(h)`` and ``cells(h)`` (both
``hex_rl.network.Network`` and ``hex_rl.transformer.TransformerNetwork`` do).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray, Shaped

from hex_rl import knowledge
from hex_rl.network import PGX_HEX_CHANNELS

FEATURED_CHANNELS = PGX_HEX_CHANNELS + knowledge.FEATURE_PLANES


def trunk_width(base) -> int:
    """Feature size per cell of ``base.trunk``."""
    n = base.board_size
    h = jax.eval_shape(base.trunk, jnp.zeros((n, n, _in_channels(base)), jnp.float32))
    return jax.eval_shape(base.cells, h).shape[-1]


def _in_channels(base) -> int:
    if hasattr(base, "stem"):
        return base.stem.in_channels
    return base.embed.in_features


class KnowledgeNet(eqx.Module):
    base: eqx.Module
    use_features: bool = eqx.field(static=True)
    dist_head: eqx.nn.Linear | None
    chain_head: eqx.nn.Linear | None

    def __init__(self, base, *, use_features: bool, aux_heads: bool, key: PRNGKeyArray):
        self.base = base
        self.use_features = use_features
        if aux_heads:
            k1, k2 = jax.random.split(key)
            d = trunk_width(base)
            self.dist_head = eqx.nn.Linear(d, 2, key=k1)
            self.chain_head = eqx.nn.Linear(d, "scalar", key=k2)
        else:
            self.dist_head = self.chain_head = None

    @property
    def board_size(self) -> int:
        return self.base.board_size

    @property
    def num_actions(self) -> int:
        return self.base.num_actions

    def _trunk(self, obs):
        x = knowledge.with_features(obs) if self.use_features else obs
        return self.base.trunk(x)

    def __call__(
        self, obs: Shaped[Array, "n n c"]
    ) -> tuple[Float[Array, " a"], Float[Array, ""]]:
        return self.base.heads(self._trunk(obs))

    def aux(self, obs: Shaped[Array, "n n c"]):
        """``(logits, value, distance[2], chain[n, n])`` for training."""
        h = self._trunk(obs)
        logits, value = self.base.heads(h)
        cells = self.base.cells(h)
        n = self.board_size
        dist = jax.nn.sigmoid(self.dist_head(cells.mean(0)))
        chain = jnp.tanh(jax.vmap(self.chain_head)(cells)).reshape(n, n)
        return logits, value, dist, chain
