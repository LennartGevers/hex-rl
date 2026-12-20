"""pgx's Hex environment, fixed for boards other than 11 x 11.

In pgx 2.6.0 `pgx.hex.Hex(size=n)` crashes in `init` for every n != 11:
`Game.init()` and the `State` defaults always build an 11 x 11 board.
`make_env(n)` returns a Hex whose `init` builds an n x n board; `step` and
`observe` already work for any size.
"""

import jax
import jax.numpy as jnp
import pgx.hex
from pgx._src.games.hex import GameState


class SizedHex(pgx.hex.Hex):
    def _init(self, key):
        n = self.size
        order = jnp.array([[0, 1], [1, 0]])[jax.random.bernoulli(key).astype(jnp.int32)]
        x = GameState(board=jnp.zeros(n * n, jnp.int32))
        return pgx.hex.State(current_player=order[x.color], _player_order=order, _x=x,
                             observation=jnp.zeros((n, n, 4), jnp.bool_),
                             legal_action_mask=jnp.ones(n * n + 1, jnp.bool_).at[-1].set(False))


def make_env(size: int) -> pgx.hex.Hex:
    return pgx.hex.Hex(size=11) if size == 11 else SizedHex(size=size)
