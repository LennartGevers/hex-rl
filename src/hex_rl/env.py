"""Hex environment on top of pgx.

pgx 2.6's ``Hex(size=...)`` only works for size 11: the default ``State`` and
``GameState`` fields are hard-coded to an 11x11 board, so ``init`` crashes for
any other size. ``SizedHex`` fixes this by building correctly sized initial
state in ``_init``. Everything else (step, swap rule, rewards) is pgx's code.
"""

import jax
import jax.numpy as jnp
import pgx.hex
from pgx._src.games.hex import GameState


class SizedHex(pgx.hex.Hex):
    def _init(self, key: jax.Array) -> pgx.hex.State:
        n = self.size * self.size
        player_order = jnp.array([[0, 1], [1, 0]])[
            jax.random.bernoulli(key).astype(jnp.int32)
        ]
        x = GameState(board=jnp.zeros(n, jnp.int32))
        return pgx.hex.State(
            current_player=player_order[x.color],
            observation=jnp.zeros((self.size, self.size, 4), dtype=jnp.bool_),
            legal_action_mask=jnp.ones(n + 1, dtype=jnp.bool_).at[-1].set(False),
            _player_order=player_order,
            _x=x,
        )

    # Swap rule is OFF (Lenny, 2026-12-20), matching the hex/ engine. The swap
    # action stays in the action space so shapes match pgx, but it is never
    # legal, and the "can swap" observation plane is always zero.
    def _step(self, state, action, key):
        state = super()._step(state, action, key)
        return state.replace(legal_action_mask=state.legal_action_mask.at[-1].set(False))

    def _observe(self, state, player_id):
        return super()._observe(state, player_id).at[..., 3].set(False)


def make_env(size: int) -> SizedHex:
    """Hex without the swap rule. Actions 0..size*size-1 place a stone; the
    last action (size*size, pgx's swap) is never legal.

    Observations are (size, size, 4) bools from the current player's view:
    own stones, opponent stones, colour plane, can-swap plane (always 0).
    """
    return SizedHex(size=size)
