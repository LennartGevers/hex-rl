"""Hex environment for self-play: pgx Hex at any size, with the swap rule off.

The small-board fix (pgx 2.6 only runs 11x11) lives in ``hex_rl.hex_env``.
This module only removes the swap rule on top of it.
"""

from hex_rl.hex_env import SizedHex


class NoSwapHex(SizedHex):
    # Swap rule is OFF (Lenny, 2026-12-20), matching the hex/ engine. The swap
    # action stays in the action space so shapes match pgx and the network, but
    # it is never legal, and the "can swap" observation plane is always zero.
    def _step(self, state, action, key):
        state = super()._step(state, action, key)
        return state.replace(legal_action_mask=state.legal_action_mask.at[-1].set(False))

    def _observe(self, state, player_id):
        return super()._observe(state, player_id).at[..., 3].set(False)


def make_env(size: int) -> NoSwapHex:
    """Hex without the swap rule. Actions 0..size*size-1 place a stone; the
    last action (size*size, pgx's swap) is never legal.

    Observations are (size, size, 4) bools from the current player's view:
    own stones, opponent stones, colour plane, can-swap plane (always 0).
    """
    return NoSwapHex(size=size)
