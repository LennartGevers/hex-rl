"""Let a JAX / pgx agent play in hexlib (the PyTorch code in `hex/`), e.g. in `hex/tournament.py`.

    cd hex
    ../.venv/bin/python tournament.py bridge opponents/strong5.pt hex_rl.hexlib_adapter:one_ply_agent

The JAX side
------------
A JAX agent is a function

    act_fn(state: pgx.hex.State, key) -> actions int32 [B]

that gets a *batch* of pgx states (leading dimension B, as after
`jax.vmap(env.init)`) and returns one pgx action per state. It should only
play actions with `state.legal_action_mask` True. Because it gets a full pgx
State, an MCTS agent can hand it to `mctx` as the root and call `env.step`
inside its `recurrent_fn`, exactly as during training.

`JaxAgent(act_fn, size)` turns that into a hexlib agent (`act(obs) -> cells`).

What the adapter translates
---------------------------
1. Board orientation. hexlib shows every player the board "as if I were red":
   +1 my stones, connecting top to bottom; for blue, rows and columns are
   swapped. pgx keeps the real board and puts the colour in the observation
   (channel 2). Both use cell = row * n + col, the same six neighbours, and
   the same goals: pgx's first player (black, colour 0) connects top-bottom
   like hexlib's RED, pgx's white (colour 1) connects left-right like BLUE.
   So the adapter un-rotates blue's view (transpose) to rebuild the real
   board, and rotates the chosen cell back the same way.
2. Whose turn it is. hexlib does not tell the agent its colour. Without a
   swap rule red always moves on an even number of stones, so the colour is
   `stones % 2`. This also holds after the random opening stones of
   `tournament.py`, which alternate colours like normal moves.
3. The swap move. pgx has one extra action, index n * n, legal only on move 2.
   hexlib has no swap rule, so the adapter sets it to illegal in
   `legal_action_mask`. If the agent plays it anyway, `act` raises.
4. pgx's internal board. pgx stores each chain of stones as one id (positive
   for the player to move, negative for the opponent) and uses those ids to
   detect a win in `env.step`. The adapter recomputes the chains, so stepping
   the rebuilt state behaves like stepping a state pgx built itself
   (`tests/test_hexlib_adapter.py` checks this against real pgx games).

pgx 2.6.0 cannot `init` boards other than 11 x 11; use `hex_rl.hex_env.make_env`.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pgx
import pgx.hex
import torch

from .hex_env import make_env

ActFn = Callable[[pgx.hex.State, jax.Array], jax.Array]


def _neighbours(n: int) -> np.ndarray:
    """[N, 6] neighbour cells, N (a dummy cell) where off the board. Same as pgx and hexlib."""
    out = np.full((n * n, 6), n * n, dtype=np.int32)
    for r in range(n):
        for c in range(n):
            for k, (dr, dc) in enumerate([(-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0)]):
                if 0 <= r + dr < n and 0 <= c + dc < n:
                    out[r * n + c, k] = (r + dr) * n + c + dc
    return out


def _chain_ids(board: jax.Array, nbr: jax.Array) -> jax.Array:
    """board [N] (+1 / -1 / 0) -> [N]: for every stone the largest cell + 1 of its chain, 0 if empty.

    Spreads the largest id over neighbouring stones of the same colour until
    nothing changes. pgx only needs one id per chain, unique on the board.
    """
    N = board.shape[0]
    ids0 = jnp.where(board != 0, jnp.arange(1, N + 1), 0)
    same = (jnp.append(board, 0)[nbr] == board[:, None]) & (board[:, None] != 0)  # [N, 6]

    def spread(carry):
        ids, _ = carry
        new = jnp.maximum(ids, jnp.where(same, jnp.append(ids, 0)[nbr], 0).max(1))
        return new, (new != ids).any()

    return jax.lax.while_loop(lambda c: c[1], spread, (ids0, True))[0]


def _make_state_fn(env: pgx.hex.Hex, n: int):
    """A jitted function: hexlib views [B, n, n] int8 -> batched pgx.hex.State (swap made illegal)."""
    nbr = jnp.asarray(_neighbours(n))
    N = n * n

    def one(view):
        stones = (view != 0).sum()
        colour = (stones % 2).astype(jnp.int32)  # 0: red / black to move, 1: blue / white
        # back to the real board, +1 = stones of the player to move
        mine = jnp.where(colour == 0, view, view.T).reshape(N).astype(jnp.int32)
        x = pgx._src.games.hex.GameState(step_count=stones.astype(jnp.int32),
                                         board=_chain_ids(mine, nbr) * mine, terminated=jnp.bool_(False))
        legal = jnp.append(mine == 0, False)  # hexlib has no swap rule, so never offer it
        state = pgx.hex.State(current_player=colour, legal_action_mask=legal, _step_count=stones.astype(jnp.int32),
                              _player_order=jnp.int32([0, 1]), _x=x,
                              observation=jnp.zeros((n, n, 4), jnp.bool_))
        # GUESS: the observation is what pgx itself would show, so channel 3 ("can swap") is
        # True on move 2 although the swap is masked out. Only matters with `--opening 1`.
        return state.replace(observation=env.observe(state))

    return jax.jit(jax.vmap(one))


def _bucket(b: int) -> int:
    """Pad batches to a power of two so jit compiles a handful of shapes, not one per batch size."""
    return 1 << max(b - 1, 0).bit_length()


class JaxAgent:
    """A hexlib agent that asks a JAX agent `act_fn(state, key) -> actions` for its moves."""

    def __init__(self, act_fn: ActFn, size: int, seed: int = 0, name: str = "jax"):
        self.act_fn, self.size, self.name = act_fn, size, name
        self.env = make_env(size)
        self.key = jax.random.PRNGKey(seed)
        self._states = _make_state_fn(self.env, size)

    def states(self, board: torch.Tensor) -> pgx.hex.State:
        """hexlib `obs.board` [B, n, n] -> batched pgx states (no padding)."""
        return self._states(jnp.asarray(board.cpu().numpy()))

    def act(self, obs) -> torch.Tensor:
        n, B = self.size, len(obs)
        if obs.cfg.size != n:
            raise ValueError(f"{self.name} plays on {n} x {n}, this game is {obs.cfg.size} x {obs.cfg.size}")
        view = obs.board.cpu().numpy()
        pad = np.repeat(view[:1], _bucket(B) - B, 0)
        state = self._states(jnp.asarray(np.concatenate([view, pad])))
        self.key, key = jax.random.split(self.key)
        actions = np.asarray(self.act_fn(state, key))[:B].astype(np.int64)
        if (actions >= n * n).any():
            raise ValueError(f"{self.name} played the swap move, which hexlib does not have")
        stones = (view != 0).reshape(B, -1).sum(1)
        cells = np.where(stones % 2 == 0, actions, actions % n * n + actions // n)  # real board -> blue's view
        return torch.as_tensor(cells, device=obs.board.device)


# ---------------------------------------------------------------------------
# Two simple JAX agents, to check the plumbing and as templates.


def random_act(state: pgx.hex.State, key: jax.Array) -> jax.Array:
    """A uniformly random legal action."""
    logits = jnp.where(state.legal_action_mask, 0.0, -jnp.inf)
    return jax.random.categorical(key, logits)


def make_one_ply_act(size: int) -> ActFn:
    """Wins at once if it can, else blocks an immediate win of the opponent, else random.

    Uses only `env.step` on the rebuilt state, like the `recurrent_fn` of an
    MCTS would: if the chain ids were rebuilt wrongly, it would miss wins.
    """
    env = make_env(size)
    N = size * size

    def one(state, key):
        cells = jnp.arange(N)
        legal = state.legal_action_mask[:N]
        win = jax.vmap(lambda a: env.step(state, a).terminated)(cells) & legal
        # the opponent's wins: let me "pass" by giving the move to the opponent on the same board
        x = state._x
        them = state.replace(_x=x._replace(board=-x.board, step_count=x.step_count + 1))
        block = jax.vmap(lambda a: env.step(them, a).terminated)(cells) & legal
        urgent = jnp.where(win.any(), win, block)
        pick = jnp.where(urgent.any(), urgent, legal)
        return jax.random.categorical(key, jnp.where(pick, 0.0, -jnp.inf))

    step = jax.jit(jax.vmap(one))
    return lambda state, key: step(state, jax.random.split(key, state.current_player.shape[0]))


def make_greedy_act(net) -> ActFn:
    """For a network `obs [n, n, 4] -> (logits [n * n + 1], value)`: the legal action with the highest logit.

    Fits `hex_rl.network.Network`. No search: this measures the raw policy.
    """

    @jax.jit
    def act(state, key):
        logits, _ = jax.vmap(net)(state.observation)
        return jnp.where(state.legal_action_mask, logits, -jnp.inf).argmax(1)

    return act


def random_agent(cfg) -> JaxAgent:
    return JaxAgent(jax.jit(random_act), cfg.size, name="jax-random")


def one_ply_agent(cfg) -> JaxAgent:
    return JaxAgent(make_one_ply_act(cfg.size), cfg.size, name="jax-one-ply")
