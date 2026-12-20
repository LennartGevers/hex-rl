# hex-rl

## Training

From the shell: `uv run hex-rl --help` (every `Config` field is a flag).

From Python, e.g. a notebook or an HPO harness:

```python
from hex_rl import Config, train, load_checkpoint

result = train(Config(board_size=7, iterations=20), checkpoint_dir="", verbose=False)
result.model           # trained equinox Network
result.history         # one metrics dict per iteration (losses, timings, win_rate on eval iterations)
result.final_win_rate  # last eval vs. a uniform random player

# Keyword overrides, dicts, early stopping and a wall-clock budget:
train({"num_simulations": 32}, iterations=500, time_budget_s=4 * 3600,
      callback=lambda it, model, metrics: metrics.get("win_rate", 0) > 0.99)

# Checkpoints land in cfg.checkpoint_dir with a config.json next to them:
net = load_checkpoint("checkpoints/model_7x7_00020.eqx")
```

## Visualising games in Jupyter

`hex_rl.viz` draws pgx Hex states (any board size) as dark-mode SVG with neon accents
(`style="grey"` for plain greyscale). The first player (cyan discs) connects top and
bottom, the second (magenta rings) left and right. A finished game shows a glowing line
along the winning path; the last move is a yellow dot.

```python
from IPython.display import SVG
from hex_rl.viz import render, animate, play_random_game

game = play_random_game(7)               # list of pgx states, or your own
SVG(render(game[-1]).tostring())         # one position, winning path drawn
animate(game)                            # scrubbable player with play/pause
render(state, index=3, heat=visits)      # one game of a batch, MCTS visits shaded
```

`animate` also takes a state stacked along time, as `lax.scan` returns it
(pass `index=` for a batched scan), and drops frames after the game ended.
