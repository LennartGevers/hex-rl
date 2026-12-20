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
