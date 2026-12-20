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

## Hyperparameter search on the GPUs

Install the HPO tools and the CUDA build of JAX (Linux with NVIDIA GPUs):

```bash
uv sync --extra hpo --extra cuda
wandb login                      # once per machine
```

First check the machine with the smoke test: a few tiny trials, one worker per GPU,
all writing to one study. It takes a few minutes and ends with PASS or FAIL.

```bash
uv run --extra hpo --extra cuda python scripts/gpu_smoke_test.py \
    --workers 2 --wandb-project hex-rl --wandb-entity lgevers-ai
```

A real round: the launcher starts one worker per visible GPU on a shared study, logs each
to `runs/<study>/worker<i>.log`, prints a status line every 10 minutes and the top trials
at the end. `--trials` is the total for the round. `cost_model.json` in the repo root is the
MacBook Air M4 calibration and the default `--cost-model`; W&B defaults to project `hex-rl`,
entity `lgevers-ai` (`--wandb-project ""` turns it off).

```bash
mkdir -p runs && nohup uv run --extra hpo --extra cuda python scripts/launch_hpo.py \
    --study round1 --trials 300 > runs/round1.log 2>&1 &
tail -f runs/round1.log
```

Running the same command again resumes the study. Other `hex_rl.hpo.run` flags pass
through (`--budget-s`, `--base '{...}'`, `--final-opponents ''`, ...). `--gpus 0` picks
GPUs; `--workers-per-gpu 2` packs small trials two to a GPU. Ctrl-C (or `kill -INT`) stops
all workers.

Where the data goes:

| What | Where | Look at it with |
|---|---|---|
| Optuna study (params, scores, pruning) | `runs/<study>/optuna.journal`, shared by all workers | `optuna-dashboard runs/<study>/optuna.journal` |
| Curves (loss, win rate, moves/s, simulated CPU s) | W&B, one run per trial, grouped by study; also `runs/<study>/trial_NNNN/metrics.jsonl` | wandb.ai, or pandas |
| Checkpoints | `runs/<study>/trial_NNNN/model_rung*_*.eqx`, best 2 per trial by rung score (`--keep-checkpoints`) | `load_checkpoint(path)` (reads `config.json` next to it) |
| Trial summary | `runs/<study>/trial_NNNN/trial.json`; `runs/<study>/summary.json` (all trials, best first) | any editor |

Without network, `WANDB_MODE=offline` logs locally and `wandb sync runs/<study>/trial_*/wandb/offline-run-*`
uploads later. Leave out `--wandb-project` to skip W&B.
