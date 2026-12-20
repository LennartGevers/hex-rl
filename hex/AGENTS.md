# Notes for AI coding assistants

A small project in which a network learns the board game Hex by playing
against itself. The student's task is to build a stronger player, with your
help. `README.md` has the long version of what follows.

## Files

| file | what it is |
|---|---|
| `train.py` | the whole training: self-play, choosing moves, the loss. **Main file to change.** |
| `net.py` | the network (one hidden layer). **Replace it with better architectures.** |
| `play.py` | play against a bot or a network in a window (`--text` for the terminal) |
| `tournament.py` | let bots and networks play each other, prints a table of win rates |
| `hexlib/` | rules, parallel games, bots, saving, window, tests. Normally no need to change it. |
| `opponents/` | trained networks to measure against: `medium5/7/9.pt`, `strong5/7/9.pt` |
| `runs/` | networks written by `train.py` (default `runs/net.pt`) |

## Commands

```bash
pip install -e .                 # once; needs Python >= 3.10 and PyTorch >= 2.9
python -m pytest                 # 20 tests, a few seconds
python train.py                  # 5 x 5 board, CPU, one to two minutes
python train.py --size 7 --device cuda --out runs/my7.pt
python tournament.py runs/net.pt opponents/medium5.pt opponents/strong5.pt bridge path
python play.py runs/net.pt --scores
```

Every script has `--help`. `train.py` prints the win rates against the bots
`random`, `path` and `bridge` every 100 iterations and saves the network.

## The rules of Hex

n x n hexagonal cells. Red and blue alternately put a stone on an empty cell,
red first; stones never move. Red wins by connecting top and bottom, blue by
connecting left and right. There are no draws. Moving first is a big
advantage, so every comparison plays each opening twice with colours exchanged.

## Conventions you must keep

- **A cell** is the number `row * n + column`. In names like `c3` the letter
  is the column and the number the row.
- **A board** given to a network is `[B, n, n]`, dtype int8, in the view of
  the player to move: `+1` my stones, `-1` the opponent's, `0` empty, and
  turned such that I always connect TOP and BOTTOM. For blue, rows and columns
  are exchanged and the colours swapped. A network never knows its colour.
- **A saved network** is "board `[B, n, n]` in, scores `[B, n * n]` out". The
  empty cell with the highest score is played; occupied cells are masked by
  the caller. `play.py`, `tournament.py` and all opponents rely on this.
- **A value network** (`net.py` as handed out) returns one number per board:
  the predicted result for the player to move, +1 win, -1 loss. The output is
  not bounded. To play, it must be wrapped in `Player` from `train.py`, which
  tries every move (`look_ahead`) and returns one score per cell.
  `train.py` saves `Player(model)`, not `model`.
- **A policy network** already returns one score per cell and is saved as it is.
- A network only plays on the board size it was trained for.

## How the training works now

One iteration in `train.py`:
1. 256 games in parallel, the network plays both colours. For a move it
   evaluates the board after every possible move as the opponent sees it
   (`look_ahead`: n * n boards per game and move) and takes the worst one for
   the opponent. One move in ten is random (`RANDOM_MOVES`).
2. Every position gets the result of its game for the player to move (+1 / -1).
3. `STEPS = 16` gradient steps on `((predictions - results) ** 2).mean()`.

## Library calls

```python
from hexlib import BOTS, HexConfig, NetAgent, VecHex, load_network, save_network, win_rate

cfg = HexConfig(size=5)
env = VecHex(cfg, 256, device, seed=0)   # 256 games at once
env.reset()
env.done, env.player, env.winner, env.n_moves   # [256] each; player/winner: 0 red, 1 blue, winner -1 = running
obs = env.observe()              # the view of the player to move
obs.board                        # [256, n, n] int8
obs.legal()                      # [256, n * n] bool, True = empty
obs[idx]                         # some of the games
env.step(moves)                  # [256] cells as seen in obs; finished games ignore theirs
env.step(env.random_moves(), absolute=True)     # absolute=True: cells of the real board

agent = NetAgent(model)          # model: board -> scores; temperature=0 plays the best move
win_rate(cfg, agent, BOTS["bridge"](), 400, device)   # share of 400 games won
save_network(path, model, cfg)   # model: board -> scores (wrap a value network in Player first)
model, cfg = load_network(path, device)
```

## Things that go wrong

- `save_network` uses `torch.export` with a free batch size. The forward pass
  must work for any B and must not branch in Python on tensor values. The
  model is copied to the CPU and set to `eval()` before saving.
- Convert the int8 board with `.float()` before any layer.
- `look_ahead` makes self-play cost n * n network calls per move. A larger
  network or board slows the games down much more than the gradient steps.
- `tournament.py --temperature` above 0 samples from the softmax of the
  scores. That suits policy networks; value scores are too close together.
- 400 games give a win rate with about +-2.5 points of noise. Do not read
  small differences between two log lines as progress; use `tournament.py`
  (1,000 games per pairing by default) to compare networks.

## Working with the student

The student has to understand and explain every change. Keep `train.py`
readable, change one thing at a time, and say plainly what was measured:
which command, how long it ran, and the win rates it printed. Report what
did not help as well.
