# Hex

Train a network to play the board game Hex, play against it yourself, and
compare it with bots and with other networks.

## The game

- The board is a rhombus of n x n hexagonal cells, empty at the start.
- Red and blue take turns putting one stone on any empty cell. Red moves first.
- **Red wins by connecting top and bottom, blue by connecting left and right.**
- Stones are never moved or removed, and there are no draws.

Moving first is a big advantage. So in every comparison a position is played
twice, with the colours exchanged.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e .              # installs PyTorch, pygame and pytest
python -m pytest              # checks that everything works, a few seconds
```

Python 3.10 or newer and PyTorch 2.9 or newer are needed.

## What is where

| | file | what it is |
|---|---|---|
| **read** | `train.py` | the training: self-play, choosing a move by trying every move, the loss, the gradient steps |
| **read** | `net.py` | the network: a board goes in, a prediction of the result comes out |
| run | `play.py` | play against a bot or a network yourself |
| run | `tournament.py` | let bots and networks play each other |
| no need to read | `hexlib/` | rules, bots, matches, network files, the window, tests |
| | `opponents/` | trained networks to measure yourself against |
| | `AGENTS.md` | the same information in short, for AI coding assistants |
| | `runs/` | your own networks (created by `train.py`) |

Everything you need to understand is in `train.py` and `net.py`. You don't
need to look at `hexlib/`, but you can if you want to.

## Using it

```bash
python train.py                                   # 5 x 5, about a minute and a half on a laptop
python play.py runs/net.pt                        # play against your network
python play.py runs/net.pt --scores               # ... and see its score for every cell (key S in the window)
python tournament.py runs/net.pt bridge path random
python tournament.py runs/net.pt opponents/medium5.pt opponents/strong5.pt
```

Every script explains its options with `--help`.

`train.py` prints a line every 100 iterations and saves the network:

```
iter  1000     81s  moves per game 14.3  loss 0.456  wins vs random 100.0%  path 89.2%  bridge 68.0%
```

The win rates are from 400 games against each bot, half of them with each
colour. They jump by a few points from line to line; that is noise. The
default run of 1,000 iterations ends near 89 % against `path` and 68 %
against `bridge`.

A saved network is one file that contains the whole computation. It keeps
playing after you change `net.py`, so you can always compare a new idea with
an old network in `tournament.py`.

## The players

| name | what it is |
|---|---|
| `random` | any empty cell |
| `path` | plays where its own shortest path and the opponent's cross |
| `bridge` | like `path`, and it knows the bridge pattern of Hex. Much stronger. |
| `opponents/medium5.pt`, `medium7.pt`, `medium9.pt` | trained networks for 5 x 5, 7 x 7 and 9 x 9 |
| `opponents/strong5.pt`, `strong7.pt`, `strong9.pt` | stronger trained networks for the same boards |

A network only plays on the board size it was trained for.

## The library calls in `train.py`

```python
cfg = HexConfig(size=5)
env = VecHex(cfg, 256, device)   # 256 games that are played at the same time
env.reset()                      # all boards empty, red to move
env.done                         # [256] True where a game is over
env.player                       # [256] whose turn it is: 0 = red, 1 = blue
env.winner                       # [256] 0 = red, 1 = blue, -1 = still running
env.n_moves                      # [256] number of stones on each board

obs = env.observe()              # the boards as the player to move sees them
obs.board                        # [256, n, n]: +1 my stones, -1 the opponent's, 0 empty
obs.legal()                      # [256, n * n] True for the empty cells
obs[idx]                         # the same for some of the games only

env.step(moves)                  # moves [256]: one cell (row * n + column) per game, as seen in obs
env.step(env.random_moves(), absolute=True)   # one random stone in every game

player = Player(model)           # from train.py: your network plus "try every move" = one score per cell
NetAgent(player)                 # plays the empty cell with the highest score
win_rate(cfg, agent, BOTS["bridge"](), 400, device)   # share of 400 games that agent wins
save_network(path, player, cfg)  # the file for play.py and tournament.py
```

`obs.board` is always turned such that the player to move connects top and
bottom. For blue, rows and columns are exchanged and the colours swapped, so
a network never has to know which colour it plays.
