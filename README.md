# hex-rl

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
