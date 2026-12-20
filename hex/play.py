"""Play Hex yourself, against a bot or a network.

    python play.py                          # you (red, moving first) against the bridge bot, 5 x 5
    python play.py runs/net.pt              # against the network you trained
    python play.py opponents/strong7.pt     # against a strong network, on its 7 x 7 board
    python play.py path --blue --size 9     # you are blue and move second, on a larger board

A window opens and you play with the mouse. It can be resized; U takes your
last move back (also after the game has ended), N starts a new game, F11
fills the screen, Ctrl + and Ctrl - change the size of the text, Esc quits.
Red has to join the two red borders, blue the two blue ones.

Against a network, S (or `--scores`) writes a number into every empty cell:
the score the network gives a stone of yours there. For a network from
train.py that is the predicted result of the game after that move (+1 = the
player to move wins), for the networks in opponents/ it is the score of the
move before the softmax. The ringed cell is the one the network would play.

Without a screen (over SSH) or with `--text` the game runs in the terminal:
type a cell like d4 (column letter, row number), `undo` or `new`.
"""

from hexlib.cli_play import main

if __name__ == "__main__":
    main(__doc__)
