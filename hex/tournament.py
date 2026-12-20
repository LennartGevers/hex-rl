"""Let bots and networks play against each other and print a table of results.

    python tournament.py bridge path random --size 7
    python tournament.py runs/net.pt bridge path random
    python tournament.py runs/net.pt opponents/medium5.pt opponents/strong5.pt --games 2000

Every agent plays every other agent `--games` times. A game starts from a few
random stones (`--opening`), and every such opening is played twice with the
colours exchanged, because the player who moves first has a big advantage.
All pairings get the same openings. The board size is read from the first
network file; all networks in one tournament must be for the same size.

The column "win %" is the share of games won, "±" its standard error.
Networks play the move they score highest (`--temperature 0`). Do not combine
that with `--opening 0`: every game would be the same.
"""

from hexlib.cli_tournament import main

if __name__ == "__main__":
    main(__doc__)
