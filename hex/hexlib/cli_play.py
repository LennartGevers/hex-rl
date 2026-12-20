"""What `python play.py` runs: one human against one agent, in a window or in the terminal."""

import argparse
import copy

import torch

from .agents import NetAgent, board_of, make_agent
from .game import BLUE, EMPTY, RED, HexGame, cell_name, parse_cell
from .vec_game import Obs

COLOUR = {RED: "red", BLUE: "blue"}


def observation(game: HexGame) -> Obs:
    """Show a plain game to an agent: a batch of one, in the view of the player to move."""
    stones = {EMPTY: 0, RED: 1, BLUE: -1}
    board = torch.tensor([[stones[s] for s in row] for row in game.board], dtype=torch.int8)[None]
    return Obs(game.cfg, board if game.player == RED else -board.transpose(1, 2))


def scores_for(opponent, game: HexGame) -> list[float] | None:
    """What the opponent's network says about every cell, for the player to move in `game`.

    One number per cell, row by row as on the real board; None if the opponent is a bot. The numbers are
    whatever the network file computes: for a value network (train.py) the predicted result after a stone
    on that cell, for a policy network the score (logit) of that move. Higher = the network prefers it.
    """
    if not isinstance(opponent, NetAgent):
        return None
    n = game.cfg.size
    with torch.no_grad():
        scores = opponent.model(observation(game).board)[0].float().view(n, n)
    if game.player == BLUE:  # the network answered in blue's view: swap rows and columns back
        scores = scores.T
    return scores.flatten().tolist()


class Terminal:
    """The game as text. `gui.Window` offers the same five methods with a real board."""

    def __init__(self, cfg, scores: bool = False):
        self.n, self.print_scores = cfg.size, scores

    def say(self, text: str) -> None:
        print("   " + text)

    def show(self, game: HexGame, human: int) -> None:
        if game.done or game.player == human:  # not again while the opponent thinks
            print("\n" + game.draw())

    def ask(self, game: HexGame, human: int, can_undo: bool, scores=None):
        """Returns a cell, 'undo', 'new', or None if the input makes no sense."""
        if scores and self.print_scores:  # the network's score for every empty cell, laid out like the board
            n = self.n
            print("   scores of the opponent's network for your moves:")
            for r in range(n):
                cells = [f"{scores[r * n + c]:6.2f}" if game.board[r][c] == EMPTY else "     ." for c in range(n)]
                print("   " + "   " * r + " ".join(cells))
        text = input(f"your move ({COLOUR[human]}): ").strip().lower()
        return text if text in ("undo", "new") else parse_cell(text, self.n)

    def wait(self, work):
        """Let the opponent think: the window keeps running meanwhile, the terminal just waits."""
        return work()

    def finish(self, game: HexGame, human: int, can_undo: bool):
        """After the game: returns 'undo', 'new', or None to stop."""
        text = input(f"{'undo, ' if can_undo else ''}new, or Enter to quit: ").strip().lower()
        return text if text == "new" or (text == "undo" and can_undo) else None


def open_window(cfg, opponent: str, scores: bool | None):
    """The pygame window, or None if there is no pygame or no screen."""
    try:
        from .gui import Window
        return Window(cfg, f"Hex against {opponent}", opponent, scores)
    except Exception as error:  # ImportError, or pygame.error without a display
        print(f"no window ({error}): playing in the terminal")
        return None


def main(description: str = ""):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("opponent", nargs="?", default="bridge", help="random, path, bridge, or a network file")
    parser.add_argument("--blue", action="store_true", help="you play blue and move second")
    parser.add_argument("--text", action="store_true", help="play in the terminal instead of a window")
    parser.add_argument("--size", type=int, default=5, help="board size against a bot (a network knows its own)")
    parser.add_argument("--scores", action="store_true",
                        help="against a network: show its score for every empty cell from the start (key S)")
    args = parser.parse_args()

    cfg = board_of([args.opponent], args.size)
    opponent = make_agent(args.opponent, cfg)
    n = cfg.size
    has_scores = args.scores if isinstance(opponent, NetAgent) else None  # a bot has no scores to show
    ui = (None if args.text else open_window(cfg, args.opponent, has_scores)) or Terminal(cfg, args.scores)
    game = human = history = None  # one game; set by `new_game`

    def new_game():
        nonlocal game, human, history
        game = HexGame(cfg)
        human = BLUE if args.blue else RED
        history = []  # the game before each of your moves, for `undo`

    new_game()
    while True:
        if game.done:
            ui.say("you win!" if game.winner == human else f"{args.opponent} wins")
            ui.show(game, human)
            answer = ui.finish(game, human, bool(history))
            if answer == "undo":  # take the last move back, also after a lost game
                game = history.pop()
                ui.say("your last move is taken back")
            elif answer == "new":
                new_game()
            else:
                break
        elif game.player == human:
            ui.show(game, human)
            answer = ui.ask(game, human, bool(history), scores_for(opponent, game))
            if answer == "new":
                new_game()
            elif answer == "undo" and history:
                game = history.pop()
                ui.say("your last move is taken back")
            elif answer not in game.legal_moves():
                ui.say("not an empty cell" + (" (or undo)" if history else ""))
            else:
                history.append(copy.deepcopy(game))
                ui.say(f"you play {cell_name(answer, n)}")
                game.step(answer)
        else:
            ui.show(game, human)
            cell = ui.wait(lambda: int(opponent.act(observation(game))[0]))
            if game.player == BLUE:  # the agent answered in its own view: swap rows and columns
                cell = cell % n * n + cell // n
            ui.say(f"{args.opponent} plays {cell_name(cell, n)}")
            game.step(cell)
