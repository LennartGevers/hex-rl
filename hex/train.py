"""Train a network to play Hex by letting it play against itself.

    python train.py                           # 5 x 5 board, on the CPU
    python train.py --size 7 --iters 5000     # a larger board needs many more games
    python train.py --device cuda             # on a GPU

The network (net.py) only answers one question: "here is a board, how will
the game end for the player to move?" One iteration of the training:

  1. The network plays both colours of 256 games at the same time. To choose
     a move it tries every empty cell: it looks at the board after that move
     and asks itself how good that board is for the opponent, who moves
     next. It plays the move that leaves the opponent worst off. One move in
     ten is a random one instead, so that it keeps seeing new positions.
  2. Every position that came up gets the result of its game: +1 if the
     player to move there won in the end, -1 if that player lost.
  3. Gradient steps move the network's predictions for these positions
     towards these results (the loss in `main`). Playing is the expensive
     part, so the positions are used for 16 steps before new games are played.

Every 100 iterations the network plays 400 games against each of the three
bots, without random moves, and is saved.
"""

import argparse
import time

import torch

from hexlib import BOTS, HexConfig, NetAgent, VecHex, save_network, win_rate
from net import Net

GAMES = 256  # games per iteration, all played at the same time (a GPU handles 2048 in about the same time)
OPENING = 2  # random stones on the board before the network starts to play
RANDOM_MOVES = 0.1  # share of the moves in training that are random
STEPS = 16  # gradient steps on the positions of one iteration
EVAL_EVERY = 100  # iterations between two tests against the bots


def look_ahead(model, board):
    """Try every move. `board` is [B, n, n], seen by the player to move ("me"). Returns

      values [B, n * n]     for every cell: the predicted result for me if I put my stone there
      after  [B, n * n, n, n]  for every cell: the board after that move, as the opponent sees it

    Occupied cells get an entry too, which means nothing: the caller has to leave them out.
    """
    B, n, _ = board.shape
    cell = torch.eye(n * n, dtype=torch.bool, device=board.device)  # row a marks cell a
    after = torch.where(cell, 1, board.flatten(1)[:, None, :])  # [B, n * n, n * n]: row a = the board with my stone on a
    # The opponent moves next. In their view the colours are exchanged (-), and rows and columns
    # are exchanged too (transpose), because the player to move always connects top and bottom.
    after = -after.view(B, n * n, n, n).transpose(2, 3)
    values = -model(after.flatten(0, 1)).view(B, n * n)  # what is good for the opponent is bad for me
    return values, after


class Player(torch.nn.Module):
    """The network together with `look_ahead`: a board in, one score per cell out.

    This is what plays a game. play.py, tournament.py and the saved file use it.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, board):
        return look_ahead(self.model, board)[0]


def play_games(env: VecHex, model, opening: int):
    """Let `model` play every game in `env` against itself, from the first move to the last.

    Returns three things. The first two have one entry per move, over all games:
      positions  [moves, n, n]: the board after the move, as the player who moves NEXT sees it
      results    [moves]: +1 if that next player won the game in the end, -1 if not
    The third is the mean number of moves per game.
    """
    env.reset()
    for _ in range(opening):  # a few random stones first, so that the games differ from the start
        env.step(env.random_moves(), absolute=True)

    positions, movers = [], []
    while not env.done.all():
        live = (~env.done).nonzero().squeeze(1)  # the numbers of the games that are still running
        obs = env.observe()[live]  # their boards, as the player to move sees them
        with torch.no_grad():  # we only choose moves here, nothing is learned yet
            values, after = look_ahead(model, obs.board)
        best = values.masked_fill(~obs.legal(), float("-inf")).argmax(1)  # the empty cell with the best value
        anything = torch.multinomial(obs.legal().float(), 1).squeeze(1)  # a random empty cell
        explore = torch.rand(len(live), device=env.device) < RANDOM_MOVES
        action = torch.where(explore, anything, best)  # one cell per running game

        positions.append(after[torch.arange(len(live)), action])  # the board the opponent faces now
        movers.append((live, env.player[live]))  # which games, and which colour just moved in each

        moves = torch.zeros(env.n_envs, dtype=torch.long, device=env.device)  # one entry per game;
        moves[live] = action  # finished games ignore theirs
        env.step(moves)

    # a position belongs to the player who moves next: that player has lost if the mover has won
    results = [torch.where(env.winner[games] == colour, -1.0, 1.0) for games, colour in movers]
    return torch.cat(positions), torch.cat(results), env.n_moves.float().mean().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=5, help="the board has size x size cells")
    parser.add_argument("--iters", type=int, default=1000, help="number of iterations (games, then gradient steps)")
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu", help="cuda if you have a GPU")
    parser.add_argument("--out", default="runs/net.pt", help="where the network is saved")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    cfg = HexConfig(size=args.size)
    model = Net(cfg.size).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    env = VecHex(cfg, GAMES, args.device, seed=args.seed)  # GAMES boards that are played in step

    start = time.time()
    for it in range(1, args.iters + 1):
        model.train()
        positions, results, length = play_games(env, model, OPENING)

        # The loss. Take one position and the results X_1, ..., X_N of all games that went through
        # it. The number c with the smallest sum of (X_i - c)^2 is the mean of the X_i, and with
        # results +1 and -1 that mean is 2p - 1, where p is the share of games won. So minimising
        # the squared error makes model(position) the win probability of the player to move
        # (written on the scale -1 ... +1), for the way the games are played at the moment.
        for _ in range(STEPS):
            predictions = model(positions)
            loss = ((predictions - results) ** 2).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if it % EVAL_EVERY == 0 or it == args.iters:
            model.eval()
            me = NetAgent(Player(model))  # plays the empty cell with the best value, no random moves
            wins = {name: win_rate(cfg, me, BOTS[name](), 400, args.device, seed=it)
                    for name in ["random", "path", "bridge"]}
            print(f"iter {it:5d}  {time.time() - start:5.0f}s  moves per game {length:4.1f}  loss {loss.item():.3f}  "
                  + "wins vs " + "  ".join(f"{name} {100 * share:4.1f}%" for name, share in wins.items()), flush=True)
            save_network(args.out, Player(model), cfg)
    print(f"saved {args.out}  ->  python tournament.py {args.out} bridge path random")
    print(f"{' ' * len(args.out)}            python play.py {args.out}")


if __name__ == "__main__":
    main()
