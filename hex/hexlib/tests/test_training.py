"""The parts you work on (net.py, train.py) together with the machinery."""

from pathlib import Path

import torch

from hexlib import BOTS, HexConfig, NetAgent, VecHex, load_network, make_agent, play, save_network, summarize
from hexlib.cli_play import observation
from hexlib.game import HexGame, parse_cell
from net import Net
from train import Player, look_ahead, play_games

OPPONENTS = Path(__file__).parents[2] / "opponents"


def test_the_network_gives_one_value_per_board():
    for n in [3, 5, 9]:
        obs = VecHex(HexConfig(n), 4, seed=0).observe()
        values = Net(n)(obs.board)
        assert values.shape == (4,) and torch.isfinite(values).all()


def test_look_ahead_shows_the_board_after_each_move_as_the_opponent_sees_it():
    game = HexGame(HexConfig(3))
    for cell in ["b2", "a1"]:
        game.step(parse_cell(cell, 3))
    board = observation(game).board  # red to move
    count_my_stones = lambda boards: (boards > 0).flatten(1).sum(1).float()  # noqa: E731  a "network" for the test
    values, after = look_ahead(count_my_stones, board)
    assert values.shape == (1, 9) and after.shape == (1, 9, 3, 3)
    for cell in game.legal_moves():
        played = HexGame(HexConfig(3))
        for move in game.moves + [cell]:
            played.step(move)
        assert (after[0, cell] == observation(played).board[0]).all()  # blue to move, in blue's view
        assert values[0, cell] == -1  # blue sees one stone of its own


def test_self_play_returns_one_position_and_one_result_per_move():
    cfg = HexConfig(4)
    env = VecHex(cfg, 16, seed=0)
    positions, results, length = play_games(env, Net(4), opening=2)
    assert env.done.all()
    moves = int(env.n_moves.sum()) - 2 * 16  # the opening stones were not chosen by the network
    assert positions.shape == (moves, 4, 4) and results.shape == (moves,)
    assert set(results.tolist()) == {1.0, -1.0}
    stones = (positions != 0).flatten(1).sum(1)
    assert stones.min() == 3 and stones.max() == env.n_moves.max()  # from the first move to the final board


def test_a_few_gradient_steps_run():
    torch.manual_seed(0)
    model, env = Net(3), VecHex(HexConfig(3), 32, seed=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(30):
        positions, results, _ = play_games(env, model, opening=0)
        loss = ((model(positions) - results) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]  # the predictions get closer to the results


def test_a_saved_network_plays_like_the_one_in_memory(tmp_path):
    cfg = HexConfig(5)
    player = Player(Net(5))
    save_network(tmp_path / "net.pt", player, cfg)
    loaded, trained_for = load_network(tmp_path / "net.pt")
    assert trained_for == cfg
    env = VecHex(cfg, 64, seed=1)
    for _ in range(6):
        env.step(env.random_moves(), absolute=True)
    obs = env.observe()
    assert (NetAgent(player).act(obs) == NetAgent(loaded).act(obs)).all()
    assert (NetAgent(loaded).act(obs[:1]) == NetAgent(player).act(obs[:1])).all()  # a single game works too


def test_the_scores_in_the_window_belong_to_the_cells_of_the_real_board():
    from hexlib.cli_play import scores_for
    torch.manual_seed(0)
    agent = NetAgent(Player(Net(4)))
    assert scores_for(BOTS["bridge"](), HexGame(HexConfig(4))) is None  # a bot has no scores
    game = HexGame(HexConfig(4))
    for cell in ["b2", "c3", "d1"]:  # after one and after three moves blue is to move: its view is turned
        game.step(parse_cell(cell, 4))
        scores = scores_for(agent, game)
        best = max(game.legal_moves(), key=lambda c: scores[c])
        move = int(agent.act(observation(game))[0])
        if game.player == 1:  # blue: back to the real board, as play.py does
            move = move % 4 * 4 + move // 4
        assert best == move  # the cell with the highest number is the one the network plays


def test_the_opponents_play_legal_games_on_their_boards():
    for n in [5, 7, 9]:
        cfg = HexConfig(n)
        names = [str(OPPONENTS / f"{level}{n}.pt") for level in ("medium", "strong")]
        agents = [make_agent(name, cfg) for name in names] + [BOTS["bridge"]()]
        stats, pair = summarize(*play(cfg, agents, 20, seed=0), 3)
        assert pair[1][2] > 0.5, f"strong{n} should beat the bridge bot"
