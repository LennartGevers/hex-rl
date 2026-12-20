"""Checks that the machinery works on your computer. Run with:  python -m pytest"""

import random

import pytest
import torch

from hexlib import BLUE, BOTS, RED, HexConfig, HexGame, Obs, VecHex, play, summarize
from hexlib.game import EMPTY, cell_name, parse_cell
from hexlib.vec_game import FAR, label_groups, mirror

SIZES = [2, 3, 5, 7, 11]


def view(game: HexGame) -> list[list[int]]:
    """The board as the player to move must see it, computed the slow and obvious way."""
    n = game.cfg.size
    me = game.player
    out = [[0] * n for _ in range(n)]
    for r in range(n):
        for c in range(n):
            stone = game.board[r][c] if me == RED else game.board[c][r]  # BLUE: rows <-> columns
            out[r][c] = 0 if stone == EMPTY else 1 if stone == me else -1
    return out


def test_cell_names():
    assert cell_name(12, 7) == "f2" and parse_cell("F2", 7) == 12
    assert parse_cell("h1", 7) is None and parse_cell("a0", 7) is None and parse_cell("x", 7) is None


def test_a_hand_played_game():
    g = HexGame(HexConfig(3))
    for cell in ["b2", "a2", "b1", "b3", "c3"]:  # red: b1-b2 is connected to the top, blue blocks b3
        assert not g.done
        g.step(parse_cell(cell, 3))
    assert not g.done and g.player == BLUE and len(g.legal_moves()) == 4
    g.step(parse_cell("a3", 3))  # blue: a2-a3 touches the left edge only
    assert not g.done
    g.step(parse_cell("c2", 3))  # red: b1-b2-c2-c3 runs from top to bottom
    assert g.done and g.winner == RED and g.connects(RED) and not g.connects(BLUE)


def test_vectorised_game_matches_reference():
    """Random play: the tensor version must agree with the plain one at every move."""
    rng = random.Random(0)
    for n in SIZES:
        cfg = HexConfig(n)
        B = 64
        vec = VecHex(cfg, B, seed=1)
        games = [HexGame(cfg) for _ in range(B)]
        for _ in range(n * n + 1):
            if vec.done.all():
                break
            obs = vec.observe()
            moves = torch.zeros(B, dtype=torch.long)
            for b, g in enumerate(games):
                assert g.done == bool(vec.done[b])
                assert vec.board[b].view(n, n).tolist() == [
                    [0 if s == EMPTY else 1 if s == RED else -1 for s in row] for row in g.board]
                if g.done:
                    assert vec.winner[b] == g.winner
                    continue
                assert vec.player[b] == g.player
                assert obs.board[b].tolist() == view(g)
                assert obs.legal()[b].sum() == len(g.legal_moves())
                cell = rng.choice(g.legal_moves())  # absolute
                # the agent's answer is a cell of its own view: BLUE swaps rows and columns
                moves[b] = cell if g.player == RED else cell % n * n + cell // n
                assert vec.absolute(moves)[b] == cell
                g.step(cell)
            vec.step(moves)
        assert all(g.done for g in games) and vec.done.all()
        assert vec.winner.tolist() == [g.winner for g in games]
        assert (vec.n_moves == torch.tensor([len(g.moves) for g in games])).all()
        # the incremental chain numbers describe the same chains as labelling from scratch
        a, b = vec.group, label_groups(vec.board, vec.geo)
        assert ((a[:, :, None] == a[:, None, :]) == (b[:, :, None] == b[:, None, :])).all()


def test_no_draws_and_illegal_moves():
    cfg = HexConfig(4)
    env = VecHex(cfg, 500, seed=0)
    for _ in range(16):
        env.step(env.random_moves(), absolute=True)
    assert env.done.all()  # a full board always has a winner, usually long before
    assert 0.3 < (env.winner == RED).float().mean() < 0.8
    env.reset()
    env.step(torch.zeros(500, dtype=torch.long))
    try:
        env.step(torch.zeros(500, dtype=torch.long))  # both players have a1 = cell 0 in their view
    except ValueError:
        pass
    else:
        raise AssertionError("an occupied cell was accepted")
    env.reset(torch.arange(10))
    assert (env.n_moves[:10] == 0).all() and (env.n_moves[10:] == 1).all()


def brute_force_distance(board: list[list[int]]) -> int:
    """Fewest additional +1 stones for a top-bottom chain (Dijkstra, plain Python)."""
    n = len(board)
    cost = lambda r, c: {1: 0, 0: 1, -1: FAR}[board[r][c]]  # noqa: E731
    dist = {(0, c): cost(0, c) for c in range(n)}
    todo = set(dist)
    while todo:
        cell = min(todo, key=dist.get)
        todo.remove(cell)
        for dr, dc in [(-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0)]:
            r, c = cell[0] + dr, cell[1] + dc
            if 0 <= r < n and 0 <= c < n and dist[cell] + cost(r, c) < dist.get((r, c), FAR):
                dist[(r, c)] = dist[cell] + cost(r, c)
                todo.add((r, c))
    return min(min(dist.get((n - 1, c), FAR) for c in range(n)), FAR)


def test_path_lengths():
    for n in [3, 5, 7]:
        cfg = HexConfig(n)
        env = VecHex(cfg, 40, seed=n)
        for step in range(n * n):
            obs = env.observe()
            live = (~env.done).nonzero().squeeze(1)
            if step % 3 == 0:
                through = obs.path_lengths()
                for b in live.tolist()[:10]:
                    assert through[b].min() == brute_force_distance(obs.board[b].tolist())
                # bridges can only shorten paths; without stones the first row is one away
                assert (obs.path_lengths(bridges=True) <= through).all()
            env.step(env.random_moves(), absolute=True)
    empty = Obs(cfg, torch.zeros(1, 7, 7, dtype=torch.int8))
    assert empty.path_lengths().unique().tolist() == [7]
    assert empty.path_lengths(bridges=True).min() == 3  # rows 2, 4, 6: bridges all the way down
    # a wall of the opponent: no path at all
    empty.board[0, 3] = -1
    assert (empty.path_lengths() == FAR).all()


def test_bridges():
    cfg = HexConfig(5)
    board = torch.zeros(1, 5, 5, dtype=torch.int8)
    c = lambda name: divmod(parse_cell(name, 5), 5)  # noqa: E731
    board[0][c("c2")] = 1
    board[0][c("b4")] = 1  # c2 and b4 form a bridge over b3 and c3
    obs = Obs(cfg, board)
    make, save = obs.bridges()
    assert not save.any()
    assert make[0, parse_cell("d3", 5)] and make[0, parse_cell("a3", 5)]  # bridges to c2 / to b4
    assert not make[0, parse_cell("b3", 5)]  # a plain neighbour of both
    board[0][c("b3")] = -1  # the opponent steps in ...
    make, save = Obs(cfg, board).bridges()
    assert save.nonzero().tolist() == [[0, parse_cell("c3", 5)]]  # ... c3 keeps the stones together
    # the opponent's view of the same thing
    theirs = Obs(cfg, board).swapped()
    assert not theirs.bridges()[1].any() and (theirs.swapped().board == board).all()
    assert mirror(mirror(torch.arange(25), 5), 5).tolist() == list(range(25))


def test_bots_run():
    for n in [3, 7, 11]:
        cfg = HexConfig(n)
        env = VecHex(cfg, 5, seed=0)
        for _ in range(4):
            env.step(env.random_moves(), absolute=True)
        obs = env.observe()
        agents = [make() for make in BOTS.values()]
        for agent in agents:
            moves = agent.act(obs)
            assert obs.legal().gather(1, moves[:, None]).all(), agent.name
        ctrl, winner = play(cfg, agents, 20, seed=0)
        stats, _ = summarize(ctrl, winner, len(agents))
        assert abs(sum(s["win"] * s["games"] for s in stats) - len(winner)) < 1e-3


def test_matches_are_paired():
    """Every opening is played twice with the colours exchanged."""
    cfg = HexConfig(5)
    agents = [BOTS["random"](), BOTS["random"](), BOTS["path"]()]
    ctrl, winner = play(cfg, agents, 100, seed=0)
    assert len(winner) == 3 * 100  # three pairings
    half = len(winner) // 2
    assert (ctrl[:half] == ctrl[half:].flip(1)).all()
    for k in range(3):
        assert (ctrl[:, RED] == k).sum() == (ctrl[:, BLUE] == k).sum() == 100


def test_bot_ranking_is_sane():
    cfg = HexConfig(7)
    names = ["random", "path", "bridge"]
    stats, pair = summarize(*play(cfg, [BOTS[b]() for b in names], 200, seed=0), 3)
    assert stats[0]["win"] < 0.05  # random loses practically always
    assert pair[2][1] > 0.5  # knowing about bridges helps


def test_a_game_is_shown_to_an_agent_from_the_view_of_the_player_to_move():
    from hexlib.cli_play import observation
    game = HexGame(HexConfig(4))
    for cell in ["b3", "c1", "d2"]:
        game.step(parse_cell(cell, 4))
        assert observation(game).board[0].tolist() == view(game)
    assert "last move d2" in game.draw()


def test_winning_chain_for_the_window():
    from hexlib.gui import winning_chain
    game = HexGame(HexConfig(3))
    for cell in ["b2", "a2", "b1", "b3", "c3", "a3", "c2"]:  # the hand-played game from above
        game.step(parse_cell(cell, 3))
    assert game.winner == RED
    chain = winning_chain(game)  # from the bottom edge back to the top edge
    assert [cell_name(c, 3) for c in chain] == ["c3", "c2", "b2", "b1"]


def test_window_can_be_resized_and_still_finds_every_cell(monkeypatch):
    pygame = pytest.importorskip("pygame")
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")  # draws into memory: no screen needed
    from hexlib.gui import Window
    window = Window(HexConfig(5), opponent="opponents/strong5.pt")
    assert window.opponent == "opponents/strong5"
    game, radii = HexGame(HexConfig(5)), []
    for size in [(500, 400), (1080, 740), (2400, 1300)]:
        pygame.display.set_mode(size, pygame.RESIZABLE)  # what dragging the border of the window does
        window.show(game, RED)
        assert window.size == size  # drawn again for the new size
        radii.append(window.R)
        for cell in range(25):
            assert window.cell_at(window.centre(*window.drawn(cell))) == cell
        x, y = window.centre(0, 0)  # a1 is the left corner
        assert window.cell_at((x - window.R - 3, y)) is None
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=window.centre(1, 2), button=1))
        assert window.ask(game, RED, can_undo=False) == parse_cell("c2", 5)
    assert radii[0] < radii[1] < radii[2]  # the board grows with the window

    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_u, mod=0))  # no move to take back: ignored
    pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=window.buttons["new"].center, button=1))
    assert window.ask(game, RED, can_undo=False) == "new"
    assert window.wait(lambda: 42) == 42  # the opponent thinks in the background
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_n, mod=0))
    assert window.finish(game, RED) == "new"  # N: another game
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_u, mod=0))
    assert window.finish(game, RED, can_undo=True) == "undo"  # a lost game can be taken back too
    pygame.quit()


def test_window_shows_the_scores_of_a_network(monkeypatch):
    pygame = pytest.importorskip("pygame")
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    from hexlib.gui import Window, score_texts
    assert score_texts([0.5, -0.004, 12.0], [0, 1]) == {0: "0.50", 1: "0.00"}  # no "-0.00"
    assert score_texts([0.5, -0.004, 12.0], [0, 2]) == {0: "0.5", 2: "12.0"}  # large scores: fewer decimals
    game = HexGame(HexConfig(3))
    game.step(parse_cell("b2", 3))
    scores = [0.1 * cell for cell in range(9)]  # the highest score is on c3, the last cell

    window = Window(HexConfig(3), opponent="bridge")  # a bot: no scores, no button
    window.show(game, BLUE)
    assert "scores" not in window.buttons

    window = Window(HexConfig(3), opponent="runs/net.pt", scores=False)
    press = lambda key: pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key, mod=0))  # noqa: E731
    press(pygame.K_n)
    assert window.ask(game, BLUE, False, scores) == "new" and window.shown_scores()[0] == {}  # switched off
    press(pygame.K_s)  # S switches the numbers on, and `ask` goes on waiting
    press(pygame.K_n)
    assert window.ask(game, BLUE, False, scores) == "new"
    texts, best, low, spread = window.shown_scores()
    assert best == 8 and texts[8] == "0.80" and 4 not in texts and len(texts) == 8  # empty cells only
    pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=window.buttons["scores"].center, button=1))
    press(pygame.K_n)
    assert window.ask(game, BLUE, False, scores) == "new" and not window.show_scores  # the button switches too
    window.show(game, RED)  # while the opponent thinks there is nothing to show
    assert window.scores is None
