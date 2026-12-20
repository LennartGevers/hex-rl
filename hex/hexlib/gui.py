"""A window for playing Hex with the mouse (needs pygame: `pip install pygame`).

The board is drawn as a diamond of hexagons: a1 is the left corner, the row
"1" runs up to the top corner and the column "a" down to the bottom corner.
Red has to join the two red borders, blue the two blue ones. The borders of
the player to move are bright.

The window can be resized and the board always fills the free room. Keys:
U undo, N new game, F11 full screen, Esc quit (in full screen: back to the
window). Against a network, S shows its score for every empty cell: the
number the network gives a stone of yours there (the cell with the highest
score is the one it would play). Ctrl + and Ctrl - (or Ctrl and the mouse wheel) make text and
buttons larger or smaller, Ctrl 0 sets them back.

All sizes below are written in layout units and multiplied by `self.scale`,
the number of screen pixels per unit (2 on a high-resolution screen).
"""

from __future__ import annotations

import math
import re
import subprocess
import threading
from pathlib import Path

from .game import BLUE, EMPTY, NEIGHBOURS, RED, HexConfig, HexGame

WINDOW, PANEL, RAISED, EDGE = (24, 26, 30), (30, 33, 38), (45, 49, 57), (60, 65, 75)
CELL, TEXT, MUTED, WHITE = (52, 57, 66), (232, 234, 237), (142, 149, 160), (255, 255, 255)
INK = {RED: (229, 72, 77), BLUE: (59, 130, 246)}
AMBER = (245, 190, 60)  # the network's scores
NAME = {RED: "red", BLUE: "blue"}
# the six sides of a hexagon, counter-clockwise from the right: which neighbour (row, column) is behind it
SIDES = [(0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1), (1, 0)]
BUTTONS = [("scores", "Scores", "S"), ("undo", "Undo", "U"), ("new", "New game", "N")]  # "scores" only switches
# the numbers on and off; `ask` returns "undo", "new" or a cell
FONTS = "adwaitasans,inter,segoeui,helveticaneue,cantarell,notosans,dejavusans,liberationsans,arial"


def blend(a, b, t: float):
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


DIM = {who: blend(INK[who], WINDOW, 0.62) for who in INK}  # the borders of the player who waits


def winning_chain(game: HexGame) -> list[int]:
    """A shortest chain of the winner's stones from one of their edges to the other."""
    n, who = game.cfg.size, game.winner

    def mine(r, c):
        return 0 <= r < n and 0 <= c < n and game.board[r][c] == who

    start = [(0, i) if who == RED else (i, 0) for i in range(n)]
    came_from = {cell: None for cell in start if mine(*cell)}
    todo = list(came_from)
    while todo:
        cell = todo.pop(0)
        if cell[who] == n - 1:  # RED: last row, BLUE: last column
            chain = []
            while cell is not None:
                chain.append(cell[0] * n + cell[1])
                cell = came_from[cell]
            return chain
        for dr, dc in NEIGHBOURS:
            nxt = (cell[0] + dr, cell[1] + dc)
            if mine(*nxt) and nxt not in came_from:
                came_from[nxt] = cell
                todo.append(nxt)
    return []


def score_texts(scores: list[float], cells: list[int]) -> dict[int, str]:
    """The scores of `cells` as short texts, all with the same number of decimals."""
    top = max((abs(scores[cell]) for cell in cells), default=0.0)
    digits = 2 if top < 10 else 1 if top < 100 else 0
    return {cell: f"{round(scores[cell], digits) + 0.0:.{digits}f}" for cell in cells}


def short_name(opponent: str) -> str:
    """'opponents/strong7.pt' -> 'opponents/strong7': a name that fits into the window."""
    path = Path(opponent)
    return "/".join(path.with_suffix("").parts[-2:]) if path.suffix == ".pt" else opponent


def screen_scale(driver: str) -> float:
    """Screen pixels per layout unit. Linux tells X programs through `Xft.dpi` (96 is a normal screen)
    how much larger they have to draw; everywhere else the system enlarges the window itself."""
    if driver == "x11":
        try:
            settings = subprocess.run(["xrdb", "-query"], capture_output=True, text=True, timeout=2).stdout
            dpi = re.search(r"Xft\.dpi:\s*(\d+)", settings)
            if dpi:
                return min(4.0, max(1.0, int(dpi.group(1)) / 96))
        except (OSError, subprocess.SubprocessError):
            pass
    return 1.0


class Window:
    """Shows a `HexGame` and waits for clicks."""

    def __init__(self, cfg: HexConfig, title: str = "Hex", opponent: str = "opponent", scores: bool | None = None):
        """scores: None if the opponent has no scores (a bot), else whether they are shown from the start."""
        import pygame  # only needed here, so that everything else works without it
        import pygame.gfxdraw
        self.pg, self.gfx = pygame, pygame.gfxdraw
        pygame.init()
        self.n, self.opponent = cfg.size, short_name(opponent)
        self.scale = self.normal_scale = screen_scale(pygame.display.get_driver())
        width, height = 1080 * self.scale, 740 * self.scale
        for w, h in pygame.display.get_desktop_sizes():  # not larger than any of the screens
            if w > 0 and h > 0:
                width, height = min(width, 0.85 * w), min(height, 0.85 * h)
        pygame.display.set_icon(self.icon())
        pygame.display.set_caption(title)
        pygame.display.set_mode((int(width), int(height)), pygame.RESIZABLE)
        self.keys = {pygame.key.key_code(letter): name for name, _, letter in BUTTONS}
        self.clock = pygame.time.Clock()
        self.fonts = {}  # size in pixels -> font
        self.windowed = None  # in full screen: the size of the window to go back to
        self.game, self.human = HexGame(cfg), RED
        self.mode = "move"  # "move": your turn, "wait": the opponent thinks, "over": the game has ended
        self.allowed: set[str] = set()  # the buttons that work right now
        self.buttons = {}  # name -> rectangle, filled while drawing
        self.hover = None  # the cell (a number) or the button (a name) under the mouse
        self.lines: list[str] = []  # the messages so far
        self.can_score, self.show_scores = scores is not None, bool(scores)
        self.scores: list[float] | None = None  # the network's score for every cell, while it is your move
        self.draw()

    # --- geometry

    def drawn(self, cell: int) -> tuple[int, int]:
        return divmod(cell, self.n)  # (row, column)

    def name(self, cell: int) -> str:
        r, c = self.drawn(cell)
        return f"{chr(ord('a') + c)}{r + 1}"

    def place_board(self, area) -> None:
        """Choose the largest hexagons that fit into `area`, with the board in its middle."""
        n, room = self.n, 24 * self.scale
        # the board is 3n - 1 corner radii wide and sqrt(3) n high; the rest is room for borders and names
        R = min((area.w - room) / (3 * n + 1.2), (area.h - room) / (math.sqrt(3) * n + 0.8))
        self.R = max(6, int(R) // 2 * 2)  # an even number of pixels: all corners then lie on whole pixels
        self.half = round(math.sqrt(3) / 2 * self.R)  # half the height of a hexagon
        self.left, self.middle = area.centerx - 3 * self.R // 2 * (n - 1), area.centery

    def centre(self, r: int, c: int) -> tuple[int, int]:
        """Middle of a hexagon: one column further is up and to the right, one row further down and to the right."""
        return self.left + 3 * self.R // 2 * (r + c), self.middle + self.half * (r - c)

    def hexagon(self, x: int, y: int, radius: int) -> list[tuple[int, int]]:
        """The six corners, counter-clockwise from the right one."""
        a, b = round(radius / 2), round(radius * math.sqrt(3) / 2) if radius != self.R else self.half
        return [(x + radius, y), (x + a, y - b), (x - a, y - b), (x - radius, y), (x - a, y + b), (x + a, y + b)]

    def cell_at(self, pos) -> int | None:
        """The cell under the mouse."""
        for cell in range(self.n * self.n):
            x, y = self.centre(*self.drawn(cell))
            dx, dy = abs(pos[0] - x), abs(pos[1] - y)
            if dy <= self.half and self.half * dx + self.R / 2 * dy <= self.half * self.R:
                return cell
        return None

    def under(self, pos):
        """What a click at `pos` would choose: the name of a button, a cell, or None."""
        for name, rect in self.buttons.items():
            if name in self.allowed and rect.collidepoint(pos):
                return name
        return self.cell_at(pos) if self.mode == "move" else None

    # --- drawing tools: smooth edges, whole pixels

    def polygon(self, colour, points, surface=None) -> None:
        surface = surface or self.screen
        self.gfx.filled_polygon(surface, points, colour)
        self.gfx.aapolygon(surface, points, colour)

    def disc(self, colour, x: int, y: int, radius: int) -> None:
        self.gfx.filled_circle(self.screen, x, y, radius, colour)
        self.gfx.aacircle(self.screen, x, y, radius, colour)

    def box(self, rect, colour, radius: float, outline=None) -> None:
        """A rectangle with round corners, with a line of one unit around it if `outline` is given."""
        if outline:
            line = max(1, round(self.scale))
            self.box(rect, outline, radius)
            rect, radius = rect.inflate(-2 * line, -2 * line), radius - line
        r = max(0, min(round(radius), rect.w // 2, rect.h // 2))
        for x in (rect.left + r, rect.right - 1 - r):
            for y in (rect.top + r, rect.bottom - 1 - r):
                self.disc(colour, x, y, r)
        self.pg.draw.rect(self.screen, colour, rect.inflate(-2 * r, 0))
        self.pg.draw.rect(self.screen, colour, rect.inflate(0, -2 * r))

    def font(self, size: float):
        size = max(8, round(size))
        if size not in self.fonts:
            if len(self.fonts) > 60:  # the size of the cell names changes with the window
                self.fonts.clear()
            self.fonts[size] = self.pg.font.SysFont(FONTS, size)
        return self.fonts[size]

    def write(self, text: str, size: float, colour, anchor: str, where, width: float | None = None):
        """Draw `text` with its `anchor` ("midleft", "center", ...) at `where`; longer than `width` is cut."""
        font = self.font(size)
        if width is not None and font.size(text)[0] > width:
            while text and font.size(text + "…")[0] > width:
                text = text[:-1]
            text = text + "…" if text else ""
        image = font.render(text, True, colour)
        rect = image.get_rect(**{anchor: (round(where[0]), round(where[1]))})
        self.screen.blit(image, rect)
        return rect

    def icon(self):
        image = self.pg.Surface((64, 64), self.pg.SRCALPHA)
        for colour, radius in [(INK[RED], 31), (WINDOW, 19), (INK[BLUE], 12)]:
            self.polygon(colour, [(32 + round(radius * math.cos(math.radians(60 * k))),
                                   32 - round(radius * math.sin(math.radians(60 * k)))) for k in range(6)], image)
        return image

    # --- drawing

    def draw(self) -> None:
        pg, u = self.pg, self.scale
        screen = self.screen = pg.display.get_surface()
        W, H = self.size = screen.get_size()
        head, foot = round(56 * u), round(34 * u)
        side = round(280 * u) if W >= 860 * u and W >= 1.1 * H else 0  # no list of moves in a narrow or tall window
        screen.fill(WINDOW)
        self.draw_board(pg.Rect(0, head, W - side, H - head - foot))
        self.draw_footer(pg.Rect(0, H - foot, W - side, foot))
        if side:
            self.draw_side(pg.Rect(W - side, head, side, H - head))
        self.draw_header(pg.Rect(0, 0, W, head))
        pg.display.flip()
        self.dirty = False

    def draw_board(self, area) -> None:
        self.place_board(area)
        n, R, game = self.n, self.R, self.game
        active = game.winner if game.done else game.player
        by_row, by_column = RED, BLUE  # who owns which borders
        thick, gap = max(3, round(0.2 * R)), max(2, round(0.06 * R))

        for r in range(n):  # the borders: a strip along every side of a hexagon that has no neighbour
            for c in range(n):
                inner, outer = self.hexagon(*self.centre(r, c), R), self.hexagon(*self.centre(r, c), R + thick)
                for k, (dr, dc) in enumerate(SIDES):
                    if 0 <= r + dr < n and 0 <= c + dc < n:
                        continue
                    owner = by_row if not 0 <= r + dr < n else by_column
                    j = (k + 1) % 6
                    self.polygon(INK[owner] if owner == active else DIM[owner],
                                 [inner[k], inner[j], outer[j], outer[k]])

        chain = winning_chain(game) if game.done else []
        last = game.moves[-1] if game.moves else None
        texts, best, low, spread = self.shown_scores()
        for cell in range(n * n):
            x, y = self.centre(*self.drawn(cell))
            stone = game.board[cell // n][cell % n]
            fill = CELL if stone == EMPTY else INK[stone]
            if cell in texts:  # the higher the score, the more amber
                fill = blend(CELL, AMBER, 0.3 * (self.scores[cell] - low) / spread)
            if stone == EMPTY and cell == self.hover and self.mode == "move":
                fill = blend(fill, INK[self.human], 0.45)
            if cell == best:  # a ring around the cell the network would play
                self.polygon(AMBER, self.hexagon(x, y, R - gap))
                self.polygon(fill, self.hexagon(x, y, R - gap - max(2, round(0.08 * R))))
            else:
                self.polygon(fill, self.hexagon(x, y, R - gap))
            if cell in texts:
                self.write(texts[cell], max(8, 0.4 * R), WHITE if cell == best else blend(TEXT, CELL, 0.25),
                           "center", (x, y))
            if cell in chain:  # the chain that won
                self.polygon(blend(INK[stone], WHITE, 0.55), self.hexagon(x, y, round(0.32 * R)))
            elif cell == last:
                self.disc(WHITE, x, y, max(2, round(0.16 * R)))

        size = max(11 * self.scale, 0.42 * R)  # cell names: letters and numbers outside all four borders
        for i in range(n):
            letter, number = chr(ord("a") + i), str(i + 1)
            for text, (r, c), angle in [(letter, (0, i), 150), (number, (i, 0), 210),
                                        (letter, (n - 1, i), 330), (number, (i, n - 1), 30)]:
                x, y = self.centre(r, c)
                self.write(text, size, MUTED, "center", (x + 1.62 * R * math.cos(math.radians(angle)),
                                                         y - 1.62 * R * math.sin(math.radians(angle))))

    def shown_scores(self) -> tuple[dict[int, str], int | None, float, float]:
        """The numbers to draw: text per empty cell, the best cell, the lowest score and max - min (never 0)."""
        game, n = self.game, self.n
        if not (self.show_scores and self.scores and self.mode == "move") or game.done:
            return {}, None, 0.0, 1.0
        empty = [cell for cell in range(n * n) if game.board[cell // n][cell % n] == EMPTY]
        values = [self.scores[cell] for cell in empty]
        if not empty or not all(math.isfinite(v) for v in values):
            return {}, None, 0.0, 1.0
        best = max(empty, key=lambda cell: self.scores[cell])
        return score_texts(self.scores, empty), best, min(values), (max(values) - min(values)) or 1.0

    def status(self) -> tuple[int, str, str]:
        """For the bar at the top: whose colour to show, the headline, and a few words more."""
        game, human = self.game, self.human
        if game.done:
            headline = "You win" if game.winner == human else f"{self.opponent} wins"
            return game.winner, headline, f"{NAME[game.winner]} has joined its two borders"
        if self.mode == "move":
            return human, "Your move", f"join the two {NAME[human]} borders"
        return game.player, f"{self.opponent} is thinking …", ""

    def draw_header(self, bar) -> None:
        pg, u = self.pg, self.scale
        pg.draw.rect(self.screen, PANEL, bar)
        pg.draw.rect(self.screen, EDGE, (bar.x, bar.bottom - max(1, round(u)), bar.w, max(1, round(u))))
        self.buttons = {}
        right = bar.right - round(16 * u)
        for name, label, letter in reversed(BUTTONS):
            if name != "scores" or self.can_score:  # no "Scores" button against a bot
                right = self.draw_button(name, label, letter, right, bar.centery) - round(8 * u)
        who, headline, detail = self.status()
        x = bar.x + round(30 * u)
        self.polygon(INK[who], self.hexagon(x, bar.centery, round(10 * u)))
        x += round(22 * u)
        text = self.write(headline, 17 * u, TEXT, "midleft", (x, bar.centery), width=right - x - 12 * u)
        if detail:
            self.write(detail, 14 * u, MUTED, "midleft", (text.right + 14 * u, bar.centery + u),
                       width=right - text.right - 26 * u)

    def draw_button(self, name: str, label: str, letter: str, right: int, middle: int) -> int:
        """One button that ends at `right`, with its key in a small box. Returns where the button starts."""
        u = self.scale
        key = round(20 * u)
        width = round(14 * u) + self.font(14 * u).size(label)[0] + round(10 * u) + key + round(8 * u)
        rect = self.pg.Rect(right - width, middle - round(17 * u), width, round(34 * u))
        works = name in self.allowed
        strong = works and name == "new" and self.game.done  # the one thing left to do
        fill = TEXT if strong else RAISED if works else PANEL
        if works and self.hover == name:
            fill = blend(fill, WINDOW if strong else WHITE, 0.1)
        ink = WINDOW if strong else TEXT if works else blend(MUTED, PANEL, 0.5)
        if name == "scores" and self.show_scores:  # switched on
            ink = AMBER if works else blend(AMBER, PANEL, 0.5)
        self.box(rect, fill, 8 * u, outline=None if strong else EDGE if works else blend(EDGE, PANEL, 0.5))
        self.write(label, 14 * u, ink, "midleft", (rect.x + round(14 * u), rect.centery))
        box = self.pg.Rect(rect.right - round(8 * u) - key, rect.centery - key // 2, key, key)
        self.box(box, blend(fill, ink, 0.12), 5 * u)
        self.write(letter, 11 * u, blend(ink, fill, 0.3), "center", box.center)
        self.buttons[name] = rect
        return rect.left

    def draw_side(self, panel) -> None:
        """The column on the right: the two players and the moves so far."""
        pg, u, game = self.pg, self.scale, self.game
        pg.draw.rect(self.screen, PANEL, panel)
        pg.draw.rect(self.screen, EDGE, (panel.x, panel.y, max(1, round(u)), panel.h))
        x, y, width = panel.x + round(20 * u), panel.y + round(22 * u), panel.w - round(40 * u)
        self.write("PLAYERS", 11 * u, MUTED, "midleft", (x, y))
        y += round(18 * u)
        for who in (RED, BLUE):
            row = pg.Rect(panel.x + round(10 * u), y, panel.w - round(20 * u), round(54 * u))
            note = ""
            if game.done:
                note = "winner" if game.winner == who else ""
            elif game.player == who:
                note = "to move" if self.mode == "move" else "thinking"
            if note:
                self.box(row, RAISED, 10 * u)
            self.polygon(INK[who], self.hexagon(row.x + round(24 * u), row.centery, round(12 * u)))
            room = row.w - round(58 * u)
            if note:
                room -= self.write(note, 12 * u, INK[who], "midright", (row.right - 14 * u, row.centery)).w + 10 * u
            self.write("You" if who == self.human else self.opponent, 15 * u, TEXT, "midleft",
                       (row.x + 46 * u, row.centery - 9 * u), width=room)
            self.write(f"{NAME[who]}, moves {'first' if who == RED else 'second'}", 12 * u, MUTED, "midleft",
                       (row.x + 46 * u, row.centery + 10 * u), width=room)
            y += round(60 * u)

        y += round(22 * u)
        self.write("MOVES", 11 * u, MUTED, "midleft", (x, y))
        self.write(str(len(game.moves)), 11 * u, MUTED, "midright", (x + width, y))
        y += round(16 * u)
        step = round(28 * u)
        rows = max(1, (panel.bottom - y - round(12 * u)) // step)
        first = max(0, (len(game.moves) + 1) // 2 - rows) * 2  # the oldest moves leave when the list is full
        if not game.moves:
            self.write("no stone on the board yet", 13 * u, blend(MUTED, PANEL, 0.3), "midleft", (x, y + step / 2))
        for i in range(first, len(game.moves)):
            cell = game.moves[i]
            row = pg.Rect(panel.x + round(10 * u) + (i % 2) * (panel.w - round(20 * u)) // 2,
                          y + (i - first) // 2 * step, (panel.w - round(20 * u)) // 2, step)
            if i == len(game.moves) - 1:
                self.box(row.inflate(-round(4 * u), -round(4 * u)), RAISED, 7 * u)
            self.write(str(i + 1), 12 * u, MUTED, "midright", (row.x + 34 * u, row.centery))
            self.polygon(INK[game.board[cell // self.n][cell % self.n]],
                         self.hexagon(row.x + round(50 * u), row.centery, round(6 * u)))
            self.write(self.name(cell), 14 * u, TEXT, "midleft", (row.x + 64 * u, row.centery))

    def draw_footer(self, bar) -> None:
        """Under the board: the latest message on the left, the cell under the mouse or the keys on the right."""
        u = self.scale
        pointing = isinstance(self.hover, int) and self.mode == "move"
        texts = self.shown_scores()[0]
        right = bar.right - round(20 * u)
        if pointing or bar.w >= 640 * u:
            text = "F11 full screen      Ctrl + / −  zoom      Esc quit"
            if pointing:
                text = self.name(self.hover) + (f"   score {texts[self.hover]}" if self.hover in texts else "")
            elif texts:
                text = f"numbers: the score {self.opponent} gives each of your moves"
            right = self.write(text, 12 * u, MUTED, "midright", (right, bar.centery - 4 * u), width=0.6 * bar.w).left
        if self.lines:
            self.write(self.lines[-1], 13 * u, MUTED, "midleft", (bar.x + 30 * u, bar.centery - 4 * u),
                       width=right - bar.x - 54 * u)

    # --- the event loop

    def poll(self):
        """One round: react to keys and the mouse, redraw if something changed. Returns what you chose."""
        pg = self.pg
        chosen = None
        for event in pg.event.get():
            picked = None
            if event.type == pg.QUIT:
                raise SystemExit
            if event.type == pg.KEYDOWN:
                ctrl = event.mod & pg.KMOD_CTRL
                if event.key == pg.K_F11 or (event.key == pg.K_ESCAPE and self.windowed):
                    self.full_screen()
                elif event.key in (pg.K_ESCAPE, pg.K_q):
                    raise SystemExit
                elif ctrl and event.key in (pg.K_PLUS, pg.K_EQUALS, pg.K_KP_PLUS):
                    self.zoom(1.1)
                elif ctrl and event.key in (pg.K_MINUS, pg.K_KP_MINUS):
                    self.zoom(1 / 1.1)
                elif ctrl and event.key in (pg.K_0, pg.K_KP0):
                    self.zoom(self.normal_scale / self.scale)
                elif not ctrl and self.keys.get(event.key) in self.allowed:
                    picked = self.keys[event.key]
            elif event.type == pg.MOUSEWHEEL and pg.key.get_mods() & pg.KMOD_CTRL:
                self.zoom(1.1 ** event.y)
            elif event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
                picked = self.under(event.pos)
            elif event.type in (pg.VIDEOEXPOSE, pg.WINDOWEXPOSED):
                self.dirty = True
            if picked == "scores":  # handled here: the numbers go on or off
                self.show_scores, self.dirty = not self.show_scores, True
            elif picked is not None:
                chosen = picked
        hover = self.under(pg.mouse.get_pos()) if pg.mouse.get_focused() else None
        if hover != self.hover:
            self.hover, self.dirty = hover, True
            empty = isinstance(hover, int) and self.game.board[hover // self.n][hover % self.n] == EMPTY
            try:  # a hand over everything that can be clicked
                pg.mouse.set_cursor(pg.SYSTEM_CURSOR_HAND if empty or isinstance(hover, str)
                                    else pg.SYSTEM_CURSOR_ARROW)
            except pg.error:
                pass
        if self.dirty or pg.display.get_surface().get_size() != self.size:  # also after resizing
            self.draw()
        self.clock.tick(60)
        return chosen

    def full_screen(self) -> None:
        """Fill the screen, or go back to the window as it was."""
        if self.windowed:
            self.pg.display.set_mode(self.windowed, self.pg.RESIZABLE)
            self.windowed = None
        else:
            self.windowed = self.size
            self.pg.display.set_mode((0, 0), self.pg.FULLSCREEN)

    def zoom(self, factor: float) -> None:
        self.scale = min(2.5 * self.normal_scale, max(0.6 * self.normal_scale, self.scale * factor))
        self.dirty = True

    # --- the same interface as the terminal in play.py

    def say(self, text: str) -> None:
        print("   " + text)
        self.lines.append(text)
        self.dirty = True

    def show(self, game: HexGame, human: int) -> None:
        self.game, self.human, self.allowed, self.dirty = game, human, set(), True
        self.mode = "over" if game.done else "move" if game.player == human else "wait"
        self.scores = None
        self.poll()

    def ask(self, game: HexGame, human: int, can_undo: bool, scores: list[float] | None = None):
        """Wait for a click on a cell (returns the cell) or on a button (returns 'undo' or 'new').

        scores: what the opponent's network says about every cell (row by row) for the player to move.
        """
        self.game, self.human, self.mode, self.dirty = game, human, "move", True
        self.scores = scores
        self.allowed = {"new"} | ({"undo"} if can_undo else set()) | ({"scores"} if scores else set())
        while True:
            chosen = self.poll()
            if chosen is not None:
                return chosen

    def wait(self, work):
        """Run `work()` (the opponent thinks) and return its result. Meanwhile the window stays alive."""
        result = []
        thread = threading.Thread(target=lambda: result.append(work()), daemon=True)
        thread.start()
        while thread.is_alive():
            self.poll()
        if not result:
            raise RuntimeError("the opponent could not find a move (see the error above)")
        return result[0]

    def finish(self, game: HexGame, human: int, can_undo: bool = False) -> str:
        """Keep the final position on the screen until you choose 'new' or 'undo'; closing the window quits."""
        self.game, self.human, self.mode, self.dirty = game, human, "over", True
        self.scores = None
        self.allowed = {"new"} | ({"undo"} if can_undo else set())
        while True:
            chosen = self.poll()
            if chosen is not None:
                return chosen
