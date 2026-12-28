"""Jedno okno MiniDungeons 2: gra (F1), odtwarzacz partii (F2), heatmapa (F3).

Plansza po lewej, panel po prawej. Mapa jest wspolna dla trybow, wiec F1 -> F3
pokazuje heatmape tej mapy, na ktorej sie gra. Slady wczytuja sie dopiero przy
pierwszym wejsciu w tryb, ktory ich potrzebuje.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pygame

from minidungeons.domain import Action, MiniDungeon
from minidungeons.domain.gp_fitness import TRAINING_MAP_NAMES
from minidungeons.domain.personas import PERSONA_NAMES
from minidungeons.frontend import game_loop as board
from minidungeons.frontend import heatmap, ui
from minidungeons.frontend.game_loop import (
    ACCENT,
    BG,
    CONTROL,
    HP_EMPTY,
    HP_GAIN,
    HP_LOSS,
    KEY_BG,
    KEYCAP_HEIGHT,
    LINE,
    MONSTER,
    MOVE_KEYS,
    MUTED,
    PANEL,
    TEXT,
    TEXT_SOFT,
    TEXTS,
    TREASURE_LID,
    WHITE,
    keycap,
    log_entry,
    text,
)
from minidungeons.frontend.replay import Agent, Replay
from minidungeons.infrastructure.paths import MD2_BENCHMARK_DIR, RESULTS_DIR
from minidungeons.infrastructure.traces import trace_path_for

MODES = ("play", "replay", "heat")
MODE_KEYS = {pygame.K_F1: "play", pygame.K_F2: "replay", pygame.K_F3: "heat"}
DEFAULT_RESULTS = (
    ("UCB1", "ucb1_bfs.csv"),
    ("GP", "ours_bfs_fix.csv"),
    ("PPO", "rl_eval/ppo_genval_s0_test_bench.csv"),  # PPO: tylko mapy testowe 5, 6, 8, 9, 11
)
AGENT_NAME_BY_PREFIX = (("ucb1", "UCB1"), ("ours", "GP"), ("ppo", "PPO"))
DEFAULT_AGENT = "GP"
MAPS = sorted(path.stem for path in MD2_BENCHMARK_DIR.glob("map*.txt"))

MIN_BOARD_AREA_WIDTH = 404
MIN_WINDOW_HEIGHT = 780
TABS_TOP = 20
MODE_TOP = 74
SECTION_GAP = 18
PICKER_GAP = 10
LOG_LIMIT = 6
TABLE_ROW = 26
RAMP_STEPS = 10
TOAST_SECONDS = 4
MIN_SPEED = 0.5
MAX_SPEED = 64

CONFIRM_KEYS = (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE)
SPEED_UP_KEYS = (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS)
SPEED_DOWN_KEYS = (pygame.K_MINUS, pygame.K_KP_MINUS)

TICK_COLORS = {
    "kill": HP_LOSS,
    "treasure": TREASURE_LID,
    "potion": (239, 125, 156),
    "portal": (63, 182, 200),
}
OUTCOMES = {
    "win": ("result_win", HP_GAIN),
    "death": ("result_death", HP_LOSS),
    "limit": ("result_limit", MUTED),
}
# dwie kolumny wypelniane wierszami
LEGEND_KINDS = (
    "goblin",
    "treasure",
    "wizard",
    "potion",
    "blob",
    "portal",
    "ogre",
    "trap",
    "minitaur",
    "exit",
)


def _agent_name(path: Path) -> str:
    for prefix, name in AGENT_NAME_BY_PREFIX:
        if path.stem.startswith(prefix):
            return name
    return path.stem


def _cycled(options, current, step: int):
    return options[(options.index(current) + step) % len(options)]


def _shift_direction(event) -> int:
    """Shift odwraca kierunek przelaczania."""

    return -1 if event.mod & pygame.KMOD_SHIFT else 1


def _decimal_comma(value: float) -> str:
    return f"{value:.1f}".replace(".", ",")


def _portals_text(pairs: int) -> str:
    if not pairs:
        return TEXTS["portals_0"]
    if pairs == 1:
        return TEXTS["portals_1"]
    return TEXTS["portals_n"].format(n=pairs)


def _legend_name(kind: str) -> str:
    notes = TEXTS["legend_notes"]
    return notes[kind] if kind in notes else TEXTS["names"][kind]


def _footer(screen, x: int, keys: list[tuple[str, str]]) -> None:
    ui.footer(screen, x, screen.get_height() - ui.FOOTER_MARGIN, keys)


def _is_quit(event) -> bool:
    quit_key = event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_q)
    return event.type == pygame.QUIT or quit_key


class Sources:
    """Pliki wynikow agentow, wczytywane leniwie; brak pliku to stan bledu, nie wyjatek."""

    def __init__(self, results: list[Path] | None) -> None:
        if results:
            self.items = [(_agent_name(path), Path(path)) for path in results]
        else:
            self.items = [(name, RESULTS_DIR / file) for name, file in DEFAULT_RESULTS]
        self.cache: dict[int, heatmap.Dataset | None] = {}

    def names(self) -> list[str]:
        return [name for name, _ in self.items]

    def path(self, index: int) -> Path:
        return self.items[index][1]

    def default_index(self) -> int:
        names = self.names()
        return names.index(DEFAULT_AGENT) if DEFAULT_AGENT in names else 0

    def available(self, index: int) -> bool:
        path = self.path(index)
        return path.exists() and trace_path_for(path).exists()


class PlayMode:
    def __init__(self, app: App, map_path: Path | None, rules: Path | None,
                 portal_pairs: Path | None) -> None:
        self.app = app
        self.rules = rules
        self.portal_pairs = portal_pairs
        self.custom_map = map_path if map_path and map_path.stem not in MAPS else None
        self.legend = True
        self.game: MiniDungeon | None = None

    def sync(self) -> None:
        name = self.app.map_name
        if self.game is None or self.game.map_path.stem != name:
            self.game = MiniDungeon(self._map_path(name), rules_path=self.rules,
                                    portal_pairs_path=self.portal_pairs)
            self.restart()

    def _map_path(self, name: str) -> Path:
        if self.custom_map and self.custom_map.stem == name:
            return self.custom_map
        return MD2_BENCHMARK_DIR / f"{name}.txt"

    def restart(self) -> None:
        self.game.reset()
        self.history: list[tuple[MiniDungeon, list]] = []
        self.log: list[tuple] = []
        self.aim: tuple[int, int] | None = None

    def step(self, action) -> None:
        if self.game.done or action not in self.game.legal_actions():
            return
        self.aim = None
        self.history.append((self.game.clone(), list(self.log)))
        _, info = self.game.step(action)
        turn = self.game.metrics.turns_taken
        for event in info["events"]:
            newest = self.log[0] if self.log else None
            entry = log_entry(event, turn, newest)
            if entry:
                self.log.insert(0, entry)

    def undo(self) -> None:
        if self.history:
            self.game, self.log = self.history.pop()

    def key(self, event) -> None:
        if event.key in MOVE_KEYS:
            self.step(Action.move(MOVE_KEYS[event.key]))
        elif event.key == pygame.K_z:
            self.undo()
        elif event.key == pygame.K_r:
            self.restart()
        elif event.key == pygame.K_l:
            self.legend = not self.legend
        elif event.key == pygame.K_t:
            self.cycle_aim()
        elif event.key in CONFIRM_KEYS:
            self.throw_at_aim()

    def cycle_aim(self) -> None:
        """Cel rzutu z klawiatury: kolejny legalny cel w stalej kolejnosci."""

        cells = sorted(board.throw_targets(self.game))
        if not cells:
            return
        index = cells.index(self.aim) + 1 if self.aim in cells else 0
        self.aim = cells[index % len(cells)]

    def throw_at_aim(self) -> None:
        targets = board.throw_targets(self.game)
        if self.aim in targets:
            self.step(targets[self.aim])

    def click(self, pos) -> None:
        npc = board.check_npc(pos, self.game)
        targets = board.throw_targets(self.game)
        if npc is not None and npc.position in targets:
            self.step(targets[npc.position])

    def update(self, _: float) -> None:
        pass

    def draw(self, screen, hits: ui.Hits, x: int, y: int) -> None:
        targets = board.throw_targets(self.game)
        self.draw_board(screen, targets)
        y = self.app.map_header(screen, hits, x, y, self.game)
        y = self.status(screen, x, y, len(targets)) + SECTION_GAP
        y = self.progress(screen, x, y) + SECTION_GAP
        y = ui.label(screen, TEXTS["log"], x, y) + 4
        y = ui.log_list(screen, x, y, self.log, LOG_LIMIT, TEXTS["log_empty"]) + 12
        if self.legend:
            self.legend_grid(screen, x, y)
        _footer(screen, x, self.footer_keys())

    def draw_board(self, screen, targets) -> None:
        hovered = board.cell_at(pygame.mouse.get_pos(), self.game)
        aimed = self.aim if self.aim in targets else None
        active = aimed or (hovered if hovered in targets else None)
        if self.game.done:
            active = None
        aim_key = "Enter" if aimed else TEXTS["click"]
        board.draw_board(screen, self.game, targets=targets, active=active, aim_key=aim_key)
        if self.game.done:
            self.result_strip(screen)

    def footer_keys(self) -> list[tuple[str, str]]:
        names = TEXTS["keys"]
        keys = [
            ("WASD", names["move"]),
            ("klik", names["throw"]),
            ("T", names["aim"]),
            ("Enter", names["throw"]),
            ("Z", names["undo"]),
            ("R", names["restart"]),
            ("[ ]", names["map"]),
        ]
        if not self.legend:
            keys.append(("L", TEXTS["legend"].lower()))
        return keys

    def result_strip(self, screen) -> None:
        game = self.game
        won = game.outcome == "exit"
        width = board.board_size(game)[0] - board.LABEL
        strip = pygame.Rect(board.origin[0], board.origin[1], width, 48)
        if game.hero_position[0] < game.height // 2:  # nie zaslaniac bohatera
            strip.bottom = board.origin[1] + game.height * board.block_max_size
        overlay = pygame.Surface(strip.size, pygame.SRCALPHA)
        overlay.fill((*BG, 235))
        screen.blit(overlay, strip)
        pygame.draw.rect(screen, HP_GAIN if won else HP_LOSS, strip, 2)
        message = TEXTS["won"] if won else TEXTS["died"]
        text(screen, message.format(t=game.metrics.turns_taken), (strip.left + 14, strip.top + 7),
             14, TEXT, "semibold")
        text(screen, TEXTS["result_keys"], (strip.left + 14, strip.top + 27), 12, TEXT_SOFT)

    def status(self, screen, x: int, y: int, in_range: int) -> int:
        rect = pygame.Rect(x, y, ui.INNER, 84)
        ui.card(screen, rect)
        self._health(screen, x + ui.CARD_PAD, y)
        self._javelin(screen, x + 166, y, in_range)
        self._turn(screen, x + 252, y)
        return rect.bottom

    def _health(self, screen, left: int, top: int) -> None:
        game = self.game
        text(screen, TEXTS["health"], (left, top + 12), 11, MUTED)
        hp = text(screen, str(game.hero_hp), (left, top + 28), 24, TEXT, "monobold")
        text(screen, f"/{game.PLAYER_MAX_HP}", (hp.right, hp.bottom - 4), 14, MUTED, "mono",
             "bottomleft")
        for index in range(game.PLAYER_MAX_HP):
            color = HP_LOSS if index < game.hero_hp else HP_EMPTY
            pip = pygame.Rect(left + index * 13, top + 64, 11, 6)
            pygame.draw.rect(screen, color, pip, border_radius=1)

    def _javelin(self, screen, left: int, top: int, in_range: int) -> None:
        held = self.game.javelin_held
        text(screen, TEXTS["javelin"], (left, top + 12), 11, MUTED)
        state = TEXTS["javelin_held"] if held else TEXTS["javelin_ground"]
        text(screen, state, (left, top + 30), 14, TEXT, "semibold")
        if held and in_range:
            text(screen, TEXTS["in_range"].format(n=in_range), (left, top + 54), 12, ACCENT)

    def _turn(self, screen, left: int, top: int) -> None:
        text(screen, TEXTS["turn"], (left, top + 12), 11, MUTED)
        text(screen, str(self.game.metrics.turns_taken), (left, top + 28), 24, TEXT, "monobold")

    def progress(self, screen, x: int, y: int) -> int:
        game = self.game
        metrics = game.metrics
        rows = [
            (TEXTS["monsters"], metrics.monsters_slain, game.initial_killable_monsters),
            (TEXTS["treasures"], metrics.treasures_opened, game.initial_treasures),
            (TEXTS["potions"], metrics.potions_drunk, game.initial_potions),
        ]
        for name, done, total in rows:
            text(screen, name, (x, y + 7), 13, TEXT_SOFT, anchor="midleft")
            fraction = done / total if total else 0
            ui.bar(screen, pygame.Rect(x + 84, y + 5, ui.INNER - 84 - 50, 4), fraction)
            text(screen, f"{done}/{total}", (x + ui.INNER, y + 7), 12, TEXT, "mono", "midright")
            y += 22
        return y

    def legend_grid(self, screen, x: int, y: int) -> None:
        text(screen, TEXTS["legend"], (x, y), 12, MUTED)
        text(screen, TEXTS["legend_hide"], (x + ui.INNER, y), 12, MUTED, anchor="topright")
        y += 22
        for index, kind in enumerate(LEGEND_KINDS):
            left = x + (index % 2) * (ui.INNER // 2)
            top = y + (index // 2) * 22
            mini_token(screen, kind, pygame.Rect(left, top, 18, 18))
            text(screen, _legend_name(kind), (left + 26, top + 9), 12, TEXT_SOFT, anchor="midleft")


def mini_token(screen, kind: str, rect: pygame.Rect) -> None:
    """Kafel legendy w 18 px - te same ksztalty i kolory co na planszy."""

    if kind in MONSTER:
        glyph, color = MONSTER[kind]
        pygame.draw.rect(screen, color, rect, border_radius=4)
        if kind == "minitaur":
            pygame.draw.rect(screen, TEXT_SOFT, rect, 2, border_radius=4)
        text(screen, glyph, rect.center, 10, WHITE, "monobold", "center")
    elif kind == "treasure":
        chest = rect.inflate(-2, -4)
        pygame.draw.rect(screen, board.TREASURE, chest, border_radius=2)
        pygame.draw.rect(screen, board.TREASURE_INK, chest, 1, border_radius=2)
    elif kind == "potion":
        pygame.draw.circle(screen, board.POTION, rect.center, 8)
        pygame.draw.circle(screen, board.POTION_INK, rect.center, 8, 1)
    elif kind == "portal":
        pygame.draw.circle(screen, board.PORTAL, rect.center, 8, 3)
    elif kind == "trap":
        pygame.draw.polygon(screen, board.TRAP, [rect.bottomleft, rect.midtop, rect.bottomright])
    elif kind == "exit":
        pygame.draw.rect(screen, board.EXIT, rect, border_radius=4)


class ReplayMode:
    def __init__(self, app: App, persona: str, trial: int, speed: float) -> None:
        self.app = app
        self.persona = persona
        self.trial = trial
        self.speed = speed
        self.replay: Replay | None = None
        self.paused = False
        self.elapsed = 0.0

    @property
    def game(self) -> MiniDungeon:
        return self.replay.game

    def sync(self) -> None:
        if self.replay is None:
            self.replay = self._create_replay()
        if self.replay.map_name != self.app.board_map():
            self.replay.pick("map_name", self.app.board_map())

    def _create_replay(self) -> Replay:
        sources = self.app.sources
        agents = [Agent(name, self.app.dataset(index))
                  for index, name in enumerate(sources.names())]
        start_agent = sources.default_index()
        replay = Replay(agents, self.persona, self.app.board_map(), self.trial)
        replay.agent = start_agent
        replay.load()
        return replay

    def trials(self) -> int:
        """Liczba prob do przelaczania; bez sladow 50, jak w eksperymencie."""

        agent = self.replay.agents[self.replay.agent]
        found = agent.trials(self.replay.persona, self.replay.map_name)
        return max(found, default=49) + 1

    def set_trial(self, step: int) -> None:
        self.replay.pick("trial", (self.replay.trial + step) % self.trials())

    def set_speed(self, factor: float) -> None:
        self.speed = min(max(self.speed * factor, MIN_SPEED), MAX_SPEED)

    def key(self, event) -> None:
        replay = self.replay
        direction = _shift_direction(event)
        if event.key == pygame.K_SPACE:
            self.paused = not self.paused
        elif event.key == pygame.K_RIGHT:
            replay.advance()
        elif event.key == pygame.K_LEFT:
            replay.seek(replay.cursor - 1)
        elif event.key == pygame.K_HOME:
            replay.seek(0)
        elif event.key == pygame.K_END:
            replay.seek(len(replay.actions))
        elif event.key == pygame.K_TAB:
            replay.cycle("agent", list(range(len(replay.agents))), direction)
        elif event.key == pygame.K_p:
            replay.cycle("persona", list(PERSONA_NAMES), direction)
        elif event.key == pygame.K_n:
            self.set_trial(direction)
        elif event.key in SPEED_UP_KEYS:
            self.set_speed(2)
        elif event.key in SPEED_DOWN_KEYS:
            self.set_speed(0.5)

    def click(self, _) -> None:
        pass

    def update(self, dt: float) -> None:
        self.elapsed += dt
        if self.paused or self.elapsed < 1 / self.speed:
            return
        self.elapsed = 0.0
        if self.replay.cursor >= len(self.replay.actions):
            self.paused = True
        else:
            self.replay.advance()

    def toggle(self) -> None:
        if self.replay.cursor >= len(self.replay.actions):
            self.replay.seek(0)
        self.paused = not self.paused

    def draw(self, screen, hits: ui.Hits, x: int, y: int) -> None:
        replay = self.replay
        board.draw_board(screen, replay.game, trail=replay.path[:replay.cursor + 1])
        self._board_message(screen)
        y = self._pickers(screen, hits, x, y) + SECTION_GAP
        y = self.timeline(screen, hits, x, y) + SECTION_GAP
        y = self.stats(screen, x, y) + SECTION_GAP
        y = ui.label(screen, TEXTS["log"], x, y) + 4
        entries, has_upcoming = self._log_entries()
        ui.log_list(screen, x, y, entries, LOG_LIMIT, TEXTS["log_empty"], dim_first=has_upcoming)
        names = TEXTS["keys"]
        _footer(screen, x, [
            ("Spacja", names["pause"]),
            ("← →", names["step"]),
            ("Home", names["start"]),
            ("N", names["trial"]),
            ("[ ]", names["map"]),
        ])

    def _board_message(self, screen) -> None:
        replay = self.replay
        agent = replay.agents[replay.agent]
        results_path = self.app.sources.path(replay.agent)
        if agent.dataset is None:
            body = TEXTS["error_body"].format(file=results_path)
            self.app.board_message(screen, TEXTS["error_title"], body, HP_LOSS)
        elif not replay.actions:
            body = TEXTS["no_trace_body"].format(
                agent=agent.name, persona=TEXTS["persona_names"][replay.persona],
                map=replay.map_name, trial=replay.trial, file=trace_path_for(results_path).name)
            self.app.board_message(screen, TEXTS["no_trace_title"], body, light=True)

    def _pickers(self, screen, hits: ui.Hits, x: int, y: int) -> int:
        replay = self.replay
        y = ui.picker_row(screen, hits, x, y, TEXTS["agent"], self.app.sources.names(),
                          replay.agent, lambda i: replay.pick("agent", i), "Tab") + PICKER_GAP
        persona_labels = [TEXTS["persona_short"][persona] for persona in PERSONA_NAMES]
        y = ui.picker_row(screen, hits, x, y, TEXTS["persona"], persona_labels,
                          PERSONA_NAMES.index(replay.persona),
                          lambda i: replay.pick("persona", PERSONA_NAMES[i]), "P") + PICKER_GAP
        half = (ui.INNER - 10) // 2
        ui.stepper(screen, hits, pygame.Rect(x, y, half, 34), TEXTS["map"], replay.map_name,
                   lambda: self.app.step_map(-1), lambda: self.app.step_map(1))
        ui.stepper(screen, hits, pygame.Rect(x + half + 10, y, half, 34), TEXTS["trial"],
                   f"{replay.trial} / {self.trials()}", lambda: self.set_trial(-1),
                   lambda: self.set_trial(1))
        return y + 34

    def _log_entries(self) -> tuple[list, bool]:
        """Wpisy do biezacej tury od najnowszego, a nad nimi nastepne zdarzenie partii."""

        replay = self.replay
        past = [entry for entry in replay.entries if entry[0] <= replay.cursor][::-1]
        upcoming = next((entry for entry in replay.entries if entry[0] > replay.cursor), None)
        if upcoming is None:
            return past, False
        turn, description, delta, color = upcoming
        return [(turn, TEXTS["next"].format(text=description), delta, color), *past], True

    def timeline(self, screen, hits: ui.Hits, x: int, y: int) -> int:
        rect = pygame.Rect(x, y, ui.INNER, 182)
        ui.card(screen, rect)
        left = x + ui.CARD_PAD
        width = ui.INNER - 2 * ui.CARD_PAD
        self._timeline_header(screen, rect, left)
        self._timeline_track(screen, hits, pygame.Rect(left, y + 50, width, 26))
        self._tick_legend(screen, left, y + 84)
        self._transport_buttons(screen, hits, left, y + 106)
        self._speed_row(screen, hits, left, y + 150)
        return rect.bottom

    def _timeline_header(self, screen, card: pygame.Rect, left: int) -> None:
        replay = self.replay
        turns = len(replay.actions)
        cursor = text(screen, str(replay.cursor), (left, card.top + 12), 22, TEXT, "monobold")
        text(screen, TEXTS["of_turns"].format(n=turns), (cursor.right, cursor.bottom - 5), 13,
             MUTED, anchor="bottomleft")
        if not replay.actions:
            return
        text_key, color = OUTCOMES[replay.outcome]
        outcome = text(screen, TEXTS[text_key].format(n=turns),
                       (card.right - ui.CARD_PAD, card.top + 20), 12, color, anchor="topright")
        pygame.draw.circle(screen, color, (outcome.left - 8, outcome.centery), 4)

    def _timeline_track(self, screen, hits: ui.Hits, track: pygame.Rect) -> None:
        replay = self.replay
        total = max(len(replay.actions), 1)
        middle = track.centery
        pygame.draw.line(screen, CONTROL, (track.left, middle), (track.right, middle), 2)
        played = track.left + round(track.width * replay.cursor / total)
        pygame.draw.line(screen, TEXT, (track.left, middle), (played, middle), 2)
        for turn, kind in replay.ticks:
            tick_x = track.left + round(track.width * turn / total)
            tick = pygame.Rect(tick_x - 1, track.top + 4, 3, 18)
            pygame.draw.rect(screen, TICK_COLORS[kind], tick, border_radius=1)
        handle = pygame.Rect(played - 2, track.top + 3, 4, 20)
        pygame.draw.rect(screen, WHITE, handle, border_radius=2)
        hits.add(track, lambda: self._seek_to_mouse(track))

    def _seek_to_mouse(self, track: pygame.Rect) -> None:
        fraction = (pygame.mouse.get_pos()[0] - track.left) / track.width
        fraction = min(max(fraction, 0), 1)
        self.replay.seek(round(fraction * len(self.replay.actions)))

    def _tick_legend(self, screen, left: int, top: int) -> None:
        for kind, color in TICK_COLORS.items():
            pygame.draw.rect(screen, color, pygame.Rect(left, top + 2, 3, 10))
            name = text(screen, TEXTS["ticks"][kind], (left + 8, top), 11, MUTED)
            left = name.right + 12

    def _transport_buttons(self, screen, hits: ui.Hits, left: int, top: int) -> None:
        replay = self.replay
        buttons = (
            ("first", lambda: replay.seek(0)),
            ("back", lambda: replay.seek(replay.cursor - 1)),
            ("play", self.toggle),
            ("forward", replay.advance),
            ("last", lambda: replay.seek(len(replay.actions))),
        )
        for index, (icon, action) in enumerate(buttons):
            button = pygame.Rect(left + index * 44, top, 38, 32)
            if icon == "play":
                pygame.draw.rect(screen, TEXT, button, border_radius=6)
                transport_icon(screen, "play" if self.paused else "pause", button.center, BG)
            else:
                pygame.draw.rect(screen, KEY_BG, button, border_radius=6)
                pygame.draw.rect(screen, CONTROL, button, 1, border_radius=6)
                transport_icon(screen, icon, button.center, TEXT)
            hits.add(button, action)

    def _speed_row(self, screen, hits: ui.Hits, left: int, top: int) -> None:
        text(screen, TEXTS["tempo"], (left, top + 10), 12, MUTED, anchor="midleft")
        minus_left = left + 64
        minus_width = keycap(screen, (minus_left, top), "-")
        hits.add(pygame.Rect(minus_left, top, minus_width, KEYCAP_HEIGHT),
                 lambda: self.set_speed(0.5))
        speed = text(screen, TEXTS["speed"].format(v=f"{self.speed:g}"),
                     (minus_left + minus_width + 10, top + 10), 12, TEXT, "mono", "midleft")
        plus_left = speed.right + 10
        plus_width = keycap(screen, (plus_left, top), "+")
        hits.add(pygame.Rect(plus_left, top, plus_width, KEYCAP_HEIGHT), lambda: self.set_speed(2))

    def stats(self, screen, x: int, y: int) -> int:
        game = self.replay.game
        metrics = game.metrics
        cells = [
            (TEXTS["health"], f"{game.hero_hp}/{game.PLAYER_MAX_HP}"),
            (TEXTS["monsters"], f"{metrics.monsters_slain}/{game.initial_killable_monsters}"),
            (TEXTS["treasures"], f"{metrics.treasures_opened}/{game.initial_treasures}"),
            (TEXTS["potions"], f"{metrics.potions_drunk}/{game.initial_potions}"),
        ]
        column_width = ui.INNER // 4
        for index, (name, value) in enumerate(cells):
            left = x + index * column_width
            text(screen, name, (left, y), 11, MUTED)
            text(screen, value, (left, y + 16), 16, TEXT, "monobold")
        return y + 40


def transport_icon(screen, icon: str, center, color) -> None:
    x, y = center
    if icon == "pause":
        pygame.draw.rect(screen, color, pygame.Rect(x - 5, y - 6, 4, 12))
        pygame.draw.rect(screen, color, pygame.Rect(x + 1, y - 6, 4, 12))
        return
    points_left = icon in ("first", "back")
    tip = -6 if points_left else 6
    pygame.draw.polygon(screen, color, [(x + tip, y), (x - tip, y - 6), (x - tip, y + 6)])
    if icon in ("first", "last"):
        bar_x = x - 8 if points_left else x + 6
        pygame.draw.rect(screen, color, pygame.Rect(bar_x, y - 6, 2, 12))


class HeatMode:
    def __init__(self, app: App, persona: str | None, scale: str) -> None:
        self.app = app
        self.agent = app.sources.default_index()
        self.persona = persona or heatmap.ALL_PERSONAS
        self.scale = scale
        self.pinned = None
        self.toast: tuple[str, float] | None = None
        self.games_by_map: dict[str, MiniDungeon] = {}

    @property
    def game(self) -> MiniDungeon:
        name = self.app.board_map()
        if name not in self.games_by_map:
            self.games_by_map[name] = MiniDungeon(MD2_BENCHMARK_DIR / f"{name}.txt")
        return self.games_by_map[name]

    def sync(self) -> None:
        self.app.dataset(self.agent)

    def key(self, event) -> None:
        direction = _shift_direction(event)
        map_index = heatmap.MAP_KEYS.get(event.key)
        if map_index is not None and map_index < len(MAPS):
            self.app.map_name = MAPS[map_index]
        elif event.key == pygame.K_a:
            self.agent = (self.agent + direction) % len(self.app.sources.items)
        elif event.key == pygame.K_p:
            self.persona = _cycled(heatmap.PERSONA_ROWS, self.persona, direction)
        elif event.key == pygame.K_s:
            self.scale = _cycled(heatmap.SCALES, self.scale, direction)
        elif event.key == pygame.K_e:
            self.export()

    def click(self, pos) -> None:
        cell = heatmap.hovered_cell(pos, self.game)
        if cell is not None:
            self.pinned = None if cell == self.pinned else cell

    def update(self, _: float) -> None:
        pass

    def pick_agent(self, index: int) -> None:
        self.agent = index

    def pick_persona(self, index: int) -> None:
        self.persona = heatmap.PERSONA_ROWS[index]

    def pick_scale(self, index: int) -> None:
        self.scale = heatmap.SCALES[index]

    def agent_name(self) -> str:
        return self.app.sources.names()[self.agent]

    def export(self) -> None:
        folder = RESULTS_DIR / "wykresy"
        folder.mkdir(parents=True, exist_ok=True)
        persona = "srednia" if self.persona == heatmap.ALL_PERSONAS else self.persona
        path = folder / f"ekran_heatmapa_{self.agent_name()}_{persona}_{self.app.board_map()}.png"
        width, height = board.board_size(self.game)
        area = pygame.Rect(board.origin[0] - board.LABEL, board.origin[1] - board.LABEL,
                           width, height)
        pygame.image.save(self.app.screen.subsurface(area), str(path))
        self.toast = (TEXTS["saved"].format(file=path.name), time.monotonic() + TOAST_SECONDS)

    def draw(self, screen, hits: ui.Hits, x: int, y: int) -> None:
        dataset = self.app.dataset(self.agent)
        map_name = self.app.board_map()
        heat, games = self._heat(dataset, map_name)
        peak = max(heat.values(), default=0.0)
        tint = {cell: heatmap.heat_color(heatmap.normalized(value, peak, self.scale))
                for cell, value in heat.items()}
        hovered = heatmap.hovered_cell(pygame.mouse.get_pos(), self.game)
        cursor = self.pinned or hovered
        board.draw_board(screen, self.game, tint=tint, faded=True, highlight=cursor)
        self._board_message(screen, dataset, games, map_name)
        y = self._pickers(screen, hits, x, y) + SECTION_GAP
        y = self.scale_card(screen, x, y, map_name, games, heat, peak, cursor) + SECTION_GAP
        if dataset is not None:
            self.table(screen, x, y, dataset, self.agent_name(), map_name)
        self._toast(screen, x)
        names = TEXTS["keys"]
        _footer(screen, x, [
            ("[ ]", names["map"]),
            ("klik", names["tile"]),
            ("E", names["export"]),
        ])

    def _heat(self, dataset, map_name: str) -> tuple[dict, int]:
        if dataset is None:
            return {}, 0
        return heatmap.selected_paths(dataset, map_name, self.persona)

    def _board_message(self, screen, dataset, games: int, map_name: str) -> None:
        if dataset is None:
            body = TEXTS["error_body"].format(file=self.app.sources.path(self.agent))
            self.app.board_message(screen, TEXTS["error_title"], body, HP_LOSS)
        elif not games:
            body = TEXTS["no_games_body"].format(
                agent=self.agent_name(), persona=TEXTS["persona_names"][self.persona],
                map=map_name)
            self.app.board_message(screen, TEXTS["no_games_title"], body, light=True)

    def _pickers(self, screen, hits: ui.Hits, x: int, y: int) -> int:
        personas = heatmap.PERSONA_ROWS
        scales = heatmap.SCALES
        y = ui.picker_row(screen, hits, x, y, TEXTS["agent"], self.app.sources.names(),
                          self.agent, self.pick_agent, "A") + PICKER_GAP
        persona_labels = [TEXTS["persona_short"][persona] for persona in personas]
        y = ui.picker_row(screen, hits, x, y, TEXTS["persona"], persona_labels,
                          personas.index(self.persona), self.pick_persona, "P") + PICKER_GAP
        scale_labels = [TEXTS["scales"][scale] for scale in scales]
        return ui.picker_row(screen, hits, x, y, TEXTS["scale"], scale_labels,
                             scales.index(self.scale), self.pick_scale, "S")

    def _toast(self, screen, x: int) -> None:
        if not self.toast:
            return
        message, expires = self.toast
        if time.monotonic() < expires:
            top = screen.get_height() - ui.FOOTER_MARGIN - ui.FOOTER_ROW - 22
            text(screen, message, (x, top), 12, HP_GAIN)

    def scale_card(self, screen, x, y, map_name, games, heat, peak, cursor) -> int:
        rect = pygame.Rect(x, y, ui.INNER, 120)
        ui.card(screen, rect)
        left = x + ui.CARD_PAD
        width = ui.INNER - 2 * ui.CARD_PAD
        info = TEXTS["heat_info"].format(map=map_name, games=games, cells=len(heat))
        text(screen, info, (left, y + 12), 12, MUTED)
        self._heat_ramp(screen, rect, left, width, peak)
        pygame.draw.line(screen, LINE, (left, y + 76), (left + width, y + 76))
        self._cursor_reading(screen, left, width, y + 98, heat, cursor)
        return rect.bottom

    def _heat_ramp(self, screen, card: pygame.Rect, left: int, width: int, peak: float) -> None:
        step = width / RAMP_STEPS
        for index in range(RAMP_STEPS):
            swatch = pygame.Rect(round(left + index * step), card.top + 34, round(step) + 1, 12)
            pygame.draw.rect(screen, heatmap.heat_color(index / (RAMP_STEPS - 1)), swatch)
        labels_top = card.top + 52
        scale_name = TEXTS["scales"][self.scale]
        text(screen, "> 0", (left, labels_top), 11, TEXT_SOFT, "mono")
        text(screen, TEXTS["heat_scale"].format(scale=scale_name), (card.centerx, labels_top), 11,
             MUTED, anchor="midtop")
        text(screen, _decimal_comma(peak), (left + width, labels_top), 11, TEXT_SOFT, "mono",
             "topright")

    def _cursor_reading(self, screen, left: int, width: int, middle: int, heat: dict,
                        cursor) -> None:
        text(screen, TEXTS["cursor"], (left, middle), 11, MUTED, anchor="midleft")
        value_left = left + 52
        if cursor is None:
            text(screen, TEXTS["cursor_hint"], (value_left, middle), 12, TEXT_SOFT,
                 anchor="midleft")
            return
        coordinates = text(screen, f"({cursor[0]}, {cursor[1]})", (value_left, middle), 13, TEXT,
                           "mono", "midleft")
        thing = self.game.objects.get(cursor)
        if thing:
            text(screen, TEXTS["names"].get(thing, thing), (coordinates.right + 10, middle), 13,
                 TEXT_SOFT, anchor="midleft")
        visits = heat.get(cursor, 0.0)
        if visits:
            reading = TEXTS["per_game"].format(v=_decimal_comma(visits))
        else:
            reading = TEXTS["unvisited"]
        text(screen, reading, (left + width, middle), 13, TEXT, "monobold", "midright")

    def table(self, screen, x: int, y: int, dataset, agent_name: str, map_name: str) -> None:
        title = TEXTS["table_title"].format(agent=agent_name, map=map_name)
        text(screen, title, (x, y), 12, MUTED)
        y += 24
        columns = TEXTS["columns"]
        # prawe krawedzie kolumn: nazwa persony, piec procentow, tury (do trzech cyfr)
        edges = [x + 120 + 32 * (index + 1) for index in range(5)] + [x + ui.INNER]
        text(screen, columns[0], (x, y), 12, MUTED)
        for edge, column in zip(edges, columns[1:], strict=True):
            text(screen, column, (edge, y), 12, MUTED, anchor="topright")
        y += 20
        for persona in heatmap.PERSONA_ROWS:
            self._table_row(screen, x, y, edges, dataset, map_name, persona)
            y += TABLE_ROW

    def _table_row(self, screen, x: int, y: int, edges: list[int], dataset, map_name: str,
                   persona: str) -> None:
        row = pygame.Rect(x - 6, y - 2, ui.INNER + 12, TABLE_ROW)
        shown = persona == self.persona
        if shown:
            pygame.draw.rect(screen, LINE, row, border_radius=4)
        pygame.draw.line(screen, LINE, row.topleft, row.topright)
        color = WHITE if shown else TEXT_SOFT
        style = "semibold" if shown else "sans"
        text(screen, TEXTS["persona_names"][persona], (x, y + 11), 12, color, style, "midleft")
        for edge, value in zip(edges, _table_values(dataset, map_name, persona), strict=True):
            text(screen, value, (edge, y + 11), 12, color, "mono", "midright")


def _table_values(dataset, map_name: str, persona: str) -> list[str]:
    """win i cztery metryki Tabeli II, a zamiast HP liczba tur bez czesci ulamkowej."""

    values = heatmap.stat_text(dataset, map_name, persona)
    turns = dataset.stats.get((map_name, persona), {}).get("turns")
    return [*values[:5], "-" if turns is None else f"{turns:.0f}"]


class App:
    def __init__(self, start: str, sources: Sources, map_name: str, play: dict, replay: dict,
                 heat: dict, fps: int) -> None:
        self.mode_name = start
        self.sources = sources
        self.map_name = map_name
        self.fps = fps
        self.factories = {
            "play": lambda: PlayMode(self, **play),
            "replay": lambda: ReplayMode(self, **replay),
            "heat": lambda: HeatMode(self, **heat),
        }
        self.modes: dict[str, object] = {}
        self.screen = None
        self.hits = ui.Hits()

    def mode(self):
        if self.mode_name not in self.modes:
            self.modes[self.mode_name] = self.factories[self.mode_name]()
        return self.modes[self.mode_name]

    def pick_mode(self, index: int) -> None:
        self.mode_name = MODES[index]

    def board_map(self) -> str:
        """Mapa dla trybow ze sladami - tylko z benchmarku."""

        return self.map_name if self.map_name in MAPS else MAPS[0]

    def step_map(self, step: int) -> None:
        index = MAPS.index(self.board_map())
        self.map_name = MAPS[(index + step) % len(MAPS)]

    def dataset(self, index: int) -> heatmap.Dataset | None:
        cache = self.sources.cache
        if index not in cache:
            if self.sources.available(index):
                path = self.sources.path(index)
                self.loading(trace_path_for(path).name)
                cache[index] = heatmap.load_dataset(path)
            else:
                cache[index] = None
        return cache[index]

    def loading(self, file: str) -> None:
        if self.screen is None:
            return
        body = TEXTS["loading_body"].format(file=file)
        self.board_message(self.screen, TEXTS["loading_title"], body)
        pygame.display.flip()

    def board_message(self, screen, title: str, body: str, border=LINE, light=False) -> None:
        board_area_width = screen.get_width() - ui.SIDEBAR_WIDTH
        rect = pygame.Rect(0, 0, min(330, board_area_width - 40), 150)
        rect.center = (board_area_width // 2, screen.get_height() // 2)
        ui.message_card(screen, rect, title, body, border, light)

    def map_header(self, screen, hits: ui.Hits, x: int, y: int, game: MiniDungeon) -> int:
        name = game.map_path.stem
        ui.stepper(screen, hits, pygame.Rect(x, y, ui.INNER, 36), TEXTS["map"], name,
                   lambda: self.step_map(-1), lambda: self.step_map(1), 16)
        portal_pairs = len(set(board.portal_numbers(game).values()))
        info = TEXTS["map_info"].format(
            w=game.width,
            h=game.height,
            monsters=game.initial_killable_monsters,
            treasures=game.initial_treasures,
            potions=game.initial_potions,
            portals=_portals_text(portal_pairs),
        )
        map_kind = TEXTS["map_train"] if name in TRAINING_MAP_NAMES else TEXTS["map_test"]
        info += " · " + map_kind
        return ui.wrapped(screen, info, x, y + 44, ui.INNER, 12, MUTED) + 12

    def layout(self, game: MiniDungeon) -> tuple[int, int]:
        """Rozmiar okna; plansza wysrodkowana w obszarze na lewo od panelu."""

        board_width, board_height = board.board_size(game)
        board_area_width = max(MIN_BOARD_AREA_WIDTH, board_width + 28)
        window_height = max(MIN_WINDOW_HEIGHT, board_height + 44)
        board.place((board_area_width - board_width) // 2, (window_height - board_height) // 2)
        return board_area_width + ui.SIDEBAR_WIDTH, window_height

    def run(self) -> None:
        clock = pygame.time.Clock()
        self.screen = pygame.display.set_mode(
            (MIN_BOARD_AREA_WIDTH + ui.SIDEBAR_WIDTH, MIN_WINDOW_HEIGHT))
        while True:
            mode = self.mode()
            mode.sync()
            size = self.layout(mode.game)
            if size != self.screen.get_size():
                self.screen = pygame.display.set_mode(size)
            tab = TEXTS["tab_" + self.mode_name]
            pygame.display.set_caption(f"MiniDungeons 2 · {tab} · {mode.game.map_path.stem}")
            for event in pygame.event.get():
                if _is_quit(event):
                    return
                self.handle(event)
            self.mode().update(clock.tick(self.fps) / 1000)
            self.draw()
            pygame.display.flip()

    def handle(self, event) -> None:
        if event.type == pygame.KEYDOWN:
            self._key(event)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if not self.hits.click(event.pos):
                self.mode().click(event.pos)

    def _key(self, event) -> None:
        if event.key in MODE_KEYS:
            self.mode_name = MODE_KEYS[event.key]
        elif event.key == pygame.K_LEFTBRACKET:
            self.step_map(-1)
        elif event.key in (pygame.K_RIGHTBRACKET, pygame.K_m):
            self.step_map(1)
        else:
            self.mode().key(event)

    def draw(self) -> None:
        screen = self.screen
        mode = self.mode()
        mode.sync()
        self.layout(mode.game)
        screen.fill(BG)
        sidebar_left = screen.get_width() - ui.SIDEBAR_WIDTH
        sidebar = pygame.Rect(sidebar_left, 0, ui.SIDEBAR_WIDTH, screen.get_height())
        pygame.draw.rect(screen, PANEL, sidebar)
        pygame.draw.line(screen, LINE, (sidebar_left, 0), (sidebar_left, screen.get_height()))
        self.hits = ui.Hits()
        x = sidebar_left + ui.PAD
        tab_names = [TEXTS["tab_" + name] for name in MODES]
        ui.segmented(screen, self.hits, pygame.Rect(x, TABS_TOP, ui.INNER, 36), tab_names,
                     MODES.index(self.mode_name), self.pick_mode, ["F1", "F2", "F3"])
        mode.draw(screen, self.hits, x, MODE_TOP)


def run_app(start: str, *, results: list[Path] | None = None, map_path: Path | None = None,
            map_name: str | None = None, persona: str | None = None, trial: int = 0,
            speed: float = 6.0, scale: str = "log", rules: Path | None = None,
            portal_pairs: Path | None = None, fps: int = board.FPS) -> None:
    name = map_path.stem if map_path else map_name or "map02"
    app = App(
        start,
        Sources(results),
        name,
        play={"map_path": map_path, "rules": rules, "portal_pairs": portal_pairs},
        replay={
            "persona": persona if persona in PERSONA_NAMES else "runner",
            "trial": trial,
            "speed": speed,
        },
        heat={"persona": persona, "scale": scale},
        fps=fps,
    )
    pygame.init()
    try:
        app.run()
    finally:
        pygame.quit()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=MODES, default="play")
    parser.add_argument("--map", default="map02", help="np. map04")
    parser.add_argument("--results", nargs="+", type=Path, default=None)
    args = parser.parse_args(argv)
    run_app(args.mode, map_name=args.map, results=args.results)


if __name__ == "__main__":
    main()
