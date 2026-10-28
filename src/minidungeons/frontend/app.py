"""Jedno okno MiniDungeons 2: gra (F1), odtwarzacz partii (F2), heatmapa (F3).

Plansza po lewej, panel po prawej. Mapa jest wspolna dla trybow, wiec F1 -> F3
pokazuje heatmape tej mapy, na ktorej sie gra. Slady wczytuja sie dopiero przy
pierwszym wejsciu w tryb, ktory ich potrzebuje.
"""

from __future__ import annotations

import time
from pathlib import Path

import pygame

from minidungeons.domain import MiniDungeon
from minidungeons.domain.gp_fitness import TRAINING_MAP_NAMES
from minidungeons.domain.personas import PERSONA_NAMES
from minidungeons.frontend import game_loop as board
from minidungeons.frontend import heatmap, ui
from minidungeons.frontend.game_loop import (
    ACCENT,
    BG,
    HP_GAIN,
    HP_LOSS,
    LINE,
    MONSTER,
    MOVE_KEYS,
    MUTED,
    PANEL,
    TEXT,
    TEXT_SOFT,
    T,
    describe_event,
    keycap,
    text,
)
from minidungeons.frontend.replay import Agent, Replay
from minidungeons.infrastructure.paths import MD2_BENCHMARK_DIR, RESULTS_DIR
from minidungeons.infrastructure.traces import trace_path_for

MODES = ("play", "replay", "heat")
MODE_KEYS = {pygame.K_F1: "play", pygame.K_F2: "replay", pygame.K_F3: "heat"}
DEFAULT_RESULTS = (("UCB1", "ucb1_bfs.csv"), ("GP", "ours_bfs_fix.csv"),
                   ("PPO", "ppo_gen_sample.csv"))
LABELS = (("ucb1", "UCB1"), ("ours", "GP"), ("ppo", "PPO"))
MAPS = sorted(path.stem for path in MD2_BENCHMARK_DIR.glob("map*.txt"))
MIN_PANEL, MIN_HEIGHT = 404, 780
TICK_COLORS = {"kill": HP_LOSS, "treasure": (226, 176, 58), "potion": (239, 125, 156),
               "portal": (63, 182, 200)}


class Sources:
    """Pliki wynikow agentow, wczytywane leniwie; brak pliku to stan bledu, nie wyjatek."""

    def __init__(self, results: list[Path] | None) -> None:
        if results:
            self.items = [(next((name for prefix, name in LABELS if p.stem.startswith(prefix)),
                                p.stem), Path(p)) for p in results]
        else:
            self.items = [(name, RESULTS_DIR / file) for name, file in DEFAULT_RESULTS]
        self.cache: dict[int, heatmap.Dataset | None] = {}

    def names(self) -> list[str]:
        return [name for name, _ in self.items]

    def available(self, index: int) -> bool:
        path = self.items[index][1]
        return path.exists() and trace_path_for(path).exists()


class PlayMode:
    def __init__(self, app: App, map_path: Path | None, rules: Path | None,
                 portal_pairs: Path | None) -> None:
        self.app, self.rules, self.portal_pairs = app, rules, portal_pairs
        self.custom = map_path if map_path and map_path.stem not in MAPS else None
        self.legend = True
        self.env: MiniDungeon | None = None

    def sync(self) -> None:
        name = self.app.map_name
        if self.env is None or self.env.map_path.stem != name:
            path = self.custom if self.custom and self.custom.stem == name \
                else MD2_BENCHMARK_DIR / f"{name}.txt"
            self.env = MiniDungeon(path, rules_path=self.rules, portal_pairs_path=self.portal_pairs)
            self.restart()

    def restart(self) -> None:
        self.env.reset()
        self.history: list[tuple[MiniDungeon, list]] = []
        self.log: list[tuple] = []
        self.aim: tuple[int, int] | None = None

    def step(self, action) -> None:
        if self.env.done or action not in self.env.legal_actions():
            return
        self.aim = None
        self.history.append((self.env.clone(), list(self.log)))
        _, info = self.env.step(action)
        turn = self.env.metrics.turns_taken
        for event in info["events"]:
            described = describe_event(event)
            if described and (not self.log or self.log[0][:2] != (turn, described[0])):
                self.log.insert(0, (turn, *described))

    def undo(self) -> None:
        if self.history:
            self.env, self.log = self.history.pop()

    def key(self, event) -> None:
        if event.key in MOVE_KEYS:
            self.step(board.Action.move(MOVE_KEYS[event.key]))
        elif event.key == pygame.K_z:
            self.undo()
        elif event.key == pygame.K_r:
            self.restart()
        elif event.key == pygame.K_l:
            self.legend = not self.legend
        elif event.key == pygame.K_t:
            # cel rzutu z klawiatury: kolejny legalny cel w stalej kolejnosci
            cells = sorted(board.throw_targets(self.env))
            if cells:
                index = cells.index(self.aim) + 1 if self.aim in cells else 0
                self.aim = cells[index % len(cells)]
        elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
            targets = board.throw_targets(self.env)
            if self.aim in targets:
                self.step(targets[self.aim])

    def click(self, pos) -> None:
        npc = board.check_npc(pos, self.env)
        targets = board.throw_targets(self.env)
        if npc is not None and npc.position in targets:
            self.step(targets[npc.position])

    def update(self, _: float) -> None:
        pass

    def draw(self, screen, hits: ui.Hits, x: int, y: int) -> None:
        env = self.env
        targets = board.throw_targets(env)
        hovered = board.cell_at(pygame.mouse.get_pos(), env)
        aimed = self.aim if self.aim in targets else None
        active = aimed or (hovered if hovered in targets else None)
        board.draw_board(screen, env, targets=targets, active=None if env.done else active,
                         aim_key="Enter" if aimed else T["click"])
        if env.done:
            self.result_strip(screen)

        y = self.app.map_header(screen, hits, x, y, env)
        y = self.status(screen, x, y, len(targets)) + 18
        y = self.progress(screen, x, y) + 18
        y = ui.label(screen, T["log"], x, y) + 4
        y = ui.log_list(screen, x, y, self.log, 6, T["log_empty"]) + 12
        if self.legend:
            self.legend_grid(screen, x, y)
        keys = [("WASD", T["keys"]["move"]), ("klik", T["keys"]["throw"]),
                ("T", T["keys"]["aim"]), ("Enter", T["keys"]["throw"]),
                ("Z", T["keys"]["undo"]), ("R", T["keys"]["restart"]), ("[ ]", T["keys"]["map"])]
        if not self.legend:
            keys.append(("L", T["legend"].lower()))
        ui.footer(screen, x, screen.get_height() - 18, keys)

    def result_strip(self, screen) -> None:
        won = self.env.outcome == "exit"
        width = board.board_size(self.env)[0] - board.LABEL
        strip = pygame.Rect(board.origin[0], board.origin[1], width, 48)
        if self.env.hero_position[0] < self.env.height // 2:  # nie zaslaniac bohatera
            strip.bottom = board.origin[1] + self.env.height * board.block_max_size
        overlay = pygame.Surface(strip.size, pygame.SRCALPHA)
        overlay.fill((*BG, 235))
        screen.blit(overlay, strip)
        pygame.draw.rect(screen, HP_GAIN if won else HP_LOSS, strip, 2)
        turn = self.env.metrics.turns_taken
        text(screen, (T["won"] if won else T["died"]).format(t=turn),
             (strip.left + 14, strip.top + 7), 14, TEXT, "semibold")
        text(screen, T["result_keys"], (strip.left + 14, strip.top + 27), 12, TEXT_SOFT)

    def status(self, screen, x: int, y: int, in_range: int) -> int:
        env = self.env
        rect = pygame.Rect(x, y, ui.INNER, 84)
        ui.card(screen, rect)
        left = x + 14
        text(screen, T["health"], (left, y + 12), 11, MUTED)
        hp = text(screen, str(env.hero_hp), (left, y + 28), 24, TEXT, "monobold")
        text(screen, f"/{env.PLAYER_MAX_HP}", (hp.right, hp.bottom - 4), 14, MUTED, "mono",
             "bottomleft")
        for index in range(env.PLAYER_MAX_HP):
            color = HP_LOSS if index < env.hero_hp else (47, 52, 58)
            pygame.draw.rect(screen, color, pygame.Rect(left + index * 13, y + 64, 11, 6),
                             border_radius=1)
        middle = x + 166
        text(screen, T["javelin"], (middle, y + 12), 11, MUTED)
        held = env.javelin_held
        text(screen, T["javelin_held"] if held else T["javelin_ground"], (middle, y + 30), 14, TEXT,
             "semibold")
        if held and in_range:
            text(screen, T["in_range"].format(n=in_range), (middle, y + 54), 12, ACCENT)
        right = x + 252
        text(screen, T["turn"], (right, y + 12), 11, MUTED)
        text(screen, str(env.metrics.turns_taken), (right, y + 28), 24, TEXT, "monobold")
        return rect.bottom

    def progress(self, screen, x: int, y: int) -> int:
        env, metrics = self.env, self.env.metrics
        rows = ((T["monsters"], metrics.monsters_slain, env._initial_killable_monsters),
                (T["treasures"], metrics.treasures_opened, env._initial_treasures),
                (T["potions"], metrics.potions_drunk, env._initial_potions))
        for name, done, total in rows:
            text(screen, name, (x, y + 7), 13, TEXT_SOFT, anchor="midleft")
            ui.bar(screen, pygame.Rect(x + 84, y + 5, ui.INNER - 84 - 50, 4),
                   done / total if total else 0)
            text(screen, f"{done}/{total}", (x + ui.INNER, y + 7), 12, TEXT, "mono", "midright")
            y += 22
        return y

    def legend_grid(self, screen, x: int, y: int) -> None:
        text(screen, T["legend"], (x, y), 12, MUTED)
        text(screen, T["legend_hide"], (x + ui.INNER, y), 12, MUTED, anchor="topright")
        y += 22
        names, notes = T["names"], T["legend_notes"]
        items = [("goblin", names["goblin"]), ("treasure", names["treasure"]),
                 ("wizard", names["wizard"]), ("potion", names["potion"]),
                 ("blob", names["blob"]), ("portal", notes["portal"]),
                 ("ogre", notes["ogre"]), ("trap", names["trap"]),
                 ("minitaur", notes["minitaur"]), ("exit", names["exit"])]
        for index, (kind, name) in enumerate(items):
            cx, cy = x + (index % 2) * (ui.INNER // 2), y + (index // 2) * 22
            mini_token(screen, kind, pygame.Rect(cx, cy, 18, 18))
            text(screen, name, (cx + 26, cy + 9), 12, TEXT_SOFT, anchor="midleft")


def mini_token(screen, kind: str, rect: pygame.Rect) -> None:
    """Kafel legendy w 18 px - te same ksztalty i kolory co na planszy."""

    if kind in MONSTER:
        glyph, color = MONSTER[kind]
        pygame.draw.rect(screen, color, rect, border_radius=4)
        if kind == "minitaur":
            pygame.draw.rect(screen, TEXT_SOFT, rect, 2, border_radius=4)
        text(screen, glyph, rect.center, 10, (255, 255, 255), "monobold", "center")
    elif kind == "treasure":
        pygame.draw.rect(screen, board.TREASURE, rect.inflate(-2, -4), border_radius=2)
        pygame.draw.rect(screen, board.TREASURE_INK, rect.inflate(-2, -4), 1, border_radius=2)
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
        self.persona, self.trial, self.speed = persona, trial, speed
        self.replay: Replay | None = None
        self.paused, self.elapsed = False, 0.0

    @property
    def env(self) -> MiniDungeon:
        return self.replay.env

    def sync(self) -> None:
        if self.replay is None:
            agents = [Agent(name, self.app.dataset(index))
                      for index, name in enumerate(self.app.sources.names())]
            start = self.app.sources.names().index("GP") if "GP" in self.app.sources.names() else 0
            self.replay = Replay(agents, self.persona, self.app.board_map(), self.trial)
            self.replay.agent = start
            self.replay.load()
        if self.replay.map_name != self.app.board_map():
            self.replay.pick("map_name", self.app.board_map())

    def trials(self) -> int:
        found = self.replay.agents[self.replay.agent].trials(self.replay.persona,
                                                             self.replay.map_name)
        return max(found, default=49) + 1

    def set_trial(self, step: int) -> None:
        self.replay.pick("trial", (self.replay.trial + step) % self.trials())

    def set_speed(self, factor: float) -> None:
        self.speed = min(max(self.speed * factor, 0.5), 64)

    def key(self, event) -> None:
        replay, back = self.replay, -1 if event.mod & pygame.KMOD_SHIFT else 1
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
            replay.cycle("agent", list(range(len(replay.agents))), back)
        elif event.key == pygame.K_p:
            replay.cycle("persona", list(PERSONA_NAMES), back)
        elif event.key == pygame.K_n:
            self.set_trial(back)
        elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
            self.set_speed(2)
        elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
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

    def draw(self, screen, hits: ui.Hits, x: int, y: int) -> None:
        replay, sources = self.replay, self.app.sources
        board.draw_board(screen, replay.env, trail=replay.path[:replay.cursor + 1])
        agent = replay.agents[replay.agent]
        if agent.dataset is None:
            self.app.board_message(screen, T["error_title"],
                                   T["error_body"].format(file=sources.items[replay.agent][1]),
                                   HP_LOSS)
        elif not replay.actions:
            self.app.board_message(screen, T["no_trace_title"], T["no_trace_body"].format(
                agent=agent.name, persona=T["persona_names"][replay.persona],
                map=replay.map_name, trial=replay.trial,
                file=trace_path_for(sources.items[replay.agent][1]).name), light=True)

        y = ui.picker_row(screen, hits, x, y, T["agent"], sources.names(), replay.agent,
                          lambda i: replay.pick("agent", i), "Tab") + 10
        shorts = [T["persona_short"][p] for p in PERSONA_NAMES]
        y = ui.picker_row(screen, hits, x, y, T["persona"], shorts,
                          PERSONA_NAMES.index(replay.persona),
                          lambda i: replay.pick("persona", PERSONA_NAMES[i]), "P") + 10
        half = (ui.INNER - 10) // 2
        ui.stepper(screen, hits, pygame.Rect(x, y, half, 34), T["map"], replay.map_name,
                   lambda: self.app.step_map(-1), lambda: self.app.step_map(1))
        ui.stepper(screen, hits, pygame.Rect(x + half + 10, y, half, 34), T["trial"],
                   f"{replay.trial} / {self.trials()}", lambda: self.set_trial(-1),
                   lambda: self.set_trial(1))
        y = self.timeline(screen, hits, x, y + 34 + 18) + 18
        y = self.stats(screen, x, y) + 18
        y = ui.label(screen, T["log"], x, y) + 4
        past = [entry for entry in replay.entries if entry[0] <= replay.cursor][::-1]
        upcoming = next((entry for entry in replay.entries if entry[0] > replay.cursor), None)
        entries = past
        if upcoming:
            turn, description, delta, color = upcoming
            entries = [(turn, T["next"].format(text=description), delta, color), *past]
        ui.log_list(screen, x, y, entries, 6, T["log_empty"], dim_first=upcoming is not None)
        ui.footer(screen, x, screen.get_height() - 18, [
            ("Spacja", T["keys"]["pause"]), ("← →", T["keys"]["step"]),
            ("Home", T["keys"]["start"]), ("N", T["keys"]["trial"]), ("[ ]", T["keys"]["map"])])

    def timeline(self, screen, hits: ui.Hits, x: int, y: int) -> int:
        replay = self.replay
        total = max(len(replay.actions), 1)
        rect = pygame.Rect(x, y, ui.INNER, 182)
        ui.card(screen, rect)
        left, width = x + 14, ui.INNER - 28
        turn = text(screen, str(replay.cursor), (left, y + 12), 22, TEXT, "monobold")
        text(screen, T["of_turns"].format(n=len(replay.actions)), (turn.right, turn.bottom - 5),
             13, MUTED, anchor="bottomleft")
        if replay.actions:
            outcome = {"win": (T["result_win"], HP_GAIN), "death": (T["result_death"], HP_LOSS),
                       "limit": (T["result_limit"], MUTED)}[replay.outcome]
            label = text(screen, outcome[0].format(n=len(replay.actions)),
                         (rect.right - 14, y + 20), 12, outcome[1], anchor="topright")
            pygame.draw.circle(screen, outcome[1], (label.left - 8, label.centery), 4)
        track = pygame.Rect(left, y + 50, width, 26)
        pygame.draw.line(screen, (51, 56, 63), (track.left, track.centery),
                         (track.right, track.centery), 2)
        played = track.left + round(width * replay.cursor / total)
        pygame.draw.line(screen, TEXT, (track.left, track.centery), (played, track.centery), 2)
        for tick_turn, kind in replay.ticks:
            tx = track.left + round(width * tick_turn / total)
            pygame.draw.rect(screen, TICK_COLORS[kind], pygame.Rect(tx - 1, track.top + 4, 3, 18),
                             border_radius=1)
        pygame.draw.rect(screen, (255, 255, 255), pygame.Rect(played - 2, track.top + 3, 4, 20),
                         border_radius=2)

        def seek(_track=track, _total=total) -> None:
            fraction = (pygame.mouse.get_pos()[0] - _track.left) / _track.width
            replay.seek(round(min(max(fraction, 0), 1) * len(replay.actions)))

        hits.add(track, seek)
        legend_x = left
        for kind, color in TICK_COLORS.items():
            pygame.draw.rect(screen, color, pygame.Rect(legend_x, y + 86, 3, 10))
            legend_x = text(screen, T["ticks"][kind], (legend_x + 8, y + 84), 11, MUTED).right + 12
        buttons = (("first", lambda: replay.seek(0)),
                   ("back", lambda: replay.seek(replay.cursor - 1)),
                   ("play", self.toggle), ("forward", replay.advance),
                   ("last", lambda: replay.seek(len(replay.actions))))
        for index, (icon, action) in enumerate(buttons):
            button = pygame.Rect(left + index * 44, y + 106, 38, 32)
            active = icon == "play"
            pygame.draw.rect(screen, TEXT if active else (34, 38, 43), button, border_radius=6)
            if not active:
                pygame.draw.rect(screen, (51, 56, 63), button, 1, border_radius=6)
            transport_icon(screen, icon if not (active and not self.paused) else "pause",
                           button.center, BG if active else TEXT)
            hits.add(button, action)
        row = y + 150
        text(screen, T["tempo"], (left, row + 10), 12, MUTED, anchor="midleft")
        minus = keycap(screen, (left + 64, row), "-")
        hits.add(pygame.Rect(left + 64, row, minus, 19), lambda: self.set_speed(0.5))
        speed = text(screen, T["speed"].format(v=f"{self.speed:g}"), (left + 64 + minus + 10,
                                                                     row + 10),
                     12, TEXT, "mono", "midleft")
        plus = keycap(screen, (speed.right + 10, row), "+")
        hits.add(pygame.Rect(speed.right + 10, row, plus, 19), lambda: self.set_speed(2))
        return rect.bottom

    def toggle(self) -> None:
        if self.replay.cursor >= len(self.replay.actions):
            self.replay.seek(0)
        self.paused = not self.paused

    def stats(self, screen, x: int, y: int) -> int:
        env = self.replay.env
        metrics = env.metrics
        cells = ((T["health"], f"{env.hero_hp}/{env.PLAYER_MAX_HP}"),
                 (T["monsters"], f"{metrics.monsters_slain}/{env._initial_killable_monsters}"),
                 (T["treasures"], f"{metrics.treasures_opened}/{env._initial_treasures}"),
                 (T["potions"], f"{metrics.potions_drunk}/{env._initial_potions}"))
        for index, (name, value) in enumerate(cells):
            cx = x + index * (ui.INNER // 4)
            text(screen, name, (cx, y), 11, MUTED)
            text(screen, value, (cx, y + 16), 16, TEXT, "monobold")
        return y + 40


def transport_icon(screen, icon: str, center, color) -> None:
    x, y = center
    if icon == "pause":
        pygame.draw.rect(screen, color, pygame.Rect(x - 5, y - 6, 4, 12))
        pygame.draw.rect(screen, color, pygame.Rect(x + 1, y - 6, 4, 12))
        return
    left = icon in ("first", "back")
    tip = -6 if left else 6
    pygame.draw.polygon(screen, color, [(x + tip, y), (x - tip, y - 6), (x - tip, y + 6)])
    if icon in ("first", "last"):
        bar = x - 8 if left else x + 6
        pygame.draw.rect(screen, color, pygame.Rect(bar, y - 6, 2, 12))


class HeatMode:
    def __init__(self, app: App, persona: str | None, scale: str) -> None:
        self.app = app
        self.agent = app.sources.names().index("GP") if "GP" in app.sources.names() else 0
        self.persona = persona or heatmap.ALL_PERSONAS
        self.scale = scale
        self.pinned = None
        self.toast: tuple[str, float] | None = None
        self.environments: dict[str, MiniDungeon] = {}

    @property
    def env(self) -> MiniDungeon:
        name = self.app.board_map()
        if name not in self.environments:
            self.environments[name] = MiniDungeon(MD2_BENCHMARK_DIR / f"{name}.txt")
        return self.environments[name]

    def sync(self) -> None:
        self.app.dataset(self.agent)

    def key(self, event) -> None:
        back = -1 if event.mod & pygame.KMOD_SHIFT else 1
        if event.key in heatmap.MAP_KEYS and heatmap.MAP_KEYS[event.key] < len(MAPS):
            self.app.map_name = MAPS[heatmap.MAP_KEYS[event.key]]
        elif event.key == pygame.K_a:
            self.agent = (self.agent + back) % len(self.app.sources.items)
        elif event.key == pygame.K_p:
            rows = heatmap.PERSONA_ROWS
            self.persona = rows[(rows.index(self.persona) + back) % len(rows)]
        elif event.key == pygame.K_s:
            scales = heatmap.SCALES
            self.scale = scales[(scales.index(self.scale) + back) % len(scales)]
        elif event.key == pygame.K_e:
            self.export()

    def click(self, pos) -> None:
        cell = heatmap.hovered_cell(pos, self.env)
        if cell is not None:
            self.pinned = None if cell == self.pinned else cell

    def update(self, _: float) -> None:
        pass

    def export(self) -> None:
        folder = RESULTS_DIR / "wykresy"
        folder.mkdir(parents=True, exist_ok=True)
        persona = "srednia" if self.persona == heatmap.ALL_PERSONAS else self.persona
        name = self.app.sources.names()[self.agent]
        path = folder / f"ekran_heatmapa_{name}_{persona}_{self.app.board_map()}.png"
        width, height = board.board_size(self.env)
        area = pygame.Rect(board.origin[0] - board.LABEL, board.origin[1] - board.LABEL,
                           width, height)
        pygame.image.save(self.app.screen.subsurface(area), str(path))
        self.toast = (T["saved"].format(file=path.name), time.monotonic() + 4)

    def draw(self, screen, hits: ui.Hits, x: int, y: int) -> None:
        env, sources = self.env, self.app.sources
        dataset = self.app.dataset(self.agent)
        map_name = self.app.board_map()
        heat, games = ({}, 0) if dataset is None else heatmap.selected_paths(
            dataset, map_name, self.persona)
        peak = max(heat.values(), default=0.0)
        tint = {cell: heatmap.heat_color(heatmap.normalized(value, peak, self.scale))
                for cell, value in heat.items()}
        hovered = heatmap.hovered_cell(pygame.mouse.get_pos(), env)
        cursor = self.pinned or hovered
        board.draw_board(screen, env, tint=tint, faded=True, highlight=cursor)
        agent_name = sources.names()[self.agent]
        persona_name = T["persona_names"][self.persona]
        if dataset is None:
            self.app.board_message(screen, T["error_title"],
                                   T["error_body"].format(file=sources.items[self.agent][1]),
                                   HP_LOSS)
        elif not games:
            self.app.board_message(screen, T["no_games_title"], T["no_games_body"].format(
                agent=agent_name, persona=persona_name, map=map_name), light=True)

        y = ui.picker_row(screen, hits, x, y, T["agent"], sources.names(), self.agent,
                          self.pick_agent, "A") + 10
        rows = heatmap.PERSONA_ROWS
        y = ui.picker_row(screen, hits, x, y, T["persona"], [T["persona_short"][p] for p in rows],
                          rows.index(self.persona), self.pick_persona, "P") + 10
        scales = heatmap.SCALES
        y = ui.picker_row(screen, hits, x, y, T["scale"], [T["scales"][s] for s in scales],
                          scales.index(self.scale), self.pick_scale, "S") + 18
        y = self.scale_card(screen, x, y, map_name, games, heat, peak, cursor) + 18
        if dataset is not None:
            self.table(screen, x, y, dataset, agent_name, map_name)
        if self.toast and time.monotonic() < self.toast[1]:
            text(screen, self.toast[0], (x, screen.get_height() - 18 - 26 - 22), 12, HP_GAIN)
        ui.footer(screen, x, screen.get_height() - 18, [
            ("[ ]", T["keys"]["map"]), ("klik", T["keys"]["tile"]), ("E", T["keys"]["export"])])

    def pick_agent(self, index: int) -> None:
        self.agent = index

    def pick_persona(self, index: int) -> None:
        self.persona = heatmap.PERSONA_ROWS[index]

    def pick_scale(self, index: int) -> None:
        self.scale = heatmap.SCALES[index]

    def scale_card(self, screen, x, y, map_name, games, heat, peak, cursor) -> int:
        rect = pygame.Rect(x, y, ui.INNER, 120)
        ui.card(screen, rect)
        left, width = x + 14, ui.INNER - 28
        text(screen, T["heat_info"].format(map=map_name, games=games, cells=len(heat)),
             (left, y + 12), 12, MUTED)
        step = width / 10
        for index in range(10):
            swatch = pygame.Rect(round(left + index * step), y + 34, round(step) + 1, 12)
            pygame.draw.rect(screen, heatmap.heat_color(index / 9), swatch)
        text(screen, "> 0", (left, y + 52), 11, TEXT_SOFT, "mono")
        text(screen, T["heat_scale"].format(scale=T["scales"][self.scale]),
             (rect.centerx, y + 52), 11, MUTED, anchor="midtop")
        text(screen, f"{peak:.1f}".replace(".", ","), (left + width, y + 52), 11, TEXT_SOFT,
             "mono", "topright")
        pygame.draw.line(screen, LINE, (left, y + 76), (left + width, y + 76))
        text(screen, T["cursor"], (left, y + 98), 11, MUTED, anchor="midleft")
        if cursor is None:
            text(screen, T["cursor_hint"], (left + 52, y + 98), 12, TEXT_SOFT, anchor="midleft")
        else:
            label = text(screen, f"({cursor[0]}, {cursor[1]})", (left + 52, y + 98), 13, TEXT,
                         "mono", "midleft")
            thing = self.env.objects.get(cursor)
            if thing:
                text(screen, T["names"].get(thing, thing), (label.right + 10, y + 98), 13,
                     TEXT_SOFT, anchor="midleft")
            value = heat.get(cursor, 0.0)
            reading = (T["per_game"].format(v=f"{value:.1f}".replace(".", ","))
                       if value else T["unvisited"])
            text(screen, reading, (left + width, y + 98), 13, TEXT, "monobold", "midright")
        return rect.bottom

    def table(self, screen, x: int, y: int, dataset, agent_name: str, map_name: str) -> None:
        text(screen, T["table_title"].format(agent=agent_name, map=map_name), (x, y), 12, MUTED)
        y += 24
        columns = T["columns"]
        # prawe krawedzie kolumn: nazwa persony, piec procentow, tury (do trzech cyfr)
        edges = [x + 120 + 32 * (index + 1) for index in range(5)] + [x + ui.INNER]
        text(screen, columns[0], (x, y), 12, MUTED)
        for edge, column in zip(edges, columns[1:], strict=True):
            text(screen, column, (edge, y), 12, MUTED, anchor="topright")
        y += 20
        for persona in heatmap.PERSONA_ROWS:
            row = pygame.Rect(x - 6, y - 2, ui.INNER + 12, 26)
            shown = persona == self.persona
            if shown:
                pygame.draw.rect(screen, LINE, row, border_radius=4)
            pygame.draw.line(screen, LINE, row.topleft, row.topright)
            color = (255, 255, 255) if shown else TEXT_SOFT
            text(screen, T["persona_names"][persona], (x, y + 11), 12, color,
                 "semibold" if shown else "sans", "midleft")
            values = heatmap.stat_text(dataset, map_name, persona)
            turns = dataset.stats.get((map_name, persona), {}).get("turns")
            values = [*values[:5], "-" if turns is None else f"{turns:.0f}"]
            for edge, value in zip(edges, values, strict=True):
                text(screen, value, (edge, y + 11), 12, color, "mono", "midright")
            y += 26


class App:
    def __init__(self, start: str, sources: Sources, map_name: str, play: dict, replay: dict,
                 heat: dict, fps: int) -> None:
        self.mode_name, self.sources, self.map_name, self.fps = start, sources, map_name, fps
        self.factories = {"play": lambda: PlayMode(self, **play),
                          "replay": lambda: ReplayMode(self, **replay),
                          "heat": lambda: HeatMode(self, **heat)}
        self.modes: dict[str, object] = {}
        self.screen = None
        self.hits = ui.Hits()

    def mode(self):
        if self.mode_name not in self.modes:
            self.modes[self.mode_name] = self.factories[self.mode_name]()
        return self.modes[self.mode_name]

    def board_map(self) -> str:
        """Mapa dla trybow ze sladami - tylko z benchmarku."""

        return self.map_name if self.map_name in MAPS else MAPS[0]

    def step_map(self, step: int) -> None:
        index = MAPS.index(self.board_map())
        self.map_name = MAPS[(index + step) % len(MAPS)]

    def dataset(self, index: int) -> heatmap.Dataset | None:
        if index not in self.sources.cache:
            if not self.sources.available(index):
                self.sources.cache[index] = None
            else:
                path = self.sources.items[index][1]
                self.loading(trace_path_for(path).name)
                self.sources.cache[index] = heatmap.load_dataset(path)
        return self.sources.cache[index]

    def loading(self, file: str) -> None:
        if self.screen is None:
            return
        self.board_message(self.screen, T["loading_title"], T["loading_body"].format(file=file))
        pygame.display.flip()

    def board_message(self, screen, title: str, body: str, border=LINE, light=False) -> None:
        panel = screen.get_width() - ui.SIDEBAR_WIDTH
        rect = pygame.Rect(0, 0, min(330, panel - 40), 150)
        rect.center = (panel // 2, screen.get_height() // 2)
        ui.message_card(screen, rect, title, body, border, light)

    def map_header(self, screen, hits: ui.Hits, x: int, y: int, env: MiniDungeon) -> int:
        ui.stepper(screen, hits, pygame.Rect(x, y, ui.INNER, 36), T["map"], env.map_path.stem,
                   lambda: self.step_map(-1), lambda: self.step_map(1), 16)
        portals = len(set(board.portal_numbers(env).values()))
        portal_text = (T["portals_0"] if not portals else T["portals_1"] if portals == 1
                       else T["portals_n"].format(n=portals))
        info = T["map_info"].format(w=env.width, h=env.height,
                                    monsters=env._initial_killable_monsters,
                                    treasures=env._initial_treasures, potions=env._initial_potions,
                                    portals=portal_text)
        trained = env.map_path.stem in TRAINING_MAP_NAMES
        info += " · " + (T["map_train"] if trained else T["map_test"])
        return ui.wrapped(screen, info, x, y + 44, ui.INNER, 12, MUTED) + 12

    def layout(self, env: MiniDungeon) -> tuple[int, int]:
        width, height = board.board_size(env)
        panel = max(MIN_PANEL, width + 28)
        size = (panel + ui.SIDEBAR_WIDTH, max(MIN_HEIGHT, height + 44))
        board.place((panel - width) // 2, (size[1] - height) // 2)
        return size

    def run(self) -> None:
        clock = pygame.time.Clock()
        self.screen = pygame.display.set_mode((MIN_PANEL + ui.SIDEBAR_WIDTH, MIN_HEIGHT))
        while True:
            mode = self.mode()
            mode.sync()
            size = self.layout(mode.env)
            if size != self.screen.get_size():
                self.screen = pygame.display.set_mode(size)
            pygame.display.set_caption(
                f"MiniDungeons 2 · {T['tab_' + self.mode_name]} · {mode.env.map_path.stem}")
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN
                                                 and event.key in (pygame.K_ESCAPE, pygame.K_q)):
                    return
                self.handle(event)
            self.mode().update(clock.tick(self.fps) / 1000)
            self.draw()
            pygame.display.flip()

    def handle(self, event) -> None:
        if event.type == pygame.KEYDOWN:
            if event.key in MODE_KEYS:
                self.mode_name = MODE_KEYS[event.key]
            elif event.key in (pygame.K_LEFTBRACKET, pygame.K_m):
                self.step_map(-1 if event.key == pygame.K_LEFTBRACKET else 1)
            elif event.key == pygame.K_RIGHTBRACKET:
                self.step_map(1)
            else:
                self.mode().key(event)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if not self.hits.click(event.pos):
                self.mode().click(event.pos)

    def draw(self) -> None:
        screen, mode = self.screen, self.mode()
        mode.sync()
        self.layout(mode.env)
        screen.fill(BG)
        left = screen.get_width() - ui.SIDEBAR_WIDTH
        pygame.draw.rect(screen, PANEL, pygame.Rect(left, 0, ui.SIDEBAR_WIDTH, screen.get_height()))
        pygame.draw.line(screen, LINE, (left, 0), (left, screen.get_height()))
        self.hits = ui.Hits()
        x = left + ui.PAD
        ui.segmented(screen, self.hits, pygame.Rect(x, 20, ui.INNER, 36),
                     [T["tab_" + name] for name in MODES], MODES.index(self.mode_name),
                     self.pick_mode, ["F1", "F2", "F3"])
        mode.draw(screen, self.hits, x, 74)

    def pick_mode(self, index: int) -> None:
        self.mode_name = MODES[index]


def run_app(start: str, *, results: list[Path] | None = None, map_path: Path | None = None,
            map_name: str | None = None, persona: str | None = None, trial: int = 0,
            speed: float = 6.0, scale: str = "log", rules: Path | None = None,
            portal_pairs: Path | None = None, fps: int = board.FPS) -> None:
    name = map_path.stem if map_path else map_name or "map02"
    app = App(start, Sources(results), name,
              play={"map_path": map_path, "rules": rules, "portal_pairs": portal_pairs},
              replay={"persona": persona if persona in PERSONA_NAMES else "runner",
                      "trial": trial, "speed": speed},
              heat={"persona": persona, "scale": scale}, fps=fps)
    pygame.init()
    try:
        app.run()
    finally:
        pygame.quit()


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=MODES, default="play")
    parser.add_argument("--map", default="map02", help="np. map04")
    parser.add_argument("--results", nargs="+", type=Path, default=None)
    args = parser.parse_args(argv)
    run_app(args.mode, map_name=args.map, results=args.results)


if __name__ == "__main__":
    main()
