"""Okno z trzema trybami: kazdy klikalny element cos robi, stany bledu nie wywracaja okna."""

import csv
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

try:
    import pygame
    from src.minidungeons.domain import MiniDungeon
    from src.minidungeons.frontend import app as A
    from src.minidungeons.infrastructure.paths import MD2_BENCHMARK_DIR

    # te same obiekty modulow, ktorych uzywa okno (importuje je jako `minidungeons...`)
    board, ui = A.board, A.ui
    from src.minidungeons.infrastructure.traces import trace_record, write_trace
except (ImportError, SystemExit):  # brak pygame-ce, czyli brak extras "gui"
    A = None


def write_results(folder: Path, name: str, games: list[tuple[str, str, int, list]]) -> Path:
    """CSV z wynikami i slady obok, z partii odegranych na prawdziwym silniku."""

    csv_path = folder / f"{name}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle, \
            (folder / f"{name}_paths.jsonl").open("w", encoding="utf-8") as traces:
        writer = csv.DictWriter(handle, fieldnames=[
            "persona", "map", "trial", "win", "monster_ratio", "potion_ratio", "treasure_ratio",
            "interactive_ratio", "health_left", "turns"])
        writer.writeheader()
        for persona, map_name, trial, actions in games:
            env = MiniDungeon(MD2_BENCHMARK_DIR / f"{map_name}.txt")
            path = [env.hero_position]
            for action in actions:
                env.step(action)
                path.append(env.hero_position)
            metrics = env.metric_values()
            writer.writerow({"persona": persona, "map": map_name, "trial": trial,
                             "win": int(env.outcome == "exit"), "health_left": env.hero_hp,
                             "turns": env.metrics.turns_taken,
                             **{k: metrics[k] for k in ("monster_ratio", "potion_ratio",
                                                       "treasure_ratio", "interactive_ratio")}})
            write_trace(traces, trace_record(persona=persona, map_name=map_name, trial=trial,
                                             actions=actions, path=path, from_tree=None))
    return csv_path


def random_game(map_name: str, seed: int, length: int = 40) -> list:
    env, rng, actions = MiniDungeon(MD2_BENCHMARK_DIR / f"{map_name}.txt"), random.Random(seed), []
    while not env.done and len(actions) < length:
        action = rng.choice(env.legal_actions())
        env.step(action)
        actions.append(action)
    return actions


@unittest.skipIf(A is None, "wymaga pygame-ce (pip install -e .[gui])")
class AppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pygame.init()
        cls.folder = tempfile.TemporaryDirectory()
        folder = Path(cls.folder.name)
        games = [(persona, "map02", trial, random_game("map02", trial))
                 for persona in ("runner", "completionist") for trial in range(3)]
        cls.results = [write_results(folder, "ucb1_test", games),
                       write_results(folder, "ours_test", games),
                       folder / "ppo_brak.csv"]  # agent bez pliku: stan bledu

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()
        pygame.quit()

    def make_app(self, start: str) -> "A.App":
        app = A.App(start, A.Sources(self.results), "map02",
                    play={"map_path": None, "rules": None, "portal_pairs": None},
                    replay={"persona": "completionist", "trial": 1, "speed": 6.0},
                    heat={"persona": None, "scale": "log"}, fps=60)
        app.screen = pygame.display.set_mode((760, 780))
        return app

    def frame(self, app) -> None:
        mode = app.mode()
        mode.sync()
        size = app.layout(mode.game)
        if size != app.screen.get_size():
            app.screen = pygame.display.set_mode(size)
        app.draw()

    def key(self, app, key, mod=0) -> None:
        app.handle(pygame.event.Event(pygame.KEYDOWN, key=key, mod=mod))
        self.frame(app)

    def test_tabs_switch_modes(self):
        app = self.make_app("play")
        self.frame(app)
        for index, name in enumerate(A.MODES):
            _, action = app.hits.areas[index]
            action()
            self.frame(app)
            self.assertEqual(name, app.mode_name)

    def test_function_keys_switch_modes_and_keep_the_map(self):
        app = self.make_app("play")
        self.frame(app)
        self.key(app, pygame.K_RIGHTBRACKET)
        self.assertEqual("map03", app.map_name)
        for key, name in ((pygame.K_F3, "heat"), (pygame.K_F2, "replay"), (pygame.K_F1, "play")):
            self.key(app, key)
            self.assertEqual(name, app.mode_name)
            self.assertEqual("map03", app.mode().game.map_path.stem)

    def test_every_control_in_every_mode_does_something_without_crashing(self):
        """Klikniecie kazdego zarejestrowanego obszaru po kolei, z nowa klatka po kazdym."""

        for start in A.MODES:
            app = self.make_app(start)
            self.frame(app)
            count = len(app.hits.areas)
            self.assertGreater(count, 3, msg=start)
            for index in range(count):
                app.mode_name = start
                self.frame(app)
                if index < len(app.hits.areas):
                    with mock.patch.object(A.pygame.mouse, "get_pos",
                                           return_value=app.hits.areas[index][0].center):
                        app.hits.areas[index][1]()
                    self.frame(app)

    def test_play_moves_undoes_and_restarts(self):
        app = self.make_app("play")
        self.frame(app)
        play = app.mode()
        start = play.game.hero_position
        self.key(app, pygame.K_w)
        self.assertNotEqual(start, play.game.hero_position)
        self.assertEqual(1, play.game.metrics.turns_taken)
        self.key(app, pygame.K_z)
        self.assertEqual(start, play.game.hero_position)
        self.assertEqual(0, play.game.metrics.turns_taken)
        self.key(app, pygame.K_w)
        self.key(app, pygame.K_r)
        self.assertEqual(0, play.game.metrics.turns_taken)
        self.assertEqual([], play.log)

    def test_click_on_a_legal_target_throws_the_javelin(self):
        app = self.make_app("play")
        self.frame(app)
        play = app.mode()
        targets = board.throw_targets(play.game)
        while not targets:
            play.step(random.Random(len(play.history)).choice(
                [a for a in play.game.legal_actions() if a.kind == "move"]))
            targets = board.throw_targets(play.game)
        cell = next(iter(targets))
        app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1,
                                      pos=board.cell_center(cell)))
        self.assertFalse(play.game.javelin_held)

    def test_keyboard_aims_and_throws_without_a_mouse(self):
        app = self.make_app("play")
        self.frame(app)
        play = app.mode()
        rng = random.Random(3)
        while not board.throw_targets(play.game):
            play.step(rng.choice([a for a in play.game.legal_actions() if a.kind == "move"]))
        self.key(app, pygame.K_t)
        self.assertIn(play.aim, board.throw_targets(play.game))
        self.key(app, pygame.K_RETURN)
        self.assertFalse(play.game.javelin_held)
        self.assertIsNone(play.aim)

    def test_replay_steps_seeks_and_reports_missing_data(self):
        app = self.make_app("replay")
        self.frame(app)
        mode = app.mode()
        self.assertTrue(mode.replay.actions)
        self.key(app, pygame.K_RIGHT)
        self.assertEqual(1, mode.replay.cursor)
        self.key(app, pygame.K_END)
        self.assertEqual(len(mode.replay.actions), mode.replay.cursor)
        self.key(app, pygame.K_HOME)
        self.assertEqual(0, mode.replay.cursor)
        mode.replay.pick("agent", 2)  # brak pliku
        self.frame(app)
        self.assertIsNone(mode.replay.agents[2].dataset)
        mode.replay.pick("agent", 0)
        mode.replay.pick("persona", "monster_killer")  # brak takich partii
        self.frame(app)
        self.assertEqual([], mode.replay.actions)

    def test_heat_pins_a_tile_and_exports_png(self):
        app = self.make_app("heat")
        self.frame(app)
        mode = app.mode()
        floor = next((r, c) for r in range(mode.game.height) for c in range(mode.game.width)
                     if mode.game.terrain[r][c] != "#")
        app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1,
                                      pos=board.cell_center(floor)))
        self.assertEqual(floor, mode.pinned)
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(A, "RESULTS_DIR", Path(folder)):
            self.key(app, pygame.K_e)
            self.assertEqual(1, len(list((Path(folder) / "wykresy").glob("*.png"))))
        for key in (pygame.K_a, pygame.K_p, pygame.K_s, pygame.K_5):
            self.key(app, key)
        self.assertEqual("map05", app.map_name)

    def test_long_labels_fit_the_sidebar(self):
        pygame.font.init()
        for name in A.TEXTS["persona_names"].values():
            self.assertLess(board.font(12, "semibold").size(name)[0], 120, msg=name)
        for name in A.TEXTS["legend_notes"].values():
            self.assertLess(board.font(12).size(name)[0] + 26, ui.INNER // 2 + 30, msg=name)


if __name__ == "__main__":
    unittest.main()
