"""Srodowisko Gymnasium dla MiniDungeons 2: PPO gra w te sama gre co MCTS.

Nagroda to przyrost utility persony (eq. 2-5) w konwencji MCTS (PE = 1 - dystans BFS
do wyjscia / maks, portale wedlug `pe_portals`, IC wedlug `ic_mode`), wiec suma nagrod
w epizodzie to `U(koniec) - U(start)`, czyli fitness GP z dokladnoscia do stalej mapy.

Obserwacja to wycinek `EGO`x`EGO` (uint8) wysrodkowany na bohaterze: widac z niego cala
mape, a pole obok bohatera jest zawsze w tym samym miejscu tensora, wiec siec uczy sie
regul ruchu, a nie tras na konkretnych mapach. Z tego samego powodu rzut oszczepem
celuje w pole wzgledem bohatera (`MOVE_ACTIONS + i*EGO + j`), a nie w numer NPC.
"""

from __future__ import annotations

import os
import tempfile
from collections import deque
from pathlib import Path
from typing import Any, ClassVar, NamedTuple

import gymnasium as gym
import numpy as np

from minidungeons.domain.engine import (
    DIRECTION_DELTA,
    WALL,
    Action,
    MiniDungeon,
    generated_seed,
    offset,
    read_map,
)
from minidungeons.domain.gp_fitness import TRAINING_MAP_NAMES
from minidungeons.domain.md2_search import STANDARD
from minidungeons.domain.personas import PERSONA_NAMES, utility_from_metrics
from minidungeons.domain.splits import RESERVED, SEED_LIMIT
from minidungeons.infrastructure.paths import MD2_BENCHMARK_DIR

Cell = tuple[int, int]
RADIUS = 19  # mapa ma najwyzej 20 pol w kazdym kierunku (takze po transpozycji)
EGO = 2 * RADIUS + 1
TOP = 255  # wartosc "obecnosci" w uint8
GENERATED_CACHE = 64
DIRECTIONS = tuple(DIRECTION_DELTA)  # N, E, S, W - indeksy akcji 0-3
MOVE_ACTIONS = len(DIRECTIONS)
SYMMETRIES = ("", "v", "h", "vh", "t", "tv", "th", "tvh")

NPC_CHANNELS = ("goblin", "wizard", "blob", "ogre", "minitaur")
OBJECT_CHANNELS = ("exit", "treasure", "potion", "portal", "trap")
# wartosc 1 = obecnosc; blob = sila/3, ogre = HP/2, minitaur_stun = ogluszenie/3,
# proximity = PE pola (kompas do wyjscia), hero_hp i javelin_held wypelniaja cala plansze
# poza mapa = sciana; bohater zawsze w srodku, wiec bez kanalu
CHANNELS = (
    "wall",
    *OBJECT_CHANNELS,
    *NPC_CHANNELS,
    "minitaur_stun",
    "javelin",
    "proximity",
    "hero_hp",
    "javelin_held",
)
COMPASS = ("to_monster", "to_treasure", "to_potion")
PERSONA_METRIC = {
    "monster_killer": "monster_ratio",
    "treasure_collector": "treasure_ratio",
    "completionist": "interactive_ratio",
}


class _Level(NamedTuple):
    game: MiniDungeon
    board: np.ndarray  # kanaly statyczne (sciany, proximity) z marginesem RADIUS wokol mapy
    distances: dict[Cell, int]  # dystans BFS do wyjscia
    span: int  # najwiekszy z `distances`


class MiniDungeonsEnv(gym.Env[np.ndarray, int]):
    metadata: ClassVar[dict[str, Any]] = {"render_modes": ["ansi"]}

    def __init__(
        self,
        persona: str,
        maps: tuple[str, ...] = TRAINING_MAP_NAMES,
        *,
        max_steps: int = 500,
        pe_portals: str = STANDARD["pe_portals"],
        ic_mode: str = STANDARD["ic_mode"],
        win_bonus: float = 0.0,
        bonus: str = "flat",
        augment: bool = False,
        max_wait: int | None = None,
        shield: int = 0,
        compass: bool = False,
        generated: float = 0.0,
        rules_path: str | Path | None = None,
        render_mode: str | None = None,
    ) -> None:
        """Jedna persona; mapa losowana z `maps` przy kazdym `reset()` (albo `options["map"]`).

        win_bonus: nagroda za wejscie na wyjscie. Utility z ciaglym PE prawie nie odroznia
            stania obok wyjscia od wygranej; MCTS wygrywa tylko dlatego, ze protokol konczy
            gre na pierwszym wezle z wyjsciem.
        bonus: "persona" mnozy `win_bonus` przez metryke persony w chwili wyjscia
            (MS, TO, IC; runner bez zmian), zeby persona chciala i wyjsc, i zbierac.
        augment: losowa symetria mapy treningowej (8 ukladow), bez siegania do map testowych.
        generated: udzial map z `domain/mapgen.py` (nazwa `genN`, N = ziarno) w losowaniu.
        rules_path: inny plik regul gry (np. wariant w analizie wrazliwosci).
        max_wait: maska petli bez postepu (patrz `_mask_loops`); None ja wylacza.
        shield: zaslania akcje, po ktorych bohater ginie w kazdej kontynuacji krotszej niz
            `shield` ruchow (plytkie przeszukanie modelem gry jak w MCTS); 0 ja wylacza.
        compass: kanaly `COMPASS` - odleglosc BFS do najblizszego potwora do zabicia,
            skarbu i mikstury w skali PE (to, czym `proximity` jest dla wyjscia).
        """
        if persona not in PERSONA_NAMES:
            raise ValueError(f"Nieznana persona {persona!r}; mam: {PERSONA_NAMES}")
        if pe_portals not in ("on", "off"):
            raise ValueError(f"pe_portals musi byc 'on' albo 'off', jest {pe_portals!r}")
        if ic_mode not in ("mean3", "combined"):
            raise ValueError(f"ic_mode musi byc 'mean3' albo 'combined', jest {ic_mode!r}")
        if bonus not in ("flat", "persona"):
            raise ValueError(f"bonus musi byc 'flat' albo 'persona', jest {bonus!r}")
        if shield < 0:
            raise ValueError("shield musi byc nieujemne")
        if max_steps < 1:
            raise ValueError("max_steps musi wynosic co najmniej 1")
        self.persona = persona
        self.map_names = tuple(maps)
        self.max_steps = max_steps
        self.pe_portals = pe_portals
        self.ic_mode = ic_mode
        self.win_bonus = win_bonus
        self.bonus = bonus
        self.augment = augment
        self.max_wait = max_wait
        self.shield = shield
        self.compass = compass
        self.rules_path = rules_path
        self.generated = generated
        self.render_mode = render_mode
        self.channels = CHANNELS + (COMPASS if compass else ())
        self.channel = {name: index for index, name in enumerate(self.channels)}
        self.observation_space = gym.spaces.Box(
            0, TOP, shape=(len(self.channels), EGO, EGO), dtype=np.uint8
        )
        self.action_count = MOVE_ACTIONS + EGO * EGO
        self.action_space = gym.spaces.Discrete(self.action_count)
        self._levels: dict[str, _Level] = {}
        self.env: MiniDungeon | None = None
        self.map_name: str | None = None
        self._utility = 0.0
        # pamiec maski petli: skad bohater przyszedl, ile razy z rzedu wrocil
        # i stany swiata od ostatniego postepu -> tura ostatniej wizyty
        self._came_from: Cell | None = None
        self._waited = 0
        self._seen: dict[tuple, int] = {}
        self._mask: np.ndarray | None = None
        self._children: dict[int, MiniDungeon] = {}  # akcja -> stan po niej, liczony przez maske
        # kroki modelu gry poza sama partia (tarcza i maska petli), narastajaco przez epizody
        self.model_steps = 0

    # --- API Gymnasium ---

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        name = (options or {}).get("map")
        if name is None:
            name = self._draw_map_name()
        game = self._level(name).game
        game.reset()
        self.env = game
        self.map_name = name
        self._utility = self.utility()
        self._came_from = None
        self._waited = 0
        self._seen = {self._world(): game.metrics.turns_taken}
        self._mask = None
        self._children = {}
        return self._observation(), self._info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        position = self._require_env().hero_position
        progress = self._progress()
        game = self._apply(int(action))
        self._remember_visit(position, progress)
        utility = self.utility()
        reward = utility - self._utility
        self._utility = utility
        if game.metrics.reached_exit:
            reward += self.win_bonus * self._bonus_share()
        terminated = game.done
        truncated = not terminated and game.metrics.turns_taken >= self.max_steps
        return self._observation(), float(reward), terminated, truncated, self._info()

    def action_masks(self) -> np.ndarray:
        """Maska legalnych akcji dla `sb3_contrib.MaskablePPO`."""

        if self.env is None:
            return np.zeros(self.action_count, dtype=bool)
        if self._mask is None:
            mask = np.zeros(self.action_count, dtype=bool)
            for action in self.env.legal_actions():
                mask[self.encode(action)] = True
            if self.shield and mask.sum() > 1:
                mask = self._mask_deaths(mask)
            if self.max_wait is not None and mask.sum() > 1:
                mask = self._mask_loops(mask)
            self._mask = mask
        return self._mask

    def render(self) -> str | None:
        if self.render_mode == "ansi" and self.env is not None:
            return self.env.render()
        return None

    # --- akcje ---

    def encode(self, action: Action) -> int:
        if action.kind == "move":
            return DIRECTIONS.index(action.direction or "")
        row, column = self._require_env().npcs[int(action.target_id or 0)].position
        top, left = self._origin()
        return MOVE_ACTIONS + (row - top) * EGO + (column - left)

    def decode(self, index: int) -> Action:
        if not 0 <= index < self.action_count:
            raise ValueError(f"Akcja {index} poza zakresem 0..{self.action_count - 1}")
        if index < MOVE_ACTIONS:
            return Action.move(DIRECTIONS[index])
        top, left = self._origin()
        row, column = divmod(index - MOVE_ACTIONS, EGO)
        target = (row + top, column + left)
        # przy dwoch NPC na jednym polu (nie powinno sie zdarzac) cel o nizszym numerze
        for npc in sorted(self._require_env().npcs.values(), key=lambda other: other.npc_id):
            if npc.position == target:
                return Action.throw(npc.npc_id)
        raise ValueError(f"Rzut w pole {target} bez NPC")

    def _origin(self) -> Cell:
        """Pole mapy w lewym gornym rogu obserwacji."""

        row, column = self._require_env().hero_position
        return row - RADIUS, column - RADIUS

    def _apply(self, action: int) -> MiniDungeon:
        child = self._children.get(action)
        if child is None:
            self._require_env().step(self.decode(action))
        else:
            self.env = child
            self.model_steps -= 1  # ten krok to juz ruch w partii, nie podglad
        self._mask = None
        self._children = {}
        return self._require_env()

    def _child(self, action: int) -> MiniDungeon:
        child = self._children.get(action)
        if child is None:
            child = self._require_env().clone()
            child.step(self.decode(action))
            self.model_steps += 1
            self._children[action] = child
        return child

    # --- maski: tarcza i petle ---

    def _mask_deaths(self, mask: np.ndarray) -> np.ndarray:
        """Gdy zginac trzeba w kazdym wariancie, zostaja wszystkie akcje."""

        safe = mask.copy()
        for action in map(int, np.flatnonzero(mask)):
            safe[action] = self._survives(self._child(action), self.shield - 1)
        return safe if safe.any() else mask

    def _survives(self, game: MiniDungeon, depth: int) -> bool:
        if game.metrics.died:
            return False
        if depth == 0 or game.done:
            return True
        for action in game.legal_actions():
            child = game.clone()
            child.step(action)
            self.model_steps += 1
            if self._survives(child, depth - 1):
                return True
        return False

    def _mask_loops(self, mask: np.ndarray) -> np.ndarray:
        """Zaslania akcje prowadzace do stanu swiata odwiedzonego od ostatniego postepu.

        Gra jest deterministyczna, wiec powtorzony stan niczego nie daje, a stanow jest
        skonczenie wiele - kazda petla sie konczy. Gdy innych akcji nie ma, zostaja te do
        stanu odwiedzonego najdawniej (wyjscie ze slepego zaulka). Gra nie ma akcji
        "czekaj", wiec krok tam i z powrotem przy ruszajacych sie potworach jest nowym
        stanem i jest dozwolony, ale najwyzej `max_wait` razy z rzedu.
        """
        last_visit: dict[int, int] = {}  # akcja -> tura ostatniej wizyty w stanie po niej
        for action in map(int, np.flatnonzero(mask)):
            child = self._child(action)
            seen = None if child.done else self._seen.get(self._world(child))
            if seen is not None:
                last_visit[action] = seen
            elif self._waits_too_long(action):
                last_visit[action] = -1
        fresh = mask.copy()
        fresh[list(last_visit)] = False
        if fresh.any():
            return fresh
        oldest = min(last_visit.values())
        fresh[[action for action, turn in last_visit.items() if turn == oldest]] = True
        return fresh

    def _waits_too_long(self, action: int) -> bool:
        if action >= MOVE_ACTIONS or self._waited < (self.max_wait or 0):
            return False
        return offset(self._require_env().hero_position, DIRECTIONS[action]) == self._came_from

    def _remember_visit(self, previous_position: Cell, previous_progress: tuple) -> None:
        game = self._require_env()
        if previous_progress != self._progress():
            self._seen.clear()
        stepped_back = game.hero_position == self._came_from
        self._waited = self._waited + 1 if stepped_back and self._seen else 0
        self._came_from = previous_position
        self._seen[self._world()] = game.metrics.turns_taken

    def _world(self, game: MiniDungeon | None = None) -> tuple:
        if game is None:
            game = self._require_env()
        return game.state_key()[:6]  # bez licznikow tur i krokow, ktore rosna zawsze

    def _progress(self) -> tuple:
        """Zmiana HP, przedmiotow albo potworow."""

        game = self._require_env()
        objects = tuple(sorted(game.objects.items()))
        monsters = tuple((npc.npc_id, npc.hp, npc.power) for npc in game.npcs.values())
        return game.hero_hp, objects, monsters

    # --- utility i metryki ---

    def metrics(self) -> dict[str, Any]:
        """Metryki w konwencji MCTS (PE BFS wedlug `pe_portals`, IC wedlug `ic_mode`)."""

        game = self._require_env()
        level = self._level(self.map_name or "")
        metrics = game.metric_values()
        metrics["proximity_to_exit"] = _proximity(game.hero_position, level.distances, level.span)
        if self.ic_mode == "mean3":
            metrics["interactive_ratio"] = (
                float(metrics["monster_ratio"])
                + float(metrics["potion_ratio"])
                + float(metrics["treasure_ratio"])
            ) / 3.0
        return metrics

    def utility(self) -> float:
        return utility_from_metrics(self.persona, self.metrics())

    def _bonus_share(self) -> float:
        if self.bonus == "flat" or self.persona not in PERSONA_METRIC:
            return 1.0
        return float(self.metrics()[PERSONA_METRIC[self.persona]])

    # --- mapy i obserwacja ---

    def _draw_map_name(self) -> str:
        return draw_map_name(self.np_random, self.map_names, generated=self.generated,
                             augment=self.augment)

    def _level(self, name: str) -> _Level:
        level = self._levels.get(name)
        if level is None:
            if name.startswith("gen"):
                self._forget_oldest_generated()
            level = self._build_level(name)
            self._levels[name] = level
        return level

    def _forget_oldest_generated(self) -> None:
        generated = [name for name in self._levels if name.startswith("gen")]
        if len(generated) >= GENERATED_CACHE:
            del self._levels[generated[0]]

    def _build_level(self, name: str) -> _Level:
        game = _load_level(name, self.rules_path)
        if max(game.height, game.width) > RADIUS + 1:
            raise ValueError(f"{name}: {game.height}x{game.width} wieksza niz {RADIUS + 1} pol")
        distances = game.distances_to_exit(through_portals=self.pe_portals == "on")
        span = max(distances.values(), default=0)
        board = np.zeros(
            (len(self.channels), game.height + 2 * RADIUS, game.width + 2 * RADIUS),
            dtype=np.uint8,
        )
        wall = self.channel["wall"]
        proximity = self.channel["proximity"]
        board[wall] = TOP
        for row in range(game.height):
            for column in range(game.width):
                if game.terrain[row][column] == WALL:
                    continue
                board[wall, row + RADIUS, column + RADIUS] = 0
                board[proximity, row + RADIUS, column + RADIUS] = (
                    _proximity((row, column), distances, span) * TOP
                )
        return _Level(game, board, distances, span)

    def _observation(self) -> np.ndarray:
        game = self._require_env()
        row, column = game.hero_position
        # pole (r, c) mapy lezy na planszy z marginesem na (r + RADIUS, c + RADIUS),
        # wiec wycinek wysrodkowany na bohaterze zaczyna sie na (row, column)
        board = self._level(self.map_name or "").board
        observation = board[:, row:row + EGO, column:column + EGO].copy()
        self._draw_pieces(observation, game)
        if self.compass:
            self._draw_compass(observation, game)
        observation[self.channel["hero_hp"]] = game.hero_hp / game.PLAYER_MAX_HP * TOP
        observation[self.channel["javelin_held"]] = TOP if game.javelin_held else 0
        return observation

    def _draw_pieces(self, observation: np.ndarray, game: MiniDungeon) -> None:
        top, left = self._origin()

        def put(channel: str, position: Cell, value: float = 1.0) -> None:
            observation[self.channel[channel], position[0] - top, position[1] - left] = value * TOP

        for position, kind in game.objects.items():
            if kind in self.channel:
                put(kind, position)
        for npc in game.npcs.values():
            if npc.kind == "blob":
                put("blob", npc.position, min(npc.power / 3.0, 1.0))
            elif npc.kind == "ogre":
                put("ogre", npc.position, min((npc.hp or 0) / 2.0, 1.0))
            else:
                put(npc.kind, npc.position)
                if npc.kind == "minitaur":
                    put("minitaur_stun", npc.position, min(npc.stunned_actions / 3.0, 1.0))
        if game.javelin_position is not None:
            put("javelin", game.javelin_position)

    def _draw_compass(self, observation: np.ndarray, game: MiniDungeon) -> None:
        targets = {
            "to_monster": [npc.position for npc in game.npcs.values() if npc.kind != "minitaur"],
            "to_treasure": [cell for cell, kind in game.objects.items() if kind == "treasure"],
            "to_potion": [cell for cell, kind in game.objects.items() if kind == "potion"],
        }
        top, left = self._origin()
        # pole (r, c) mapy lezy w wycinku na (r - top, c - left)
        window = (slice(-top, -top + game.height), slice(-left, -left + game.width))
        for channel, cells in targets.items():
            if cells:
                observation[(self.channel[channel], *window)] = _distance_field(game, cells)

    def _info(self) -> dict[str, Any]:
        game = self._require_env()
        info = {
            "map": self.map_name,
            "utility": self._utility,
            "win": bool(game.metrics.reached_exit),
            "died": bool(game.metrics.died),
            "turns": game.metrics.turns_taken,
        }
        if game.done or game.metrics.turns_taken >= self.max_steps:
            info["metrics"] = game.metric_values()
        else:
            # maska w info oszczedza wektorowemu srodowisku osobnego rundtripu po nia
            info["action_mask"] = self.action_masks()
        info["model_steps"] = self.model_steps  # po masce, ktora tez je zuzywa
        return info

    def _require_env(self) -> MiniDungeon:
        if self.env is None:
            raise RuntimeError("Wywolaj reset() przed uzyciem srodowiska")
        return self.env


def _proximity(position: Cell, distances: dict[Cell, int], span: int) -> float:
    distance = distances.get(position)
    if distance is None:
        return 0.0
    if not span:
        return 1.0
    return 1.0 - distance / span


def _distance_field(game: MiniDungeon, sources: list[Cell]) -> np.ndarray:
    """BFS po terenie od najblizszego zrodla, w skali jak PE: TOP na zrodle, 0 najdalej."""

    distance = np.full((game.height, game.width), -1, dtype=np.int32)
    queue = deque(sources)
    for row, column in sources:
        distance[row, column] = 0
    while queue:
        cell = queue.popleft()
        for direction in DIRECTIONS:
            row, column = offset(cell, direction)
            inside = 0 <= row < game.height and 0 <= column < game.width
            if inside and distance[row, column] < 0 and game.terrain[row][column] != WALL:
                distance[row, column] = distance[cell] + 1
                queue.append((row, column))
    span = max(int(distance.max()), 1)
    return np.where(distance >= 0, np.round((1 - distance / span) * TOP), 0).astype(np.uint8)


def draw_map_name(rng: np.random.Generator, map_names: tuple[str, ...], *, generated: float,
                  augment: bool) -> str:
    """Mapa epizodu treningowego; ta sama kolejnosc losowan w obu silnikach srodowiska."""

    if generated and rng.random() < generated:
        return f"gen{int(rng.integers(RESERVED, SEED_LIMIT))}"
    name = map_names[int(rng.integers(len(map_names)))]
    if not augment:
        return name
    symmetry = SYMMETRIES[int(rng.integers(len(SYMMETRIES)))]
    return f"{name}:{symmetry}" if symmetry else name


def map_layout(name: str) -> tuple[list[str], list[tuple[Cell, Cell]]]:
    """Wiersze i pary portali: `mapNN`, `genN` albo `mapNN:sym` (t = transpozycja, v/h = lustra)."""

    base, _, symmetry = name.partition(":")
    if generated_seed(base) is not None:
        return read_map(base)
    rows, pairs = read_map(Path(MD2_BENCHMARK_DIR) / f"{base}.txt")
    if not symmetry:
        return rows, pairs
    if symmetry not in SYMMETRIES:
        raise ValueError(f"Nieznana symetria {symmetry!r}; mam: {SYMMETRIES[1:]}")
    rows = _transform_rows(rows, symmetry)
    size = len(rows), len(rows[0])
    return rows, [(_transform_cell(a, symmetry, *size), _transform_cell(b, symmetry, *size))
                  for a, b in pairs]


def _load_level(name: str, rules_path: str | Path | None = None) -> MiniDungeon:
    base, _, symmetry = name.partition(":")
    if generated_seed(base) is not None:
        return MiniDungeon(base, rules_path=rules_path)
    if not symmetry:
        return MiniDungeon(Path(MD2_BENCHMARK_DIR) / f"{base}.txt", rules_path=rules_path)
    return _from_rows(f"{base}_{symmetry}", *map_layout(name), rules_path)


def _transform_rows(rows: list[str], symmetry: str) -> list[str]:
    if "t" in symmetry:
        rows = ["".join(column) for column in zip(*rows, strict=True)]
    if "v" in symmetry:
        rows = rows[::-1]
    if "h" in symmetry:
        rows = [row[::-1] for row in rows]
    return rows


def _transform_cell(cell: Cell, symmetry: str, height: int, width: int) -> Cell:
    """Pole mapy po `_transform_rows`; `height` i `width` to wymiary juz przeksztalconej mapy."""

    row, column = cell
    if "t" in symmetry:
        row, column = column, row
    if "v" in symmetry:
        row = height - 1 - row
    if "h" in symmetry:
        column = width - 1 - column
    return row, column


def _from_rows(
    name: str, rows: list[str], pairs: list, rules_path: str | Path | None = None,
) -> MiniDungeon:
    # plik na proces: na Windows zastepowanie pliku czytanego przez inny proces sie nie udaje;
    # silnik czyta go tylko w konstruktorze
    folder = Path(tempfile.gettempdir()) / "minidungeons_flips"
    folder.mkdir(exist_ok=True)
    target = folder / f"{name}_{os.getpid()}.txt"
    target.write_text("\n".join(rows) + "\n", encoding="utf-8")
    try:
        return MiniDungeon(target, portal_pairs=pairs, rules_path=rules_path)
    finally:
        target.unlink(missing_ok=True)
