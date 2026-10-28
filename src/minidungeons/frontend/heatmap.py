"""Heatmapa odwiedzin bohatera: dane, skale i kolory (rysuje `frontend/app.py`).

Warstwa cieplna to srednia liczba wizyt na kafel na partie.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import pygame

from minidungeons.domain import MiniDungeon
from minidungeons.domain.engine import WALL, Coord
from minidungeons.domain.personas import PERSONA_NAMES
from minidungeons.frontend import game_loop as board
from minidungeons.infrastructure.traces import (
    average_visits,
    load_traces,
    mean_visits,
    paths_by_persona,
    trace_path_for,
)

ALL_PERSONAS = "*"
PERSONA_CHOICES = (ALL_PERSONAS, *PERSONA_NAMES)
PERSONA_LABEL = {
    ALL_PERSONAS: "wszystkie persony (srednia)",
    "runner": "Runner",
    "monster_killer": "Monster Killer",
    "treasure_collector": "Treasure Collector",
    "completionist": "Completionist",
}
# persony w kolejnosci z artykulu, srednia na koncu
PERSONA_ROWS = (*PERSONA_NAMES, ALL_PERSONAS)
PERSONA_ROW_LABEL = {**PERSONA_LABEL, ALL_PERSONAS: "SREDNIA"}

SCALES = ("liniowa", "sqrt", "log")

# metryki Tabeli II: (kolumna CSV, naglowek, format)
STAT_COLUMNS = (
    ("monster_ratio", "potwory", "percent"),
    ("potion_ratio", "mikstury", "percent"),
    ("treasure_ratio", "skarby", "percent"),
    ("interactive_ratio", "interakt.", "percent"),
    ("health_left", "HP", "number"),
    ("turns", "tury", "number"),
)

HEAT_STOPS = (
    (0.000, (250, 214, 210)),
    (0.167, (241, 174, 168)),
    (0.333, (228, 133, 126)),
    (0.500, (215, 88, 83)),
    (0.667, (177, 63, 60)),
    (0.833, (137, 43, 42)),
    (1.000, (98, 27, 26)),
)

# po indeksie mapy w zbiorze, wiec dzialaja tez dla sladow z mniejsza liczba map
_ROW_KEYS = (
    pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5,
    pygame.K_6, pygame.K_7, pygame.K_8, pygame.K_9, pygame.K_0, pygame.K_MINUS,
)
_KEYPAD_KEYS = (
    pygame.K_KP1, pygame.K_KP2, pygame.K_KP3, pygame.K_KP4, pygame.K_KP5,
    pygame.K_KP6, pygame.K_KP7, pygame.K_KP8, pygame.K_KP9, pygame.K_KP0,
    pygame.K_KP_MINUS,
)
MAP_KEYS = {
    key: index for keys in (_ROW_KEYS, _KEYPAD_KEYS) for index, key in enumerate(keys)
}


@dataclass
class Dataset:
    """Slady i wyniki jednego pliku CSV, wczytane raz przy starcie."""

    results_path: Path
    records: list[dict]
    won: dict[tuple[str, str, int], bool]
    rows: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.wins: dict[tuple[str, str], tuple[int, int]] = {}
        for (persona, map_name, _), value in self.won.items():
            for key in ((map_name, persona), (map_name, ALL_PERSONAS)):
                wins, games = self.wins.get(key, (0, 0))
                self.wins[key] = (wins + bool(value), games + 1)
        self.stats = aggregate_stats(self.rows)

    @property
    def label(self) -> str:
        return self.results_path.stem

    def map_names(self) -> list[str]:
        return sorted({record["map"] for record in self.records})


def aggregate_stats(rows: list[dict]) -> dict[tuple[str, str], dict[str, float]]:
    """Srednie metryk na (mapa, persona) oraz na (mapa, wszystkie persony).

    Srednia zbiorcza liczymy po probach, nie po srednich person."""

    totals: dict[tuple[str, str], dict[str, float]] = {}
    counts: dict[tuple[str, str], int] = {}
    for row in rows:
        for key in ((row["map"], row["persona"]), (row["map"], ALL_PERSONAS)):
            bucket = totals.setdefault(key, {column: 0.0 for column, _, _ in STAT_COLUMNS})
            for column, _, _ in STAT_COLUMNS:
                try:
                    bucket[column] += float(row[column])
                except (KeyError, TypeError, ValueError):
                    pass  # starszy CSV moze nie miec tej kolumny
            counts[key] = counts.get(key, 0) + 1
    return {
        key: {column: value / counts[key] for column, value in bucket.items()}
        for key, bucket in totals.items()
    }


def load_dataset(results_path: Path) -> Dataset:
    trace_path = trace_path_for(results_path)
    records = load_traces(trace_path)
    if not records:
        raise SystemExit(f"Plik ze sladami jest pusty: {trace_path}")
    rows = load_rows(results_path)
    return Dataset(results_path, records, load_outcomes(results_path), rows)


def load_rows(results_path: Path) -> list[dict]:
    """Wiersze CSV z wynikami. Brak pliku nie jest bledem, metryki sa wtedy puste."""

    if not results_path.exists():
        return []
    with results_path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_outcomes(results_path: Path) -> dict[tuple[str, str, int], bool]:
    """(persona, mapa, proba) -> czy wygrana. Slad nie zapisuje wyniku partii."""

    return {
        (row["persona"], row["map"], int(row["trial"])): row["win"] in {"1", "True", "true"}
        for row in load_rows(results_path)
    }


def selected_paths(
    dataset: Dataset, map_name: str, persona: str
) -> tuple[dict[Coord, float], int]:
    """Heatmapa i liczba partii, ktore do niej weszly.

    Dla jednej persony srednia po jej partiach, dla widoku zbiorczego srednia
    srednich, zeby persona z dluzszymi partiami nie przeslonila pozostalych."""

    records = [record for record in dataset.records if record["map"] == map_name]
    grouped = paths_by_persona(records, map_name=map_name)
    if persona == ALL_PERSONAS:
        used = sum(len(paths) for paths in grouped.values())
        return average_visits(grouped), used
    paths = grouped.get(persona, [])
    return mean_visits(paths), len(paths)


def win_rate(dataset: Dataset, map_name: str, persona: str) -> float | None:
    """Win rate z CSV, None gdy nie ma z czego liczyc."""

    wins, games = dataset.wins.get((map_name, persona), (0, 0))
    return wins / games if games else None


def heat_color(fraction: float) -> tuple[int, int, int]:
    """Interpolacja liniowa miedzy przystankami HEAT_STOPS."""

    fraction = min(max(fraction, 0.0), 1.0)
    for (low, low_color), (high, high_color) in pairwise(HEAT_STOPS):
        if fraction <= high:
            span = high - low
            local = 0.0 if span == 0 else (fraction - low) / span
            return tuple(  # type: ignore[return-value]
                round(start + (end - start) * local)
                for start, end in zip(low_color, high_color, strict=True)
            )
    return HEAT_STOPS[-1][1]


def normalized(value: float, peak: float, scale: str) -> float:
    """Wizyty maja ciezki ogon, wiec skala liniowa splaszcza mape do jednego
    koloru. sqrt i log pokazuja roznice w slabo odwiedzanych rejonach."""

    if peak <= 0:
        return 0.0
    if scale == "sqrt":
        return math.sqrt(value / peak)
    if scale == "log":
        return math.log1p(value) / math.log1p(peak)
    return value / peak


def hovered_cell(position, env: MiniDungeon) -> Coord | None:
    """Kafel pod kursorem, tylko podloga. Sciana nie ma wizyt."""

    cell = board.cell_at(position, env)
    if cell is None or env.terrain[cell[0]][cell[1]] == WALL:
        return None
    return cell


def stat_text(dataset: Dataset, map_name: str, persona: str) -> list[str]:
    """Jeden wiersz tabeli: win rate i srednie metryki persony na tej mapie."""

    rate = win_rate(dataset, map_name, persona)
    cells = ["-" if rate is None else f"{rate:.0%}"]
    stats = dataset.stats.get((map_name, persona), {})
    for column, _, kind in STAT_COLUMNS:
        if column not in stats:
            cells.append("-")
        elif kind == "percent":
            cells.append(f"{stats[column]:.0%}")
        else:
            cells.append(f"{stats[column]:.1f}")
    return cells


@dataclass
class View:
    """Co wlasnie ogladamy."""

    dataset: Dataset
    map_index: int = 0
    persona: str = ALL_PERSONAS
    scale: str = SCALES[0]

    @property
    def map_name(self) -> str:
        names = self.dataset.map_names()
        return names[self.map_index % len(names)]

    def select_map(self, index: int) -> bool:
        """Wybor mapy po indeksie. Poza zakresem nic nie zmienia."""

        if 0 <= index < len(self.dataset.map_names()):
            self.map_index = index
            return True
        return False

    def cycle_persona(self, step: int) -> None:
        """Nastepna/poprzednia persona w kolejnosci PERSONA_ROWS, zgodnej z wierszami tabeli."""

        try:
            index = PERSONA_ROWS.index(self.persona)
        except ValueError:  # persona z CSV, ktorej nie ma w kolejnosci artykulu
            index = len(PERSONA_ROWS) - 1
        self.persona = PERSONA_ROWS[(index + step) % len(PERSONA_ROWS)]


def main(argv: list[str] | None = None) -> None:
    """Punkt wejscia minidungeons-heatmap: okno w trybie heatmapy."""

    args = build_parser().parse_args(argv)
    if args.tile_size:
        board.set_block_size(args.tile_size)
    from minidungeons.frontend.app import run_app

    run_app("heat", results=[args.results] if args.results else None, map_name=args.map,
            persona=args.persona, scale=args.scale, fps=args.fps)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Heatmapa odwiedzin person na planszy MiniDungeons 2.",
    )
    parser.add_argument(
        "--results", type=Path, default=None,
        help="CSV z wynikami; slady brane z pliku *_paths.jsonl obok. "
             "Bez tej opcji UCB1, GP i PPO z data/results",
    )
    parser.add_argument("--map", default=None, help="mapa na start, np. map04")
    parser.add_argument("--persona", default=None, choices=PERSONA_CHOICES,
                        help=f"persona na heatmapie; {ALL_PERSONAS} to srednia po wszystkich")
    parser.add_argument("--scale", default="log", choices=SCALES)
    parser.add_argument("--tile-size", type=int, default=None, help="rozmiar kafla w px")
    parser.add_argument("--fps", type=int, default=30)
    return parser


if __name__ == "__main__":
    main()
