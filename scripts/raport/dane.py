"""Dane raportu: wczytywanie CSV, liczby z artykulu i cechy map."""

from __future__ import annotations

import csv
from statistics import fmean

from minidungeons.domain.engine import MiniDungeon
from minidungeons.domain.gp_fitness import CORE_COLUMN
from minidungeons.domain.personas import PERSONA_NAMES
from minidungeons.domain.splits import BENCHMARK_MAPS
from minidungeons.infrastructure.paths import MD2_BENCHMARK_DIR, RESULTS_DIR

from .statystyka import welch

FIGURES = RESULTS_DIR / "wykresy"

SHORT = {
    "runner": "R",
    "monster_killer": "MK",
    "treasure_collector": "TC",
    "completionist": "C",
}
METRICS = {
    "win": "Win rate",
    "monster_ratio": "Potwory (MS)",
    "potion_ratio": "Mikstury (PD)",
    "treasure_ratio": "Skarby (TO)",
    "interactive_ratio": "Obiekty (IC)",
    "ic_total": "Obiekty laczne (IC*)",
    "ic_mean3": "Obiekty srednio (IC mean3)",
    "died": "Zgony",
}
PAIR_METRICS = ("win", "monster_ratio", "potion_ratio", "treasure_ratio", "interactive_ratio")
TABLE2_METRICS = (
    "monster_ratio",
    "potion_ratio",
    "treasure_ratio",
    "interactive_ratio",
    "ic_total",
    "win",
)
TEXT_COLUMNS = ("persona", "map", "search_policy")
# (cecha mapy, kolumna CSV z odsetkiem zebranych obiektow tego rodzaju)
OBJECT_KINDS = (
    ("potwory", "monster_ratio"),
    ("mikstury", "potion_ratio"),
    ("skarby", "treasure_ratio"),
)
NEIGHBOURS = ((-1, 0), (1, 0), (0, -1), (0, 1))

METHODS = {
    "UCB1": "ucb1_bfs",
    "GP": "ours_bfs_fix",
}
MAIN_ARMS = ("UCB1", "GP")
HEADLINE_ARMS = ("Art. UCB1", "UCB1", "Art. GP", "GP")

# Tabela II artykulu: (srednia, 95% CI) w kolejnosci R, MK, TC, C
PAPER = {
    "Art. UCB1": {
        "monster_ratio": ((0.25, 0.01), (0.29, 0.01), (0.25, 0.01), (0.28, 0.00)),
        "potion_ratio": ((0.05, 0.01), (0.05, 0.01), (0.06, 0.01), (0.05, 0.00)),
        "treasure_ratio": ((0.05, 0.01), (0.05, 0.01), (0.17, 0.02), (0.06, 0.00)),
        "interactive_ratio": ((0.13, 0.01), (0.16, 0.01), (0.19, 0.01), (0.15, 0.00)),
        "win": ((0.10, 0.03), (0.12, 0.03), (0.09, 0.03), (0.13, 0.00)),
        "time_sec": ((277.0, 6.0), (285.0, 4.0), (279.0, 5.0), (278.0, 0.0)),
    },
    "Art. GP": {
        "monster_ratio": ((0.46, 0.02), (0.67, 0.02), (0.59, 0.02), (0.66, 0.03)),
        "potion_ratio": ((0.08, 0.01), (0.04, 0.01), (0.25, 0.02), (0.08, 0.01)),
        "treasure_ratio": ((0.10, 0.01), (0.07, 0.01), (0.35, 0.02), (0.10, 0.01)),
        "interactive_ratio": ((0.25, 0.01), (0.33, 0.01), (0.41, 0.01), (0.34, 0.01)),
        "win": ((1.0, 0.0), (0.73, 0.04), (0.54, 0.04), (1.0, 0.0)),
        "time_sec": ((3.2, 0.3), (83.0, 11.0), (151.0, 12.0), (8.1, 1.2)),
    },
}
# sekcja VI-C1: czas tylko po wygranych partiach - inna miara niz wiersz Tabeli II
PAPER_WON_TIME = {
    "Art. UCB1": (71.0, 167.0, 72.0, 133.0),
    "Art. GP": (None, 2.06, 23.0, None),
}


def map_features() -> dict[str, dict[str, float]]:
    features = {}
    for name in BENCHMARK_MAPS:
        game = MiniDungeon(MD2_BENCHMARK_DIR / f"{name}.txt")
        walkable = set(game.passable_cells())
        mean_degree = fmean(
            sum((row + dr, column + dc) in walkable for dr, dc in NEIGHBOURS)
            for row, column in walkable
        )
        kinds = list(game.initial_objects.values())
        features[name] = {
            "potwory": game.initial_killable_monsters,
            "mikstury": game.initial_potions,
            "skarby": game.initial_treasures,
            "portale": kinds.count("portal"),
            "pulapki": kinds.count("trap"),
            "pola przechodnie": len(walkable),
            "dystans wej-wyj": game.exit_distances.get(game.entrance, -1),
            "korytarzowosc": round(4.0 - mean_degree, 2),
        }
    return features


FEATURES = map_features()


def ic_total(row: dict, features: dict[str, float]) -> float:
    """IC jako laczny odsetek obiektow (najpewniej definicja artykulu); nasze IC = mean3."""

    collected = sum(features[kind] * row[ratio] for kind, ratio in OBJECT_KINDS)
    return collected / sum(features[kind] for kind, _ in OBJECT_KINDS)


def parse_row(raw: dict[str, str]) -> dict:
    row = {key: float(value) for key, value in raw.items() if key not in TEXT_COLUMNS}
    row.update(persona=raw["persona"], map=raw["map"])
    row["ic_total"] = ic_total(row, FEATURES[raw["map"]])
    row["ic_mean3"] = fmean(row[ratio] for _, ratio in OBJECT_KINDS)
    return row


def load(stem: str) -> list[dict]:
    with (RESULTS_DIR / f"{stem}.csv").open(encoding="utf-8") as handle:
        return [parse_row(raw) for raw in csv.DictReader(handle)]


def sample(rows: list[dict], persona: str, field: str, maps=None) -> list[float]:
    return [
        row[field] for row in rows
        if row["persona"] == persona and (maps is None or row["map"] in maps)
    ]


def unique(*fields: str) -> tuple[str, ...]:
    """Pola bez powtorzen; u Runnera metryka persony to win."""

    return tuple(dict.fromkeys(fields))


def metric_of(persona: str, field: str | None) -> str:
    """`None` oznacza metryke persony."""

    return field or CORE_COLUMN[persona]


def arm_mean(data: dict[str, list[dict]], arm: str, persona: str, field: str) -> float:
    if arm in PAPER:
        return PAPER[arm][field][PERSONA_NAMES.index(persona)][0]
    return fmean(sample(data[arm], persona, field))


def compare(a: list[dict], b: list[dict], persona: str, field: str,
            persona_b: str | None = None) -> tuple[float, int, int]:
    """p na agregacie i liczba map, na ktorych `a` jest istotnie lepsze / gorsze od `b`."""

    persona_b = persona_b or persona
    better = 0
    worse = 0
    for name in BENCHMARK_MAPS:
        values_a = sample(a, persona, field, {name})
        values_b = sample(b, persona_b, field, {name})
        if welch(values_a, values_b) < 0.05:
            better += fmean(values_a) > fmean(values_b)
            worse += fmean(values_a) < fmean(values_b)
    return welch(sample(a, persona, field), sample(b, persona_b, field)), better, worse
