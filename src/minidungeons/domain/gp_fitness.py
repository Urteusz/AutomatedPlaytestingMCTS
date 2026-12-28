"""Fitness tree policy (sekcja VI-A arXiv:1802.06881): utility persony na koncu partii.

Srednia po mapach 1, 2, 3, 4, 7, 10; budzet iteracyjny i staly seed dla odtwarzalnosci.
GP musi optymalizowac te sama utility, ktora raportuje ramie oceniajace, dlatego
partia dostaje konwencje pomiaru jawnie.
"""

from __future__ import annotations

from pathlib import Path

from .engine import Conventions
from .md2_search import MiniDungeonSearch
from .personas import PERSONA_NAMES, utility_from_metrics
from .selection_policy import EvolvedPolicy
from .splits import TRAIN_MAPS

TRAINING_MAP_NAMES = TRAIN_MAPS

# sekcja VI-A: z 3 runow wybieramy najlepszy po metryce priorytetu persony
CORE_METRIC = {
    "runner": "reached_exit",
    "monster_killer": "monster_ratio",
    "treasure_collector": "treasure_ratio",
    "completionist": "interactive_ratio",
}
# ta sama metryka pod nazwa kolumny w CSV z wynikami
CORE_COLUMN = {**CORE_METRIC, "runner": "win"}


def core_metric_value(persona: str, metrics: dict[str, int | float | bool]) -> float:
    if persona not in PERSONA_NAMES:
        raise ValueError(f"Nieznana persona {persona!r}; mam: {PERSONA_NAMES}")
    return float(metrics[CORE_METRIC[persona]])


def evaluate_playthrough(
    formula: str,
    persona: str,
    map_path: str,
    seed: int,
    max_iterations: int,
    pe_mode: str,
    utility_pe: str = "binary",
    ic_mode: str = "combined",
    fallback: str = "utility",
    pe_portals: str = "on",
) -> dict[str, object]:
    """Jedna partia chromosomu na mapie; proste argumenty, bo zadanie idzie do puli przez pickle."""

    conventions = Conventions(utility_pe=utility_pe, ic_mode=ic_mode, pe_portals=pe_portals)
    policy = EvolvedPolicy(formula, pe_mode=pe_mode, label=persona)
    agent = MiniDungeonSearch(map_path, policy=policy, conventions=conventions)
    metrics = agent.play_single_tree(
        persona,
        time_limit_s=None,
        seed=seed,
        max_iterations=max_iterations,
        fallback=fallback,
    )
    return {
        "formula": formula,
        "map": Path(map_path).stem,
        "seed": seed,
        "utility": utility_from_metrics(persona, metrics),
        "core": core_metric_value(persona, metrics),
        "win": int(bool(metrics["reached_exit"])),
        "iterations": int(metrics["iterations"]),
    }
