"""Podzial map wspolny dla GP i PPO: trening, walidacja (krzywa i regula stopu), test.

Mapy z generatora to `genN`. Walidacja i test maja stale ziarna z zakresu zarezerwowanego;
trening losuje ziarna spoza niego, wiec zadna mapa walidacyjna ani testowa nie trafi do
uczenia. Mapy benchmarku testowe (5, 6, 8, 9, 11) nie sa uzywane ani w treningu, ani w
walidacji.
"""

from __future__ import annotations

import random

BENCHMARK_MAPS = tuple(f"map{index:02d}" for index in range(1, 12))
TRAIN_MAPS = ("map01", "map02", "map03", "map04", "map07", "map10")
TEST_MAPS = tuple(name for name in BENCHMARK_MAPS if name not in TRAIN_MAPS)
VALIDATION_BASE = 0
TEST_BASE = 50_000
RESERVED = 100_000
SEED_LIMIT = 2**31


def validation_maps(count: int) -> tuple[str, ...]:
    return tuple(f"gen{VALIDATION_BASE + index}" for index in range(count))


def test_generated_maps(count: int) -> tuple[str, ...]:
    return tuple(f"gen{TEST_BASE + index}" for index in range(count))


def training_seed(rng: random.Random) -> int:
    """Ziarno mapy treningowej z generatora, zawsze poza walidacja i testem."""

    return rng.randrange(RESERVED, SEED_LIMIT)
