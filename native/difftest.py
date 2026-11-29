"""Test roznicowy: C++ musi liczyc DOKLADNIE to samo co Python.

Bez tego port jest bezwartosciowy. Trzy poziomy, od najtanszego:

1. **generator** - `randbelow` z C++ wobec `random.Random(seed)._randbelow`;
2. **silnik** - te same sekwencje akcji odegrane po obu stronach, porownanie
   stanu po KAZDYM kroku (pozycja, HP, metryki, zywi NPC);
3. **cala partia** - `evaluate_playthrough` po obu stronach: fitness, glowna
   metryka, liczba iteracji i odegrana sekwencja akcji co do akcji;
   3c to samo przy budzecie w krokach modelu (`max_steps`), razem z licznikiem krokow.

Punkt 3 jest rozstrzygajacy: jesli sekwencje sa identyczne, to znaczy, ze
zgadzaja sie i losowanie, i reguly gry, i selekcja, i backpropagacja.

    python native/difftest.py
"""

from __future__ import annotations

import random
import sys
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import md2native  # noqa: E402
import mdnative  # noqa: E402

from minidungeons.domain.engine import Action, Conventions, MiniDungeon  # noqa: E402
from minidungeons.domain.gp_fitness import core_metric_value  # noqa: E402
from minidungeons.domain.gp_fitness import evaluate_playthrough as py_evaluate  # noqa: E402
from minidungeons.domain.md2_search import (  # noqa: E402
    STANDARD,
    MiniDungeonSearch,
    conventions_of,
)
from minidungeons.domain.personas import utility_from_metrics  # noqa: E402
from minidungeons.domain.selection_policy import (  # noqa: E402
    EvolvedPolicy,
    UCB1Policy,
    load_tree_policies,
)

MAPS_DIR = ROOT / "data" / "maps" / "md2" / "benchmark"
# mapy `genN` z `domain/mapgen.py` - obie strony czytaja je przez `engine.read_map`
GENERATED_MAPS = [Path(f"gen{seed}") for seed in (1, 2, 3)]
MAP_PATHS = sorted(MAPS_DIR.glob("map??.txt")) + GENERATED_MAPS
PLAYTHROUGH_MAPS = MAP_PATHS[:4] + GENERATED_MAPS[:2]
DIRECTION_INDEX = {"N": 0, "E": 1, "S": 2, "W": 3}

FORMULAS = load_tree_policies()["policies"]  # eq. 6-9 z artykulu
# (pe_mode, utility_pe, ic_mode, fallback, pe_portals)
FORMULA_CONVENTIONS = (
    ("normalized", "normalized", "mean3", "visits", "off"),
    ("normalized", "normalized", "mean3", "visits", "on"),
    ("manhattan", "manhattan", "mean3", "visits", "off"),
    ("binary", "binary", "combined", "utility", "on"),
)
# (utility_pe, ic_mode, fallback, pe_portals)
UCB1_CONVENTIONS = (
    ("normalized", "mean3", "visits", "off"),
    ("normalized", "mean3", "visits", "on"),
    ("binary", "combined", "utility", "on"),
)
TOLERANCE = 1e-12
REPORTED_MISMATCHES = 3

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


def count_mismatch(mismatches: int, message: str) -> int:
    """Zlicz niezgodnosc; opis zapisz tylko dla pierwszych kilku."""

    if mismatches < REPORTED_MISMATCHES:
        failures.append(message)
    return mismatches + 1


def action_code(action: Action) -> int:
    if action.kind == "move":
        return DIRECTION_INDEX[action.direction]
    return 4 + int(action.target_id)


def played_codes(agent: MiniDungeonSearch) -> list[int]:
    return [action_code(action) for action in agent.played]


def same_result(got: dict, iterations: int, win: int, utility: float, core: float,
                sequence: list[int]) -> bool:
    return (
        got["iterations"] == iterations
        and got["win"] == win
        and abs(got["utility"] - utility) < TOLERANCE
        and abs(got["core"] - core) < TOLERANCE
        and list(got["sequence"]) == sequence
    )


def test_random() -> None:
    for seed in (0, 1, 2, 7, 42, 12345):
        for bound in (2, 3, 4, 5, 7, 16, 17, 100):
            native = md2native.random_probe(seed, bound, 200)
            rng = random.Random(seed)
            expected = [rng._randbelow(bound) for _ in range(200)]
            check(native == expected, f"RNG rozjechal sie dla seed={seed}, bound={bound}")
    print("1. generator losowy: OK" if not failures else "1. generator losowy: BLAD")


def state_fingerprint(env: MiniDungeon) -> tuple:
    width = env.width
    npcs = [npc.position[0] * width + npc.position[1] for npc in
            sorted(env.npcs.values(), key=lambda value: value.npc_id)]
    return (
        env.hero_position[0] * width + env.hero_position[1], env.hero_hp, env.done,
        env.metrics.steps_taken, env.metrics.turns_taken, env.metrics.monsters_slain,
        env.metrics.potions_drunk, env.metrics.treasures_opened, env.metrics.javelins_thrown,
        env.metrics.teleports_used, env.metrics.traps_sprung, env.metrics.minitaur_knockouts,
        env.metrics.reached_exit, env.metrics.died, npcs,
    )


def native_fingerprint(native: dict) -> tuple:
    """To samo co `state_fingerprint`, ze stanu zwroconego przez `md2native.replay`."""

    return (
        native["hero"], native["hero_hp"], native["done"], native["steps"],
        native["turns"], native["monsters"], native["potions"], native["treasures"],
        native["javelins"], native["teleports"], native["traps"],
        native["minitaur_knockouts"], native["reached_exit"], native["died"],
        [cell for cell in native["npcs"] if cell >= 0],
    )


def random_walk(map_path: Path, seed: int, length: int) -> tuple[list[int], MiniDungeon]:
    """Losowe legalne akcje w Pythonie: ich kody i stan gry na koncu."""

    rng = random.Random(seed)
    env = MiniDungeon(map_path)
    codes: list[int] = []
    for _ in range(length):
        legal = env.legal_actions()
        if not legal:
            break
        action = rng.choice(legal)
        codes.append(action_code(action))
        env.step(action)
    return codes, env


def test_engine(walks: int = 20, length: int = 120) -> None:
    mismatches = 0
    for map_path in MAP_PATHS:
        level = mdnative.level_for(str(map_path))
        for walk in range(walks):
            codes, env = random_walk(map_path, walk, length)
            got = native_fingerprint(md2native.replay(level, codes))
            expected = state_fingerprint(env)
            if got != expected:
                mismatches = count_mismatch(
                    mismatches,
                    f"silnik: {map_path.stem} walk={walk}\n  python={expected}\n  cpp   ={got}",
                )
    print(f"2. silnik ({len(MAP_PATHS)} map x {walks} przebiegow): "
          + ("OK" if mismatches == 0 else f"BLAD w {mismatches} przebiegach"))


def python_sequence(formula: str, persona: str, map_path: Path, seed: int, iterations: int,
                    pe_mode: str, fallback: str, conventions: Conventions) -> list[int]:
    policy = EvolvedPolicy(formula, pe_mode=pe_mode, label=persona)
    agent = MiniDungeonSearch(str(map_path), policy=policy, conventions=conventions)
    agent.play_single_tree(persona, time_limit_s=None, seed=seed,
                           max_iterations=iterations, fallback=fallback)
    return played_codes(agent)


def test_playthrough(iterations: int = 300, seeds: tuple[int, ...] = (0, 1, 2)) -> None:
    mismatches = 0
    checked = 0
    for pe_mode, utility_pe, ic_mode, fallback, pe_portals in FORMULA_CONVENTIONS:
        conventions = Conventions(utility_pe, ic_mode, pe_portals)
        for (persona, formula), map_path, seed in product(
            FORMULAS.items(), PLAYTHROUGH_MAPS, seeds
        ):
            checked += 1
            expected = py_evaluate(
                formula, persona, str(map_path), seed, iterations,
                pe_mode=pe_mode, utility_pe=utility_pe, ic_mode=ic_mode,
                fallback=fallback, pe_portals=pe_portals,
            )
            sequence = python_sequence(
                formula, persona, map_path, seed, iterations, pe_mode, fallback, conventions
            )
            got = mdnative.evaluate_playthrough(
                formula, persona, str(map_path), seed, iterations,
                pe_mode=pe_mode, utility_pe=utility_pe, ic_mode=ic_mode,
                fallback=fallback, pe_portals=pe_portals,
            )
            if not same_result(got, expected["iterations"], expected["win"],
                               expected["utility"], expected["core"], sequence):
                mismatches = count_mismatch(
                    mismatches,
                    f"partia: {persona} {map_path.stem} seed={seed} "
                    f"pe={pe_mode} fb={fallback}\n"
                    f"  iteracje  py={expected['iterations']} cpp={got['iterations']}\n"
                    f"  utility   py={expected['utility']!r} cpp={got['utility']!r}\n"
                    f"  core      py={expected['core']!r} cpp={got['core']!r}\n"
                    f"  win       py={expected['win']} cpp={got['win']}\n"
                    f"  dlugosc   py={len(sequence)} cpp={len(got['sequence'])}",
                )
    print(f"3. cala partia ({checked} kombinacji): "
          + ("OK" if mismatches == 0 else f"BLAD w {mismatches} kombinacjach"))


def test_ucb1_playthrough(iterations: int = 300, seeds: tuple[int, ...] = (0, 1, 2)) -> None:
    """Jak poziom 3, ale z UCB1 zamiast formuly - baseline liczony natywnie."""

    mismatches = 0
    checked = 0
    for utility_pe, ic_mode, fallback, pe_portals in UCB1_CONVENTIONS:
        conventions = Conventions(utility_pe, ic_mode, pe_portals)
        for persona, map_path, seed in product(FORMULAS, PLAYTHROUGH_MAPS, seeds):
            checked += 1
            agent = MiniDungeonSearch(str(map_path), policy=UCB1Policy(), conventions=conventions)
            metrics = agent.play_single_tree(
                persona, time_limit_s=None, seed=seed, max_iterations=iterations,
                fallback=fallback,
            )
            sequence = played_codes(agent)
            got = mdnative.evaluate_playthrough(
                "0", persona, str(map_path), seed, iterations,
                pe_mode="binary", utility_pe=utility_pe, ic_mode=ic_mode,
                fallback=fallback, pe_portals=pe_portals, policy="ucb1",
            )
            same = same_result(got, int(metrics["iterations"]), int(bool(metrics["reached_exit"])),
                               utility_from_metrics(persona, metrics),
                               core_metric_value(persona, metrics), sequence)
            if not same or got["model_steps"] != metrics["model_steps"]:
                mismatches = count_mismatch(
                    mismatches,
                    f"ucb1: {persona} {map_path.stem} seed={seed} upe={utility_pe} "
                    f"fb={fallback}\n"
                    f"  iteracje  py={metrics['iterations']} cpp={got['iterations']}\n"
                    f"  dlugosc   py={len(sequence)} cpp={len(got['sequence'])}",
                )
    print(f"3b. cala partia UCB1 ({checked} kombinacji): "
          + ("OK" if mismatches == 0 else f"BLAD w {mismatches} kombinacjach"))


def test_step_budget(steps: int = 3000, seeds: tuple[int, ...] = (0, 1)) -> None:
    """Budzet w krokach modelu w obowiazujacych konwencjach: UCB1 i formuly."""

    mismatches = 0
    checked = 0
    settings = dict(STANDARD)
    fallback = settings.pop("fallback")
    pe_mode = settings.pop("pe_mode")
    policies = [("ucb1", "0")] + [("evolved", formula) for formula in FORMULAS.values()]
    for (kind, formula), persona, map_path, seed in product(
        policies, FORMULAS, PLAYTHROUGH_MAPS, seeds
    ):
        checked += 1
        policy = UCB1Policy() if kind == "ucb1" else EvolvedPolicy(formula, pe_mode=pe_mode)
        agent = MiniDungeonSearch(str(map_path), policy=policy,
                                  conventions=conventions_of(STANDARD))
        metrics = agent.play_single_tree(persona, time_limit_s=None, seed=seed,
                                         max_steps=steps, fallback=fallback)
        got = mdnative.evaluate_playthrough(
            formula, persona, str(map_path), seed, 0, pe_mode=pe_mode, fallback=fallback,
            policy=kind, max_steps=steps, **settings,
        )
        same = same_result(got, int(metrics["iterations"]), int(bool(metrics["reached_exit"])),
                           utility_from_metrics(persona, metrics),
                           core_metric_value(persona, metrics), played_codes(agent))
        if not same or got["model_steps"] != metrics["model_steps"]:
            mismatches = count_mismatch(
                mismatches,
                f"kroki: {kind} {persona} {map_path.stem} seed={seed}\n"
                f"  kroki     py={metrics['model_steps']} cpp={got['model_steps']}\n"
                f"  iteracje  py={metrics['iterations']} cpp={got['iterations']}",
            )
    print(f"3c. budzet w krokach ({checked} kombinacji): "
          + ("OK" if mismatches == 0 else f"BLAD w {mismatches} kombinacjach"))


if __name__ == "__main__":
    test_random()
    test_engine()
    test_playthrough()
    test_ucb1_playthrough()
    test_step_budget()
    print()
    if failures:
        print(f"NIEZGODNOSCI: {len(failures)} (pierwsze {min(len(failures), 6)}):")
        for failure in failures[:6]:
            print(" -", failure)
        sys.exit(1)
    print("Wszystkie poziomy zgodne - port liczy to samo co Python.")
