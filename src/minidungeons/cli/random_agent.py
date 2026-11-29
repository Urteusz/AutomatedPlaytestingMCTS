"""Losowy agent - test dymny zrekonstruowanego silnika MiniDungeons 2."""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

from minidungeons.domain import Metrics, MiniDungeon
from minidungeons.infrastructure.paths import MD2_BENCHMARK_DIR

DEFAULT_MAP = MD2_BENCHMARK_DIR / "map01.txt"
AVERAGED_METRICS = {
    "steps": "steps_taken",
    "treasures": "treasures_opened",
    "monsters": "monsters_slain",
    "potions": "potions_drunk",
}


def run_one(
    env: MiniDungeon,
    rng: random.Random,
    *,
    max_turns: int = 200,
    verbose: bool = True,
    draw: bool = True,
    delay: float = 0.0,
) -> Metrics:
    env.reset()
    for turn in range(max_turns):
        legal = env.legal_actions()
        if not legal:
            break
        action = rng.choice(legal)
        state, info = env.step(action)
        if verbose:
            event_names = ",".join(str(event["type"]) for event in info["events"])
            print(
                f"tura {turn:3d} | {action!s:12s} | HP {state['hp']:2d} | "
                f"pos {state['hero_position']} | {event_names}"
            )
        if draw:
            print(env.render(), "\n")
            if delay:
                time.sleep(delay)
        if env.done:
            break
    return env.metrics


def play_one_verbose(env: MiniDungeon, rng: random.Random, args: argparse.Namespace) -> None:
    run_one(env, rng, max_turns=args.max_turns, verbose=not args.quiet, draw=not args.quiet)
    print("\n=== WYNIK ===")
    for key, value in env.metric_values().items():
        print(f"  {key:32s}: {value}")
    print(f"  {'outcome':32s}: {env.outcome or 'timeout'}")


def print_statistics(env: MiniDungeon, rng: random.Random, args: argparse.Namespace) -> None:
    wins = 0
    deaths = 0
    totals = dict.fromkeys(AVERAGED_METRICS, 0)
    for _ in range(args.trials):
        metrics = run_one(env, rng, max_turns=args.max_turns, verbose=False, draw=False)
        wins += int(metrics.reached_exit)
        deaths += int(metrics.died)
        for name, attribute in AVERAGED_METRICS.items():
            totals[name] += getattr(metrics, attribute)
    count = args.trials
    print(f"=== STATYSTYKA: {count} prob ===")
    print(f"  win rate      : {wins / count:.0%}")
    print(f"  death rate    : {deaths / count:.0%}")
    for name, total in totals.items():
        print(f"  avg {name:9s}: {total / count:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", type=Path, default=DEFAULT_MAP)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--max-turns", type=int, default=200)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    env = MiniDungeon(args.map)
    print(f"Mapa: {args.map} ({env.height}x{env.width})")
    print(f"Wejscie: {env.entrance}  Wyjscie: {env.exit}  "
          f"ruleset: {env.rules.data['ruleset_id']}\n")

    if args.trials == 1:
        play_one_verbose(env, rng, args)
    else:
        print_statistics(env, rng, args)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass
    main()
