"""PPO z lookaheadem modelem gry: przed kazdym ruchem rollouty polityki z kazdej akcji.

Z kazdej legalnej akcji (maska srodowiska: tarcza i petle) jeden rollout polityki argmax
na `--horizon` ruchow w modelu gry; akcja = najlepsza utility persony na koncu rolloutu
(smierc -5, wyjscie konczy rollout), remis -> wybor polityki. Kilka `--variants` = rollout
kazdej polityki, ocena akcji = najlepszy z nich. `--random K` to kontrola bez sieci:
K rolloutow losowych na akcje, srednia. Model gry ten sam co w MCTS, koszt w `model_steps`.
Gra jest deterministyczna (argmax), wiec jedna partia na mape.

    python -m minidungeons.rl.lookahead --variants ppo_genval_s0 --persona runner
        --test-generated 200
"""

from __future__ import annotations

import argparse
import csv
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from minidungeons.domain.engine import MiniDungeon
from minidungeons.domain.personas import PERSONA_NAMES
from minidungeons.domain.splits import BENCHMARK_MAPS, test_generated_maps
from minidungeons.infrastructure.paths import RESULTS_DIR
from minidungeons.rl.env import MiniDungeonsEnv
from minidungeons.rl.evaluate import FIELDS, result_row
from minidungeons.rl.train import env_options


class Swap:
    """Tymczasowo podmienia stan gry srodowiska, zeby policzyc dla niego obserwacje i utility."""

    def __init__(self, env: MiniDungeonsEnv, game) -> None:
        self.env, self.game = env, game

    def __enter__(self) -> MiniDungeonsEnv:
        self.saved, self.env.env = self.env.env, self.game
        return self.env

    def __exit__(self, *_) -> None:
        self.env.env = self.saved


def view(env: MiniDungeonsEnv, game) -> tuple[np.ndarray, np.ndarray]:
    """Obserwacja i maska akcji dla dowolnego stanu (kodowanie akcji zalezy od stanu)."""

    with Swap(env, game):
        mask = np.zeros(env.action_count, dtype=bool)
        for action in game.legal_actions():
            mask[env.encode(action)] = True
        return env._observation(), mask


@dataclass
class Rollout:
    game: MiniDungeon
    action: int  # indeks akcji, od ktorej rollout sie zaczyna
    policy: int  # numer modelu, ktory gra dalej


def play_rollouts(rollouts: list[Rollout], models: list, env: MiniDungeonsEnv, horizon: int,
                  rng: np.random.Generator) -> int:
    """Gra wszystkie rollouty rownolegle do `horizon` ruchow; oddaje zuzyte kroki modelu."""

    steps = 0
    for _ in range(horizon):
        live = [rollout for rollout in rollouts if not rollout.game.done]
        if not live:
            break
        for index in sorted({rollout.policy for rollout in live}):
            group = [rollout for rollout in live if rollout.policy == index]
            observations, masks = zip(*(view(env, rollout.game) for rollout in group), strict=True)
            if models:
                moves, _ = models[index].predict(np.stack(observations),
                                                 action_masks=np.stack(masks), deterministic=True)
            else:
                moves = [rng.choice(np.flatnonzero(mask)) for mask in masks]
            for rollout, move in zip(group, moves, strict=True):
                with Swap(env, rollout.game):
                    action = env.decode(int(move))
                rollout.game.step(action)
                steps += 1
    return steps


def action_scores(rollouts: list[Rollout], env: MiniDungeonsEnv,
                  reduce: Callable[[list[float]], float]) -> dict[int, float]:
    values: dict[int, list[float]] = {}
    for rollout in rollouts:
        with Swap(env, rollout.game) as swapped:
            values.setdefault(rollout.action, []).append(swapped.utility())
    return {action: reduce(utilities) for action, utilities in values.items()}


def choose(models: list, env: MiniDungeonsEnv, horizon: int, random_rollouts: int,
           rng: np.random.Generator) -> tuple[int, int]:
    """Indeks akcji i zuzyte kroki modelu. Bez `models` rollouty sa losowe."""

    mask = env.action_masks()
    candidates = [int(action) for action in np.flatnonzero(mask)]
    if models:
        prior = int(models[0].predict(env._observation(), action_masks=mask, deterministic=True)[0])
    else:
        prior = int(rng.choice(candidates))
    if len(candidates) == 1:
        return candidates[0], 0
    policies = range(len(models)) if models else [0] * random_rollouts
    rollouts = []
    for action in candidates:
        child = env.env.clone()
        child.step(env.decode(action))
        rollouts += [Rollout(child.clone(), action, policy) for policy in policies]
    steps = len(candidates) + play_rollouts(rollouts, models, env, horizon, rng)
    scores = action_scores(rollouts, env, max if models else fmean)
    best = max(scores.values())
    winners = [action for action, score in scores.items() if score >= best - 1e-9]
    if prior in winners:
        return prior, steps
    return (winners[0] if models else int(rng.choice(winners))), steps


def label(variants: list[str], options: dict, horizon: int, rollouts: int) -> str:
    source = "&".join(variants) if variants else f"random;k={rollouts}"
    return f"{source}+lookahead;h={horizon};shield={options.get('shield', 0)};ic=mean3"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variants", nargs="*", default=[],
                        help="katalogi modeli w data/results; pusto = rollouty losowe")
    parser.add_argument("--options-from", default=None,
                        help="wariant, z ktorego config.json brac srodowisko (domyslnie pierwszy)")
    parser.add_argument("--persona", choices=PERSONA_NAMES, required=True)
    parser.add_argument("--maps", nargs="*", default=[])
    parser.add_argument("--test-generated", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=40)
    parser.add_argument("--random", type=int, default=1, help="rolloutow na akcje bez sieci")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(1)
    models = [MaskablePPO.load(RESULTS_DIR / v / args.persona / "model", device="cpu")
              for v in args.variants]
    if not (args.options_from or args.variants):
        parser.error("rollouty losowe wymagaja --options-from")
    source = args.options_from or args.variants[0]
    options = env_options(RESULTS_DIR / source / args.persona)
    options.pop("win_bonus", None)
    options.pop("bonus", None)
    env = MiniDungeonsEnv(args.persona, BENCHMARK_MAPS, **options)
    name = label(args.variants, options, args.horizon, args.random)
    maps = (*args.maps, *test_generated_maps(args.test_generated))
    done = set()
    if args.out.exists():
        done = {row["map"] for row in csv.DictReader(args.out.open(encoding="utf-8"))}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a" if done else "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if not done:
            writer.writeheader()
        rng = np.random.default_rng(0)
        for map_name in maps:
            if map_name in done:
                continue
            torch.manual_seed(0)
            env.reset(seed=0, options={"map": map_name})
            before, planned, thinking, decisions = env.model_steps, 0, 0.0, 0
            finished, info = False, {}
            while not finished:
                started = time.perf_counter()
                index, used = choose(models, env, args.horizon, args.random, rng)
                thinking += time.perf_counter() - started
                planned += used
                decisions += 1
                _, _, terminated, truncated, info = env.step(index)
                finished = terminated or truncated
            row = result_row(info, decisions, env.model_steps - before + planned, thinking)
            writer.writerow({"persona": args.persona, "map": map_name, "trial": 0,
                             "search_policy": name, **row})
            handle.flush()
    print(f"zapisano {args.out}")


if __name__ == "__main__":
    main()
