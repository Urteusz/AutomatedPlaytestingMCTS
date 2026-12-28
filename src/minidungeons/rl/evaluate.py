"""Ocena wytrenowanych modeli PPO w protokole MCTS: mapy x `--trials` prob na persone.

Domyslnie 11 map benchmarku; `--maps` zaweza je (np. do testowych), `--test-generated N`
dolacza N map testowych `genN` z `domain/splits.py` - tych samych co w ocenie MCTS.

CSV ma schemat `ucb1_bfs.csv` (plus `decision_ms` i `model_steps` - kroki modelu gry
zuzyte przez tarcze i maske petli, statystyka kosztu jak w MCTS), obok idzie `*_paths.jsonl`,
wiec wynik wchodzi do Tabeli II i do `frontend/heatmap.py` bez zmian w tamtym kodzie.
Akcje sa probkowane z polityki (seed = proba), bo argmax dalby 50 identycznych partii.
`--deterministic` gra argmaxem (gra jest deterministyczna, wiec wszystkie proby na mapie
sa wtedy identyczne). `--shield` naklada tarcze przed smiercia (patrz `rl/env.py`)
takze na modele uczone bez niej.
Czas decyzji mierzony na CPU w jednym watku - tak samo liczy MCTS. Srodowisko
(maska petli, tarcza, limit tur) bierze sie z `config.json` modelu.

    python -m minidungeons.rl.evaluate --variant ppo_gen --deterministic
"""

from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from sb3_contrib import MaskablePPO

from minidungeons.domain.personas import PERSONA_NAMES
from minidungeons.domain.splits import BENCHMARK_MAPS, test_generated_maps
from minidungeons.infrastructure.paths import RESULTS_DIR
from minidungeons.infrastructure.traces import trace_path_for, trace_record, write_trace
from minidungeons.rl.env import MiniDungeonsEnv
from minidungeons.rl.train import env_options

FIELDS = (
    "persona",
    "map",
    "trial",
    "search_policy",
    "win",
    "died",
    "turns",
    "steps",
    "health_left",
    "monster_ratio",
    "potion_ratio",
    "treasure_ratio",
    "interactive_ratio",
    "iterations",
    "model_steps",
    "time_sec",
    "decision_ms",
)

# wariant, persona, proby, tarcza, argmax, mapy
Job = tuple[str, str, int, int | None, bool, tuple[str, ...]]


def evaluate_persona(job: Job) -> tuple[list[dict], list[dict]]:
    variant, persona, trials, shield, deterministic, maps = job
    torch.set_num_threads(1)
    model_dir = RESULTS_DIR / variant / persona
    model = MaskablePPO.load(model_dir / "model", device="cpu")
    options = env_options(model_dir)
    options.pop("win_bonus", None)  # zmienia tylko nagrode, nie gre
    options.pop("bonus", None)
    if shield is not None:
        options["shield"] = shield
    env = MiniDungeonsEnv(persona, BENCHMARK_MAPS, **options)
    label = policy_label(variant, options, deterministic)
    rows = []
    traces = []
    for map_name in maps:
        for trial in range(trials):
            row, actions, path = play_trial(model, env, map_name, trial, deterministic)
            rows.append({"persona": persona, "map": map_name, "trial": trial,
                         "search_policy": label, **row})
            traces.append(trace_record(persona=persona, map_name=map_name, trial=trial,
                                       actions=actions, path=path, from_tree=None))
    return rows, traces


def policy_label(variant: str, options: dict, deterministic: bool) -> str:
    """Kolumna `search_policy`: wariant i konwencje, jak w ramionach MCTS."""

    max_wait = options["max_wait"]
    return (
        f"{variant};pe=normalized;pe_portals={options['pe_portals']};ic=mean3"
        f";max_steps={options['max_steps']}"
        f";max_wait={'off' if max_wait is None else max_wait}"
        f";shield={options.get('shield', 0)}"
        f";actions={'argmax' if deterministic else 'sample'}"
    )


def play_trial(model: MaskablePPO, env: MiniDungeonsEnv, map_name: str, trial: int,
                deterministic: bool) -> tuple[dict, list, list]:
    """Jedna partia: kolumny CSV od `win`, akcje i sciezka bohatera."""

    torch.manual_seed(trial)
    before = env.model_steps
    observation, info = env.reset(seed=trial, options={"map": map_name})
    actions = []
    path = [env.env.hero_position]
    thinking = 0.0
    done = False
    while not done:
        started = time.perf_counter()
        index, _ = model.predict(observation, action_masks=env.action_masks(),
                                 deterministic=deterministic)
        thinking += time.perf_counter() - started
        actions.append(env.decode(int(index)))
        observation, _, terminated, truncated, info = env.step(int(index))
        path.append(env.env.hero_position)
        done = terminated or truncated
    row = result_row(info, len(actions), env.model_steps - before, thinking)
    return row, actions, path


def result_row(info: dict, decisions: int, model_steps: int, thinking: float) -> dict:
    """Kolumny CSV od `win` dla zakonczonej partii."""

    metrics = info["metrics"]
    monster = float(metrics["monster_ratio"])
    potion = float(metrics["potion_ratio"])
    treasure = float(metrics["treasure_ratio"])
    return {
        "win": int(info["win"]),
        "died": int(info["died"]),
        "turns": info["turns"],
        "steps": metrics["steps"],
        "health_left": metrics["health_left"],
        "monster_ratio": round(monster, 3),
        "potion_ratio": round(potion, 3),
        "treasure_ratio": round(treasure, 3),
        "interactive_ratio": round((monster + potion + treasure) / 3, 3),
        "iterations": decisions,
        "model_steps": model_steps,
        "time_sec": round(thinking, 4),
        "decision_ms": round(1000 * thinking / max(decisions, 1), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variant", required=True, help="katalog w data/results z modelami")
    parser.add_argument("--personas", nargs="*", choices=PERSONA_NAMES, default=list(PERSONA_NAMES))
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--maps", nargs="*", default=list(BENCHMARK_MAPS))
    parser.add_argument("--test-generated", type=int, default=0,
                        help="dolacz tyle map testowych genN z domain/splits.py")
    parser.add_argument("--shield", type=int, default=None,
                        help="glebokosc tarczy przed smiercia; domyslnie z config.json")
    parser.add_argument("--deterministic", action="store_true", help="argmax zamiast probkowania")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    out = args.out or RESULTS_DIR / f"{args.variant}_eval.csv"
    maps = (*args.maps, *test_generated_maps(args.test_generated))
    jobs = [(args.variant, persona, args.trials, args.shield, args.deterministic, maps)
            for persona in args.personas]
    if len(jobs) == 1:  # bez puli: drugi proces z torchem to kolejne ~3 GB pamieci
        results = [evaluate_persona(jobs[0])]
    else:
        with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
            results = list(pool.map(evaluate_persona, jobs))
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for rows, _ in results:
            writer.writerows(rows)
    with trace_path_for(out).open("w", encoding="utf-8") as handle:
        for _, traces in results:
            for record in traces:
                write_trace(handle, record)
    print(f"zapisano {out} i {trace_path_for(out).name}")


if __name__ == "__main__":
    main()
