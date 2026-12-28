"""UCB1 albo formuly GP w porcie C++ przy budzecie iteracyjnym z artykulu.

`--iterations` (domyslnie 3 mln, kontrola `ucb1_native_3m.csv`): czy luka obliczeniowa
wobec artykulu (u nas ~375 tys. iteracji w 300 s, u nich 2-5 mln wezlow) tlumaczy
rozbieznosc win rate baseline'u. Kolumna `model_steps` to koszt partii (wywolania `step`
modelu gry): statystyka opisowa, nie budzet.

Konwencje: UCB1 w `STANDARD`, formuly w konwencjach ze swojego pliku; trial = seed jak
w `cli/mcts_experiment.py`. Budzet jest odtwarzalny i niezalezny od sprzetu; port
zweryfikowany testem roznicowym (`native/difftest.py`).

Pamiec: wezel ~300 B, 3 mln wezlow UCB1 = ~0,9 GB na partie (formuly GP wiecej).
`--policies plik.json` gra formulami GP z pliku zamiast UCB1.
`--maps` (nazwy plikow albo `genN`) i `--test-generated N` wybieraja mapy; zbior testowy z
`domain/splits.py`: `--maps map05 map06 map08 map09 map11` albo `--maps --test-generated 200`.
`--report ref.csv` niczego nie liczy, tylko porownuje `--out` z ramieniem 300 s na
probach kompletnych w obu plikach (niedokonczona proba to glownie szybkie wygrane).

    .venv/Scripts/python.exe scripts/native_budget.py
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "native"))
sys.path.insert(0, str(ROOT / "src"))

import mdnative  # noqa: E402

from minidungeons.domain.engine import generated_seed  # noqa: E402
from minidungeons.domain.gp_fitness import CORE_COLUMN  # noqa: E402
from minidungeons.domain.md2_search import (  # noqa: E402
    STANDARD,
    conventions_label,
    policy_file_settings,
)
from minidungeons.domain.personas import PERSONA_NAMES  # noqa: E402
from minidungeons.domain.splits import BENCHMARK_MAPS, test_generated_maps  # noqa: E402
from minidungeons.infrastructure.paths import MD2_BENCHMARK_DIR, RESULTS_DIR  # noqa: E402

FIELDS = [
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
    "nodes",
    "from_tree",
    "time_sec",
]

# persona, mapa, proba, iteracje, formula (None = UCB1), konwencje
Job = tuple[str, str, int, int, str | None, dict[str, str]]


def label(formula: str | None, iterations: int, settings: dict) -> str:
    arm = "ucb1" if formula is None else "ours"
    return f"{arm}_native;iters={iterations};{conventions_label(settings)}"


def task(job: Job) -> dict:
    persona, map_name, trial, iterations, formula, settings = job
    generated = generated_seed(map_name) is not None
    path = map_name if generated else str(MD2_BENCHMARK_DIR / f"{map_name}.txt")
    start = time.perf_counter()
    policy = "ucb1" if formula is None else "evolved"
    result = mdnative.evaluate_playthrough(
        formula or "0", persona, path, trial, iterations, policy=policy, **settings,
    )
    return {
        "persona": persona,
        "map": map_name,
        "trial": trial,
        "search_policy": label(formula, iterations, settings),
        "win": result["win"],
        "died": result["died"],
        "turns": result["turns"],
        "steps": result["steps"],
        "health_left": result["health_left"],
        "monster_ratio": round(result["monster_ratio"], 3),
        "potion_ratio": round(result["potion_ratio"], 3),
        "treasure_ratio": round(result["treasure_ratio"], 3),
        "interactive_ratio": round(result["interactive_ratio"], 3),
        "iterations": result["iterations"],
        "model_steps": result["model_steps"],
        "nodes": result["nodes"],
        "from_tree": int(result["from_tree"]),
        "time_sec": round(time.perf_counter() - start, 3),
    }


def complete_trials(path: Path) -> dict[int, list[dict]]:
    """Proby, ktore maja komplet partii (wszystkie persony x mapy)."""

    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    trials: dict[int, list[dict]] = {}
    for row in rows:
        trials.setdefault(int(row["trial"]), []).append(row)
    games_per_trial = len(PERSONA_NAMES) * len({row["map"] for row in rows})
    return {trial: games for trial, games in trials.items() if len(games) == games_per_trial}


def report(budget_csv: Path, reference_csv: Path) -> None:
    budget = complete_trials(budget_csv)
    reference = complete_trials(reference_csv)
    shared = sorted(set(budget) & set(reference))
    print(f"kompletne proby wspolne: {len(shared)} {shared}")
    for persona, core in CORE_COLUMN.items():
        line = [f"{persona:19s}"]
        for name, trials in (("300 s", reference), ("budzet", budget)):
            rows = [row for trial in shared for row in trials[trial] if row["persona"] == persona]
            if rows:
                win = 100 * statistics.mean(float(row["win"]) for row in rows)
                value = 100 * statistics.mean(float(row[core]) for row in rows)
                line.append(f"{name}: W {win:5.1f} {core} {value:5.1f}")
        print("  ".join(line))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=3_000_000)
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--trial-start", type=int, default=0,
                        help="pierwsza proba (rownolegle instancje)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--maps", nargs="*", default=BENCHMARK_MAPS,
                        help="mapy benchmarku albo genN (domyslnie wszystkie 11)")
    parser.add_argument("--test-generated", type=int, default=0,
                        help="dodaje N map testowych generatora (gen50000...)")
    parser.add_argument("--policies", type=Path, default=None,
                        help="plik formul GP; bez niego UCB1")
    parser.add_argument("--out", type=Path,
                        default=RESULTS_DIR / "ucb1_native_3m.csv")
    parser.add_argument("--report", type=Path, default=None,
                        help="CSV ramienia 300 s do porownania; nic nie liczy")
    return parser


def done_games(path: Path, labels: set[str]) -> set[tuple[str, str, int]]:
    """Policzone partie; CSV o innych kolumnach albo z innego ramienia jest odrzucany."""

    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != FIELDS:
            sys.exit(f"{path} ma inne kolumny niz {FIELDS}; podaj nowy --out")
        rows = list(reader)
    foreign = {row["search_policy"] for row in rows} - labels
    if foreign:
        sys.exit(f"{path} ma partie innego ramienia: {', '.join(sorted(foreign))}")
    return {(row["persona"], row["map"], int(row["trial"])) for row in rows}


def run_jobs(jobs: list[Job], out: Path, workers: int) -> None:
    new_file = not out.exists()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(task, job) for job in jobs]
            for i, future in enumerate(as_completed(futures), 1):
                writer.writerow(future.result())
                handle.flush()
                if i % 50 == 0:
                    print(f"  {i}/{len(jobs)}", flush=True)


def main() -> None:
    args = build_parser().parse_args()
    if args.report:
        report(args.out, args.report)
        return

    formulas: dict[str, str] = {}
    settings = dict(STANDARD)
    if args.policies:
        formulas = json.loads(args.policies.read_text(encoding="utf-8"))["policies"]
        settings = policy_file_settings(args.policies)
    labels = {label(formulas.get(persona), args.iterations, settings) for persona in PERSONA_NAMES}
    done = done_games(args.out, labels)
    # proba w petli zewnetrznej: przerwany przebieg zostaje zbalansowany
    jobs = [
        (persona, map_name, trial, args.iterations, formulas.get(persona), settings)
        for trial in range(args.trial_start, args.trials)
        for persona in PERSONA_NAMES
        for map_name in [*args.maps, *test_generated_maps(args.test_generated)]
        if (persona, map_name, trial) not in done
    ]
    print(f"{len(jobs)} partii do policzenia ({len(done)} juz jest), "
          f"iteracje {args.iterations}, "
          f"{args.workers} workerow", flush=True)
    run_jobs(jobs, args.out, args.workers)


if __name__ == "__main__":
    main()
