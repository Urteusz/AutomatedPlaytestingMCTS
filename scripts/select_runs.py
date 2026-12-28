"""Wybor zwycieskiego uruchomienia GP z pliku runow ewolucji (`--runs`).

Pomiar: 6 map treningowych x `--seeds` seedow x `--budget` iteracji, w konwencjach
zapisanych w `config` pliku runow. Zadnego podgladu zbioru oceniajacego. Regula
`fitness`: najwyzsza srednia utility persony (to, co optymalizuje GP); `core`:
glowna metryka persony (sekcja VI-A artykulu). Tabela ma obie kolumny.

    .venv/Scripts/python.exe scripts/select_runs.py --runs data/results/gp_runs_bfs_fix.json
        --policies-out data/rules/evolved_policies.json
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "native"))
sys.path.insert(0, str(ROOT / "src"))

import mdnative  # noqa: E402

from minidungeons.domain.md2_search import STANDARD  # noqa: E402
from minidungeons.domain.splits import TRAIN_MAPS  # noqa: E402
from minidungeons.infrastructure.paths import MD2_BENCHMARK_DIR, RESULTS_DIR  # noqa: E402

CONVENTIONS = dict(STANDARD)

RunKey = tuple[str, int]


def task(job: tuple[str, int, str, str, int, int]) -> tuple[str, int, float, float]:
    persona, run, formula, map_name, seed, budget = job
    path = str(MD2_BENCHMARK_DIR / f"{map_name}.txt")
    result = mdnative.evaluate_playthrough(formula, persona, path, seed, budget, **CONVENTIONS)
    return persona, run, result["core"], result["utility"]


def measure(jobs: list[tuple], workers: int) -> dict[RunKey, dict[str, list[float]]]:
    """Glowna metryka i utility kazdej partii, zebrane po (persona, run)."""

    scores: dict[RunKey, dict[str, list[float]]] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = pool.map(task, jobs, chunksize=16)
        for i, (persona, run, core, utility) in enumerate(results, 1):
            entry = scores.setdefault((persona, run), {"core": [], "util": []})
            entry["core"].append(core)
            entry["util"].append(utility)
            if i % 480 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    return scores


def summary_rows(scores: dict[RunKey, dict[str, list[float]]],
                 runs_by_key: dict[RunKey, dict]) -> list[dict]:
    """`*20` z tego pomiaru, `*1` z samej ewolucji."""

    rows = []
    for key, entry in sorted(scores.items()):
        run = runs_by_key[key]
        rows.append({
            "persona": key[0],
            "run": key[1],
            "core20": statistics.mean(entry["core"]),
            "fitness20": statistics.mean(entry["util"]),
            "core1": run["core_value"],
            "fitness1": run["fitness"],
            "formula": run["formula"],
        })
    return rows


def write_table(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_policies(chosen: dict[str, dict], args: argparse.Namespace) -> None:
    payload = {
        "schema_version": 1,
        "source": (f"Ewolucja GP ({args.runs.name}); wybor regula {args.rule} na 6 mapach "
                   f"treningowych, {args.seeds} seedow, budzet {args.budget} iteracji"),
        **CONVENTIONS,
        "policies": {persona: row["formula"] for persona, row in chosen.items()},
        "notes": {
            persona: (f"run {row['run']}, core20={row['core20']:.4f}, "
                      f"fitness20={row['fitness20']:.4f}")
            for persona, row in chosen.items()
        },
    }
    args.policies_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--budget", type=int, default=100_000)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--runs", type=Path, required=True, help="plik runow z evolve")
    parser.add_argument("--policies-out", type=Path, required=True)
    parser.add_argument("--rule", choices=("fitness", "core"), default="fitness")
    args = parser.parse_args()
    document = json.loads(args.runs.read_text(encoding="utf-8"))
    CONVENTIONS.update({key: document["config"][key] for key in STANDARD})
    runs = document["runs"]
    runs_by_key = {(run["persona"], run["run"]): run for run in runs}
    jobs = [
        (run["persona"], run["run"], run["formula"], map_name, seed, args.budget)
        for run in runs
        for map_name in TRAIN_MAPS
        for seed in range(args.seeds)
    ]
    print(f"{len(jobs)} partii ({len(runs)} uruchomien x {len(TRAIN_MAPS)} map x {args.seeds} "
          f"seedow, budzet {args.budget})", flush=True)

    rows = summary_rows(measure(jobs, args.workers), runs_by_key)
    write_table(rows, RESULTS_DIR / f"{args.policies_out.stem}_select.csv")
    key = f"{args.rule}20"
    chosen = {persona: max((row for row in rows if row["persona"] == persona), key=lambda r: r[key])
              for persona in dict.fromkeys(row["persona"] for row in rows)}
    write_policies(chosen, args)
    print(f"{args.policies_out.name}: "
          + ", ".join(f"{persona}=run {row['run']}" for persona, row in chosen.items()))


if __name__ == "__main__":
    main()
