"""Wybor zwycieskiego uruchomienia z ewolucji `gp_runs_bfs_fix.json` regula fitness.

Pomiar: 6 map treningowych x 20 seedow x 100 tys. iteracji, konwencje ramienia
oceniajacego (upe=normalized, pe=normalized, ic=mean3, fallback=visits,
pe_portals=off). Zadnego podgladu zbioru oceniajacego. Regula: najwyzsza srednia
utility persony (ta sama funkcja, ktora optymalizuje GP); tabela ma tez `core20`
(glowna metryka persony, regula sekcji VI-A artykulu) do analizy wrazliwosci.

Zapisuje `data/rules/evolved_policies.json` i tabele `data/results/select_bfs_fix.csv`.

    .venv/Scripts/python.exe scripts/select_runs.py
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

MAPS_DIR = ROOT / "data" / "maps" / "md2" / "benchmark"
RUNS_PATH = ROOT / "data" / "results" / "gp_runs_bfs_fix.json"
TABLE_PATH = ROOT / "data" / "results" / "select_bfs_fix.csv"
POLICIES_PATH = ROOT / "data" / "rules" / "evolved_policies.json"

TRAIN = ("map01", "map02", "map03", "map04", "map07", "map10")
PERSONAS = ("runner", "monster_killer", "treasure_collector", "completionist")
# musza byc takie same jak w `config` ewolucji
CONVENTIONS = dict(STANDARD)

RunKey = tuple[str, int]


def task(job: tuple[str, int, str, str, int, int]) -> tuple[str, int, float, float]:
    persona, run, formula, map_name, seed, budget = job
    path = str(MAPS_DIR / f"{map_name}.txt")
    result = mdnative.evaluate_playthrough(formula, persona, path, seed, budget, **CONVENTIONS)
    return persona, run, result["core"], result["utility"]


def check_config(config: dict) -> None:
    for key, value in CONVENTIONS.items():
        if config.get(key) != value:
            sys.exit(f"{RUNS_PATH.name}: config {key}={config.get(key)!r}, oczekiwano {value!r}")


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


def write_table(rows: list[dict]) -> None:
    TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TABLE_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_policies(chosen: dict[str, dict], seeds: int, budget: int) -> None:
    payload = {
        "schema_version": 1,
        "source": (f"Re-ewolucja GP ({RUNS_PATH.name}, 10 uruchomien, "
                   f"pe_portals={CONVENTIONS['pe_portals']}); "
                   f"wybor po fitness na 6 mapach treningowych, {seeds} seedow, "
                   f"budzet {budget} iteracji"),
        **CONVENTIONS,
        "policies": {persona: chosen[persona]["formula"] for persona in PERSONAS},
        "notes": {
            persona: (f"run {chosen[persona]['run']} z 10, "
                      f"core20={chosen[persona]['core20']:.4f}, "
                      f"fitness20={chosen[persona]['fitness20']:.4f}")
            for persona in PERSONAS
        },
    }
    POLICIES_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--budget", type=int, default=100_000)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    document = json.loads(RUNS_PATH.read_text(encoding="utf-8"))
    check_config(document["config"])
    runs = document["runs"]
    runs_by_key = {(run["persona"], run["run"]): run for run in runs}
    jobs = [
        (run["persona"], run["run"], run["formula"], map_name, seed, args.budget)
        for run in runs
        for map_name in TRAIN
        for seed in range(args.seeds)
    ]
    print(f"{len(jobs)} partii ({len(runs)} uruchomien x {len(TRAIN)} map x {args.seeds} "
          f"seedow, budzet {args.budget})", flush=True)

    rows = summary_rows(measure(jobs, args.workers), runs_by_key)
    write_table(rows)
    chosen = {
        persona: max((row for row in rows if row["persona"] == persona),
                     key=lambda row: row["fitness20"])
        for persona in PERSONAS
    }
    write_policies(chosen, args.seeds, args.budget)
    print(f"{POLICIES_PATH.name}: "
          + ", ".join(f"{persona}=run {chosen[persona]['run']}" for persona in PERSONAS))


if __name__ == "__main__":
    main()
