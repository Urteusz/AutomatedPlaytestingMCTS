"""Scal oceny PPO (`rl_eval/<wariant>_<tryb>_<persona>.csv` + slady) w jeden plik na wariant.

Heatmapa i odtwarzacz czytaja jeden CSV ze wszystkimi personami i `*_paths.jsonl` obok.

    .venv/Scripts/python.exe scripts/merge_ppo_eval.py ppo_gen_sample
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data" / "results"
PERSONAS = ("runner", "monster_killer", "treasure_collector", "completionist")


def read_rows(parts: list[Path]) -> tuple[list[str], list[dict]]:
    """Wiersze wszystkich plikow; naglowek to suma kolumn (starsze oceny bez `model_steps`)."""

    fields: list[str] = []
    rows = []
    for path in parts:
        with path.open(encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields += [name for name in reader.fieldnames or [] if name not in fields]
            rows += list(reader)
    return fields, rows


def merge(name: str) -> None:
    candidates = [RESULTS / "rl_eval" / f"{name}_{persona}.csv" for persona in PERSONAS]
    parts = [path for path in candidates if path.exists()]
    if not parts:
        sys.exit(f"brak plikow rl_eval/{name}_*.csv")
    fields, rows = read_rows(parts)
    out = RESULTS / f"{name}.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    traces = "".join(
        path.with_name(f"{path.stem}_paths.jsonl").read_text(encoding="utf-8") for path in parts
    )
    (RESULTS / f"{name}_paths.jsonl").write_text(traces, encoding="utf-8")
    print(f"{out.name}: {len(rows)} partii z {len(parts)} person")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["ppo_gen_sample"]:
        merge(name)
