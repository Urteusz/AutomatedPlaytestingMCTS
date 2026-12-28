"""Jedno wejscie do projektu: `python run.py KOMENDA [argumenty]`.

Bez argumentow wypisuje komendy. `python run.py KOMENDA --help` pokazuje opcje komendy.
Kazda komenda to osobny proces (pule procesow na Windows wymagaja wlasnego `__main__`).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# komenda: (modul albo plik, opis, co zapisuje)
COMMANDS = {
    "gra": ("minidungeons.frontend.app", "okno: gra reczna (F1), odtwarzacz (F2), heatmapa (F3)",
            "-"),
    "testy": ("unittest", "wszystkie testy jednostkowe", "-"),
    "mapy": ("tools/validate_stage0.py", "walidacja zamrozonych map benchmarku", "-"),
    "mcts": ("minidungeons.cli.mcts_experiment",
             "UCB1 albo GP w protokole artykulu (300 s, Tabela II); --test-generated N",
             "data/results/<--out>.csv + _paths.jsonl"),
    "mcts-natywny": ("scripts/native_budget.py", "UCB1/GP w C++ przy budzecie iteracji",
                     "data/results/<--out>.csv"),
    "ewolucja": ("native/evolve_native.py", "ewolucja GP (C++), wznawialna",
                 "data/results/gp_runs_*.json, gp_generations_*.csv"),
    "wybor": ("scripts/select_runs.py", "wybor formuly z runow ewolucji",
              "data/rules/<--policies-out>.json"),
    "ppo-trening": ("minidungeons.rl.train", "trening MaskablePPO jednej persony",
                    "data/results/<--out>/<persona>/"),
    "ppo-ocena": ("minidungeons.rl.evaluate", "ocena modelu PPO",
                  "data/results/rl_eval/*.csv"),
    "lookahead": ("minidungeons.rl.lookahead", "PPO z lookaheadem modelem gry",
                  "data/results/lookahead/*.csv"),
    "wrazliwosc": ("scripts/wrazliwosc.py",
                   "wplyw zalozen rekonstrukcji: wariant regul vs bazowe (PPO, UCB1)",
                   "data/results/wrazliwosc.csv + wrazliwosc_reguly/"),
    "analiza-gry": ("scripts/analiza_gry.py",
                    "dowody dla rozdzialu o grze: mapy, MD2 Fig. 1, zalozenia, generator",
                    "data/results/analiza_gry.md"),
    "czesc-b": ("scripts/czesc_b.py",
                "caly potok czesci B: GP, PPO, oceny, raport; wznawialny, --status, --stop",
                "data/results/ (pliki czesci B), dzienniki w czesc_b/"),
    "raport": ("scripts/wyniki.py", "raport ze wszystkich wynikow",
               "data/results/WYNIKI.md + wykresy/"),
    "natywny-build": ("native/setup.py", "kompilacja portu C++", "native/*.pyd"),
    "natywny-test": ("native/difftest.py", "test roznicowy C++ == Python", "-"),
}


def usage() -> None:
    print(__doc__.splitlines()[0] + "\n")
    width = max(map(len, COMMANDS))
    for name, (_, description, output) in COMMANDS.items():
        print(f"  {name:{width}}  {description}")
        if output != "-":
            print(f"  {'':{width}}  -> {output}")


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        usage()
        return 0 if len(sys.argv) < 2 else 2
    name, args = sys.argv[1], sys.argv[2:]
    target = COMMANDS[name][0]
    env = {**os.environ,
           "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT / "native")))}
    cwd = ROOT
    if name == "testy":
        command = ["-m", "unittest", "discover", "-s", "tests", *(args or ["-q"])]
    elif name == "natywny-build":
        command, cwd = ["setup.py", "build_ext", "--inplace", *args], ROOT / "native"
    elif target.endswith(".py"):
        command = [str(ROOT / target), *args]
    else:
        command = ["-m", target, *args]
    return subprocess.call([sys.executable, *command], cwd=cwd, env=env)


if __name__ == "__main__":
    sys.exit(main())
