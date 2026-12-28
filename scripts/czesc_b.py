"""Caly potok czesci B (mapy niewidziane): ewolucja GP, trening PPO, oceny, lookahead, raport.

Kazde zadanie to jedna komenda `run.py` i jeden wynik w `data/results/`. Zadania ruszaja
rownolegle, gdy sa ich wejscia i wolne zasoby (rdzenie, miejsca na GPU). Zadanie jest zrobione,
gdy jego wynik ma komplet wierszy albo uruchomien, wiec ta sama komenda wznawia potok.
Trening pisze do `_w_toku/` i trafia na miejsce dopiero po regule stopu; przerwany liczy sie
od zera, bo wznowiony mialby inna normalizacje nagrody i licznik cierpliwosci.

    python run.py czesc-b --status    # co jest policzone, co trwa
    python run.py czesc-b             # policz albo wznow
    python run.py czesc-b --stop      # zatrzymaj; policzone zadania zostaja
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from minidungeons.domain.personas import PERSONA_NAMES
from minidungeons.domain.splits import TEST_MAPS
from minidungeons.infrastructure.paths import PROJECT_ROOT, RESULTS_DIR

STATE_DIR = RESULTS_DIR / "czesc_b"  # dzienniki zadan, `potok.log`, `pid`
PARTIAL_DIR = RESULTS_DIR / "_w_toku"
PID_FILE = STATE_DIR / "pid"
LOG_FILE = STATE_DIR / "potok.log"

GENERATED = 200
BENCH = ("--maps", *TEST_MAPS)
GEN = ("--maps", "--test-generated", str(GENERATED))
COLLECTORS = PERSONA_NAMES[1:]  # persony z metryka inna niz wyjscie
GP_RUNS = 10
GENVAL = tuple(f"ppo_genval_s{seed}" for seed in range(3))
SPLIT = tuple(f"ppo_split_s{seed}" for seed in range(3))
PBONUS = tuple(f"ppo_pbonus_s{seed}" for seed in range(2))


@dataclass
class Task:
    name: str
    command: list[str]
    done: Callable[[], bool]
    needs: tuple[str, ...] = ()
    cores: int = 1
    gpu: bool = False
    partial: tuple[Path, Path] | None = None  # (katalog roboczy, miejsce docelowe)


def rows_at_least(path: Path, count: int, *, generated: bool | None = None) -> Callable[[], bool]:
    def check() -> bool:
        if not path.exists():
            return False
        with path.open(encoding="utf-8") as handle:
            maps = [row["map"] or "" for row in csv.DictReader(handle)]
        if generated is not None:
            maps = [name for name in maps if name.startswith("gen") == generated]
        return len(maps) >= count

    return check


def evolution_done(path: Path) -> bool:
    if not path.exists():
        return False
    return len(json.loads(path.read_text(encoding="utf-8"))["runs"]) >= (
        GP_RUNS * len(PERSONA_NAMES))


def gp_tasks(name: str, generated: int) -> list[Task]:
    runs, policies = RESULTS_DIR / f"{name}_runs.json", RESULTS_DIR / f"{name}_policies.json"
    test = RESULTS_DIR / f"{name}_test.csv"
    return [
        Task(f"{name}_ewolucja",
             ["ewolucja", "--runs", str(GP_RUNS), "--generations", "500",
              "--generated", str(generated), "--val-maps", "30", "--patience", "75",
              "--workers", "10", "--out", str(runs),
              "--log", str(RESULTS_DIR / f"{name}_generations.csv")],
             lambda: evolution_done(runs), cores=10),
        Task(f"{name}_wybor",
             ["ewolucja", "--promote", "--out", str(runs), "--policies-out", str(policies)],
             policies.exists, (f"{name}_ewolucja",)),
        *native_tests(name, test, 2000, ("--policies", str(policies)), (f"{name}_wybor",)),
    ]


def native_tests(name: str, out: Path, iterations: int, extra: tuple[str, ...] = (),
                 needs: tuple[str, ...] = (), *, bench: bool = True,
                 workers: int = 4) -> list[Task]:
    """Mapy generatora po 1 probie i mapy benchmarku po 50 prob, w jednym CSV."""

    def command(maps: tuple[str, ...], trials: int) -> list[str]:
        return ["mcts-natywny", "--iterations", str(iterations), "--trials", str(trials), *maps,
                "--workers", str(workers), "--out", str(out), *extra]

    personas = len(PERSONA_NAMES)
    tasks = [Task(f"{name}_test_gen", command(GEN, 1),
                  rows_at_least(out, personas * GENERATED, generated=True), needs, workers)]
    if bench:  # po `gen`: dwa procesy nie moga dopisywac do jednego pliku
        tasks.append(Task(f"{name}_test_bench", command(BENCH, 50),
                          rows_at_least(out, personas * len(TEST_MAPS) * 50, generated=False),
                          (f"{name}_test_gen",), workers))
    return tasks


def training(variant: str, persona: str, *extra: str) -> Task:
    target, partial = RESULTS_DIR / variant / persona, PARTIAL_DIR / variant / persona
    seed = variant.rsplit("_s", 1)[1]
    return Task(f"{variant}/{persona}",
                ["ppo-trening", "--persona", persona, "--seed", seed, "--shield", "2", *extra,
                 "--out", str(partial.parent)],
                (target / "model.zip").exists, gpu=True, partial=(partial, target))


def evaluation(name: str, variant: str, personas: tuple[str, ...], maps: tuple[str, ...],
               trials: int, *extra: str) -> Task:
    out = RESULTS_DIR / f"{name}.csv"
    games = len(personas) * trials * (GENERATED if maps is GEN else len(TEST_MAPS))
    return Task(name, ["ppo-ocena", "--variant", variant, "--personas", *personas, *maps,
                       "--trials", str(trials), "--out", str(out), *extra],
                rows_at_least(out, games),
                tuple(f"{variant}/{persona}" for persona in personas), len(personas))


def lookahead(name: str, persona: str, maps: tuple[str, ...], horizon: int,
              variants: tuple[str, ...] = (), rollouts: int = 0) -> Task:
    out = RESULTS_DIR / "lookahead" / f"{name}_{persona}.csv"
    source = (["--variants", *variants] if variants
              else ["--options-from", GENVAL[0], "--random", str(rollouts)])
    return Task(f"lookahead/{name}_{persona}",
                ["lookahead", *source, "--persona", persona, *maps,
                 "--horizon", str(horizon), "--out", str(out)],
                rows_at_least(out, GENERATED if maps is GEN else len(TEST_MAPS)),
                tuple(f"{variant}/{persona}" for variant in variants or GENVAL[:1]))


def lookahead_tasks() -> list[Task]:
    tasks = []
    for persona in PERSONA_NAMES:
        tasks += [lookahead(f"gen/s0_h{h}", persona, GEN, h, GENVAL[:1]) for h in (40, 10, 20, 80)]
        for seed in (1, 2):
            tasks.append(lookahead(f"gen/s{seed}_h40", persona, GEN, 40, (GENVAL[seed],)))
        tasks.append(lookahead("gen/multi_h40", persona, GEN, 40, GENVAL))
        tasks += [lookahead(f"gen/rand_k{k}_h40", persona, GEN, 40, rollouts=k) for k in (1, 4)]
        tasks.append(lookahead("gen/split_s0_h40", persona, GEN, 40, SPLIT[:1]))
        for seed in range(3):
            tasks.append(lookahead(f"bench/s{seed}_h40", persona, BENCH, 40, (GENVAL[seed],)))
        tasks.append(lookahead("bench/multi_h40", persona, BENCH, 40, GENVAL))
    for persona in COLLECTORS:
        tasks += [lookahead(f"gen/pbonus_s{seed}_h40", persona, GEN, 40, (variant,))
                  for seed, variant in enumerate(PBONUS)]
        tasks.append(lookahead("gen/multi5_h40", persona, GEN, 40, GENVAL + PBONUS))
    return tasks


def build_tasks() -> list[Task]:
    """Kolejnosc = pierwszenstwo do wolnych zasobow."""

    tasks = [*gp_tasks("gp_gen", 18), *gp_tasks("gp_split", 0)]
    tasks += native_tests("ucb1_2k", RESULTS_DIR / "ucb1_test_2k.csv", 2000)
    tasks += [training(v, p, "--generated", "0.75") for v in GENVAL for p in PERSONA_NAMES]
    tasks += [training(v, p) for v in SPLIT for p in PERSONA_NAMES]
    tasks += [training(v, p, "--generated", "0.75", "--bonus", "persona")
              for v in PBONUS for p in COLLECTORS]
    for variant in (*GENVAL, *SPLIT):
        tasks.append(evaluation(f"rl_eval/{variant}_test_gen", variant, PERSONA_NAMES, GEN, 1))
        tasks.append(evaluation(f"rl_eval/{variant}_test_bench", variant, PERSONA_NAMES,
                                BENCH, 50))
    for name, extra in (("argmax", ("--deterministic",)), ("sh4", ("--shield", "4")),
                        ("sh6", ("--shield", "6"))):
        tasks.append(evaluation(f"lookahead/eval/s0_{name}_all", GENVAL[0], PERSONA_NAMES, GEN, 1,
                                *extra))
    for seed, variant in enumerate(PBONUS):
        tasks.append(evaluation(f"lookahead/eval/pbonus_s{seed}_all", variant, COLLECTORS, GEN, 1))
    # 3 mln wezlow na partie: malo workerow, bo pamiec dzieli z treningami
    tasks += native_tests("ucb1_3m", RESULTS_DIR / "ucb1_test.csv", 3_000_000, bench=False,
                          workers=3)
    tasks += lookahead_tasks()
    return tasks


def log(message: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {message}"
    print(line, flush=True)
    with LOG_FILE.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def start(task: Task) -> subprocess.Popen:
    if task.partial:
        shutil.rmtree(task.partial[0], ignore_errors=True)
    for index, argument in enumerate(task.command):
        if argument == "--out":
            Path(task.command[index + 1]).parent.mkdir(parents=True, exist_ok=True)
    path = STATE_DIR / f"{task.name.replace('/', '__')}.log"
    flags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    with path.open("w", encoding="utf-8") as output:
        return subprocess.Popen([sys.executable, str(PROJECT_ROOT / "run.py"), *task.command],
                                cwd=PROJECT_ROOT, stdin=subprocess.DEVNULL, stdout=output,
                                stderr=subprocess.STDOUT, creationflags=flags)


def finish(task: Task, code: int) -> bool:
    if code == 0 and task.partial:
        partial, target = task.partial
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(partial, target)
    return code == 0 and task.done()


def run(tasks: list[Task], cores: int, gpu_slots: int) -> bool:
    done = {task.name for task in tasks if task.done()}
    waiting = [task for task in tasks if task.name not in done]
    running: dict[str, tuple[Task, subprocess.Popen, float]] = {}
    failed: set[str] = set()
    log(f"start: {len(waiting)} zadan do policzenia, {len(done)} gotowych")
    while waiting or running:
        for name, (task, process, started) in list(running.items()):
            code = process.poll()
            if code is None:
                continue
            del running[name]
            good = finish(task, code)
            (done if good else failed).add(name)
            minutes = (time.monotonic() - started) / 60
            log(f"{'gotowe' if good else f'BLAD (kod {code})'}: {name} ({minutes:.1f} min)")
        for task in list(waiting):
            if failed.intersection(task.needs):
                waiting.remove(task)
                failed.add(task.name)
                log(f"pominiete, brak wejscia: {task.name}")
                continue
            used = sum(other.cores for other, _, _ in running.values())
            on_gpu = sum(other.gpu for other, _, _ in running.values())
            fits = used + task.cores <= cores and (not task.gpu or on_gpu < gpu_slots)
            if fits and done.issuperset(task.needs):
                waiting.remove(task)
                running[task.name] = (task, start(task), time.monotonic())
                log(f"start: {task.name}")
        time.sleep(2)
    log(f"koniec: {len(done)} gotowych, {len(failed)} nieudanych")
    return not failed


def running_pid() -> int | None:
    """PID dzialajacego potoku; plik po przerwanym potoku jest pomijany."""

    if not PID_FILE.exists():
        return None
    pid = PID_FILE.read_text(encoding="utf-8").strip()
    if os.name == "nt":
        query = ["tasklist", "/FI", f"PID eq {pid}", "/FI", "IMAGENAME eq python.exe", "/NH"]
        alive = pid in subprocess.run(query, capture_output=True, text=True).stdout.split()
    else:
        alive = Path(f"/proc/{pid}").exists()
    return int(pid) if alive else None


def stop() -> None:
    pid = running_pid()
    if pid is None:
        print("potok nie dziala")
    elif os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], check=False)
    else:
        subprocess.run(["pkill", "-TERM", "-P", str(pid)], check=False)
        os.kill(pid, 15)


def status(tasks: list[Task]) -> None:
    pid = running_pid()
    done = [task for task in tasks if task.done()]
    print(f"potok {'dziala, PID ' + str(pid) if pid else 'nie dziala'}; "
          f"gotowe {len(done)}/{len(tasks)} zadan")
    groups: dict[str, list[bool]] = {}
    for task in tasks:
        group = task.name.split("/")[0]
        groups.setdefault(group, []).append(task in done)
    for group, states in groups.items():
        print(f"  {group:22} {sum(states)}/{len(states)}")
    for curve in sorted(PARTIAL_DIR.glob("*/*/curve.csv")):
        last = curve.read_text(encoding="utf-8").splitlines()[-1].split(",")
        best = json.loads((curve.parent / "best.json").read_text(encoding="utf-8"))
        print(f"  w toku {curve.parent.parent.name}/{curve.parent.name}: "
              f"{int(last[0]) / 1e6:.1f} mln krokow, {float(last[1]) / 60:.0f} min, "
              f"najlepsza walidacja {best['val_utility']:.3f}"
              f" przy {best['timesteps'] / 1e6:.1f} mln")
    if LOG_FILE.exists():
        print("\nostatnie wpisy:")
        print("\n".join(LOG_FILE.read_text(encoding="utf-8").splitlines()[-8:]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--status", action="store_true", help="pokaz postep i nic nie licz")
    parser.add_argument("--stop", action="store_true", help="zatrzymaj dzialajacy potok")
    parser.add_argument("--dry-run", action="store_true", help="wypisz brakujace komendy")
    parser.add_argument("--cores", type=int, default=max(2, (os.cpu_count() or 4) - 2))
    parser.add_argument("--gpu-slots", type=int, default=4, help="ile treningow PPO naraz")
    args = parser.parse_args()
    if args.stop:
        stop()
        return 0
    tasks = build_tasks()
    if args.status:
        status(tasks)
        return 0
    if args.dry_run:
        for task in tasks:
            if not task.done():
                print("run.py", *task.command)
        return 0
    if (pid := running_pid()) is not None:
        print(f"potok juz dziala, PID {pid}")
        return 1
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
    try:
        complete = run(tasks, args.cores, args.gpu_slots)
        if complete:  # raport czyta komplet ramion
            code = subprocess.call([sys.executable, str(PROJECT_ROOT / "run.py"), "raport"])
            log("raport gotowy" if code == 0 else f"BLAD raportu (kod {code})")
    finally:
        PID_FILE.unlink(missing_ok=True)
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
