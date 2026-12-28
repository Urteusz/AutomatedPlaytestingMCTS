"""Eksperyment MCTS wedlug protokolu artykulu (Tabela II)."""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import IO

from minidungeons.domain.engine import generated_seed
from minidungeons.domain.md2_search import (
    STANDARD,
    MiniDungeonSearch,
    conventions_label,
    conventions_of,
    policy_file_settings,
)
from minidungeons.domain.personas import PERSONA_NAMES
from minidungeons.domain.selection_policy import (
    SelectionPolicy,
    UCB1Policy,
    evolved_policy_for,
)
from minidungeons.domain.splits import test_generated_maps
from minidungeons.infrastructure.experiment_runner import (
    CsvSchema,
    ResultKey,
    Row,
    Task,
    configure_parent_interrupts,
    durable_writer,
    load_results,
    mean_with_ci95,
    needs_header,
    run_in_pool,
)
from minidungeons.infrastructure.paths import (
    EVOLVED_POLICIES_PATH,
    MD2_BENCHMARK_DIR,
    RESULTS_DIR,
)
from minidungeons.infrastructure.traces import trace_path_for, trace_record, write_trace

SEARCH_POLICY = "tree_terminal_only"
TREE_POLICIES = ("ucb1", "evolved", "ours")

# None = domyslny plik formul, czyli eq. 6-9 z artykulu
POLICY_FILES = {
    "evolved": None,
    "ours": EVOLVED_POLICIES_PATH,
}
DEFAULT_OUT = {
    "ucb1": RESULTS_DIR / "ucb1_tree_terminal.csv",
    "evolved": RESULTS_DIR / "evolved_tree_terminal.csv",
    "ours": RESULTS_DIR / "gp_evolved.csv",
}

SCHEMA = CsvSchema(
    fields=(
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
        "time_sec",
    ),
    key=("persona", "map", "trial"),
    integers=frozenset({"trial", "win", "died", "turns", "steps", "health_left", "iterations"}),
    floats=frozenset(
        {"monster_ratio", "potion_ratio", "treasure_ratio", "interactive_ratio", "time_sec"}
    ),
)

TABLE_PERSONAS = (
    ("R", "runner"),
    ("MK", "monster_killer"),
    ("TC", "treasure_collector"),
    ("C", "completionist"),
)
# (etykieta, kolumna CSV, czy wypisac jako procent)
TABLE_METRICS = (
    ("Monsters", "monster_ratio", True),
    ("Potions", "potion_ratio", True),
    ("Treasures", "treasure_ratio", True),
    ("Interactive Objects", "interactive_ratio", True),
    ("Win Rate", "win", True),
    ("Time (sec)", "time_sec", False),
)
TABLE_TITLES = {
    "ucb1": "UCB1 BASELINE",
    "evolved": "EVOLVED TREE POLICY (eq. 6-9 z artykulu)",
    "ours": "WLASNA EWOLUCJA GP",
}
LABEL_WIDTH = 21
VALUE_WIDTH = 16


def settings_for(tree_policy: str, policies: str | None = None) -> dict[str, str]:
    """Konwencje z pliku formul (`policies`; dla UCB1 tylko konwencje), bez pliku:
    UCB1 w obowiazujacych, formuly w zapisanych w swoim domyslnym pliku."""

    if tree_policy not in TREE_POLICIES:
        raise ValueError(f"Nieznana tree policy {tree_policy!r}; mam: {TREE_POLICIES}")
    if policies is not None:
        return policy_file_settings(policies)
    if tree_policy == "ucb1":
        return dict(STANDARD)
    return policy_file_settings(POLICY_FILES[tree_policy])


def search_policy_label(tree_policy: str, policies: str | None = None) -> str:
    settings = settings_for(tree_policy, policies)
    return f"{tree_policy}+{SEARCH_POLICY};{conventions_label(settings)}"


def build_policy(tree_policy: str, persona: str, policies: str | None = None) -> SelectionPolicy:
    """Polityki tworzymy w workerze - skompilowana formula nie jest picklowalna."""

    if tree_policy == "ucb1":
        return UCB1Policy()
    return evolved_policy_for(persona, path=policies or POLICY_FILES[tree_policy],
                              pe_mode=settings_for(tree_policy, policies)["pe_mode"])


def run_one(
    map_path: str, persona: str, trial: int, time_limit: float, tree_policy: str = "ucb1",
    policies: str | None = None,
) -> Row:
    settings = settings_for(tree_policy, policies)
    agent = MiniDungeonSearch(map_path, policy=build_policy(tree_policy, persona, policies),
                              conventions=conventions_of(settings))
    start = time.perf_counter()
    metrics = agent.play_single_tree(persona, time_limit_s=time_limit, seed=trial,
                                     fallback=settings["fallback"])
    elapsed = time.perf_counter() - start
    map_name = Path(map_path).stem
    trajectory = trace_record(
        persona=persona,
        map_name=map_name,
        trial=trial,
        actions=agent.played,
        path=agent.path,
        from_tree=agent.from_tree,
    )
    return {
        # slad wraca osobnym kluczem; zapis do CSV zdejmuje go przed wierszem
        "trajectory": trajectory,
        "persona": persona,
        "map": map_name,
        "trial": trial,
        "search_policy": search_policy_label(tree_policy, policies),
        "win": int(metrics["reached_exit"]),
        "died": int(metrics["died"]),
        "turns": metrics["turns"],
        "steps": metrics["steps"],
        "health_left": metrics["health_left"],
        "monster_ratio": round(metrics["monster_ratio"], 3),
        "potion_ratio": round(metrics["potion_ratio"], 3),
        "treasure_ratio": round(metrics["treasure_ratio"], 3),
        "interactive_ratio": round(metrics["interactive_ratio"], 3),
        "iterations": metrics["iterations"],
        "time_sec": round(elapsed, 1),
    }


# --- Tabela II ---


def format_table_value(mean: float, ci95: float, percentage: bool) -> str:
    if percentage:
        return f"{mean * 100:.0f}% ± {ci95 * 100:.0f}%"
    decimals = 1 if abs(mean) < 10 else 0
    return f"{mean:.{decimals}f} ± {ci95:.{decimals}f}"


def _table_cell(rows: Sequence[Row], field_name: str, percentage: bool) -> str:
    if not rows:
        return "-"
    mean, ci95 = mean_with_ci95([float(row[field_name]) for row in rows])
    return format_table_value(mean, ci95, percentage)


def _table_line(label: str, cells: Sequence[object]) -> str:
    return f"{label:<{LABEL_WIDTH}}" + "".join(f"{cell:>{VALUE_WIDTH}}" for cell in cells)


def summarize(rows: list[Row], tree_policy: str = "ucb1") -> None:
    """Wypisz wyniki jednej polityki w ukladzie Tabeli II z artykulu."""

    grouped = {
        persona: [row for row in rows if row["persona"] == persona]
        for _, persona in TABLE_PERSONAS
    }
    title = TABLE_TITLES.get(tree_policy, tree_policy)
    print(f"\n=== {title} - TABELA II (srednia ± 95% CI) ===")
    print(_table_line("Metric", [short for short, _ in TABLE_PERSONAS]))
    for label, field_name, percentage in TABLE_METRICS:
        cells = [_table_cell(grouped[persona], field_name, percentage) for persona in grouped]
        print(_table_line(label, cells))
    print(_table_line("Liczba prob (n)", [len(persona_rows) for persona_rows in grouped.values()]))


# --- linia polecen ---


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--time-limit", type=float, default=300.0)
    parser.add_argument("--personas", nargs="*", default=list(PERSONA_NAMES))
    parser.add_argument("--maps", nargs="*", default=None)
    parser.add_argument("--test-generated", type=int, default=0,
                        help="dolacz tyle map testowych genN z domain/splits.py")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument(
        "--policy",
        choices=TREE_POLICIES,
        default="ucb1",
        help="tree policy: UCB1 (baseline) albo ewoluowane formuly eq. 6-9",
    )
    parser.add_argument(
        "--policies", default=None,
        help="plik formul (data/rules/*.json); jego konwencje obowiazuja tez UCB1",
    )
    parser.add_argument(
        "--out", type=Path, default=None,
        help="domyslnie data/results/<policy>_tree_terminal.csv",
    )
    parser.add_argument(
        "--traces", type=Path, default=None,
        help="plik JSONL ze sladami partii (domyslnie <out>_paths.jsonl)",
    )
    parser.add_argument(
        "--no-traces", action="store_true",
        help="nie zapisuj sladow partii, tylko metryki w CSV",
    )
    parser.add_argument(
        "--restart", action="store_true",
        help="nadpisz istniejacy CSV zamiast automatycznie wznowic eksperyment",
    )
    parser.add_argument(
        "--report-only", action="store_true",
        help="tylko wypisz Tabele II z istniejacego --out; nie uruchamiaj zadnej proby",
    )
    return parser


def report_only(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.restart:
        parser.error("--report-only i --restart wykluczaja sie")
    if not args.out.exists():
        parser.error(f"nie znaleziono pliku z wynikami: {args.out}")
    try:
        saved = load_results(args.out, SCHEMA)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if not saved:
        parser.error(f"{args.out} nie zawiera zadnych wynikow")
    print(f"Wczytano {len(saved)} prob z: {args.out}")
    summarize(list(saved.values()), args.policy)


def validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.trials < 0:
        parser.error("--trials nie moze byc ujemne")
    if args.time_limit < 0:
        parser.error("--time-limit nie moze byc ujemny")
    if args.workers < 1:
        parser.error("--workers musi wynosic co najmniej 1")


def select_maps(names: Sequence[str] | None, generated: int = 0) -> list[Path]:
    """Mapy benchmarku (wszystkie albo wybrane), `genN` z `names` i `generated` map
    testowych z generatora (`domain/splits.py`)."""

    map_paths = sorted(MD2_BENCHMARK_DIR.glob("map??.txt"))
    if names:
        map_paths = [path for path in map_paths if path.stem in set(names)]
    extra = [name for name in names or () if generated_seed(name) is not None]
    return map_paths + [Path(name) for name in (*extra, *test_generated_maps(generated))]


def task_key(task: Task) -> ResultKey:
    """Klucz CSV (persona, mapa, proba) z krotki argumentow `run_one`."""

    map_path, persona, trial = task[0], task[1], task[2]
    return persona, Path(str(map_path)).stem, int(trial)  # type: ignore[return-value]


def load_existing(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> dict[ResultKey, Row]:
    if args.restart:
        return {}
    try:
        return load_results(args.out, SCHEMA)
    except ValueError as error:
        parser.error(str(error))


def make_reporter(
    append: Callable[[Row], None],
    results: dict[ResultKey, Row],
    total: int,
    trace_handle: IO[str] | None,
) -> Callable[[Row], None]:
    """Callback puli: zdejmij slad, odsiej duplikat, zapisz wiersz, zamelduj."""

    def on_result(row: Row) -> None:
        trajectory = row.pop("trajectory", None)
        key = SCHEMA.row_key(row)
        if key in results:
            return
        if trace_handle is not None and trajectory is not None:
            write_trace(trace_handle, trajectory)
        append(row)
        results[key] = row
        print(
            f"[{len(results)}/{total}] {row['persona']:18s} {row['map']} "
            f"trial={int(row['trial']):2d} win={row['win']} died={row['died']} "
            f"iter={row['iterations']} ({row['time_sec']}s)",
            flush=True,
        )

    return on_result


def run_tasks(
    args: argparse.Namespace,
    tasks: Sequence[Task],
    results: dict[ResultKey, Row],
    total: int,
    trace_path: Path | None,
) -> bool:
    """Dopisuj wyniki do CSV (i slady do JSONL) w miare liczenia; True po Ctrl+C."""

    create_file = needs_header(args.out, restart=args.restart)
    mode = "w" if create_file else "a"
    with ExitStack() as stack:
        handle = stack.enter_context(args.out.open(mode, newline="", encoding="utf-8"))
        append = durable_writer(handle, SCHEMA, write_header=create_file)
        trace_handle = None
        if trace_path is not None:
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            trace_handle = stack.enter_context(trace_path.open(mode, encoding="utf-8"))
        if not tasks:
            return False
        return run_in_pool(
            run_one,
            tasks,
            workers=args.workers,
            on_result=make_reporter(append, results, total, trace_handle),
        )


def main() -> None:
    configure_parent_interrupts()
    parser = build_parser()
    args = parser.parse_args()
    if args.out is None:
        args.out = DEFAULT_OUT[args.policy]

    if args.report_only:
        report_only(parser, args)
        return

    validate_args(args, parser)
    map_paths = select_maps(args.maps, args.test_generated)
    all_tasks: list[Task] = [
        (str(map_path), persona, trial, args.time_limit, args.policy, args.policies)
        for persona in args.personas
        for map_path in map_paths
        for trial in range(args.trials)
    ]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    existing_results = load_existing(args, parser)
    requested_keys = {task_key(task) for task in all_tasks}
    label = search_policy_label(args.policy, args.policies)
    foreign = {str(row["search_policy"]) for row in existing_results.values()} - {label}
    if foreign:
        parser.error(f"{args.out} ma wyniki w innych konwencjach {sorted(foreign)}, "
                     f"a teraz liczymy {label}; podaj inny --out albo --restart")
    results = {key: row for key, row in existing_results.items() if key in requested_keys}
    unrelated_count = len(existing_results) - len(results)
    tasks = [task for task in all_tasks if task_key(task) not in results]
    total = len(all_tasks)
    print(
        f"{total} gier (persony={args.personas}, mapy={len(map_paths)}, "
        f"proby={args.trials}, limit={args.time_limit:.0f}s, workers={args.workers}); "
        f"policy={label}, zapisane={len(results)}, pozostalo={len(tasks)}",
        flush=True,
    )
    if unrelated_count:
        print(
            f"Uwaga: CSV zawiera tez {unrelated_count} wynikow spoza aktualnego zakresu; "
            "pozostaja w pliku, ale nie sa liczone w tym podsumowaniu.",
            flush=True,
        )

    start = time.perf_counter()
    trace_path = None if args.no_traces else (args.traces or trace_path_for(args.out))
    interrupted = run_tasks(args, tasks, results, total, trace_path)

    print(f"\nczas calosci: {(time.perf_counter() - start) / 3600:.2f} h")
    summarize(list(results.values()), args.policy)
    print(f"wyniki: {args.out}")
    if trace_path is not None:
        print(f"slady partii: {trace_path}")
    if interrupted:
        print(
            f"Eksperyment wstrzymany ({len(results)}/{total}). "
            "Uruchom ponownie identyczna komende, aby kontynuowac.",
            flush=True,
        )


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass
    main()
