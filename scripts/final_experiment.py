"""Finalny, wznawialny przebieg porownawczy UCB1 vs eq. (6)-(9).

Domyslne ustawienia odpowiadaja konwencjom odzyskanym z kodu autorow:
PE w [0, 1], pathfinder PE bez krawedzi portali, IC=(MS+PD+TO)/3,
axis8/permissive z glownego rulesetu oraz budzet 20 000 iteracji.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from minidungeons.domain.engine import Conventions, generated_seed  # noqa: E402
from minidungeons.domain.md2_search import STANDARD, MiniDungeonSearch  # noqa: E402
from minidungeons.domain.personas import PERSONA_NAMES  # noqa: E402
from minidungeons.domain.selection_policy import (  # noqa: E402
    UCB1Policy,
    evolved_policy_for,
)
from minidungeons.domain.splits import test_generated_maps  # noqa: E402
from minidungeons.infrastructure.experiment_runner import (  # noqa: E402
    CsvSchema,
    configure_parent_interrupts,
    durable_writer,
    load_results,
    needs_header,
    run_in_pool,
)
from minidungeons.infrastructure.paths import MD2_BENCHMARK_DIR  # noqa: E402
from minidungeons.infrastructure.traces import (  # noqa: E402
    load_traces,
    trace_path_for,
    trace_record,
    write_trace,
)

OURS_POLICIES = ROOT / "data" / "rules" / "evolved_policies.json"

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

TrialKey = tuple[str, str, int]


def make_policy(policy_name: str, persona: str, policies: str | None, pe_mode: str):
    # "evolved" = eq. 6-9 z artykulu (data/rules/tree_policies.json),
    # "ours" = formuly z wlasnej ewolucji GP (data/rules/evolved_policies.json)
    if policy_name == "ucb1":
        return UCB1Policy()
    if policy_name == "ours":
        return evolved_policy_for(persona, path=Path(policies or OURS_POLICIES), pe_mode=pe_mode)
    return evolved_policy_for(persona, pe_mode=pe_mode)


def run_one(
    map_path: str,
    persona: str,
    trial: int,
    iterations: int,
    policy_name: str,
    fallback: str,
    utility_pe: str,
    time_limit: float | None,
    policies: str | None,
    pe_mode: str,
    pe_portals: str,
    ic_mode: str,
) -> dict[str, object]:
    policy = make_policy(policy_name, persona, policies, pe_mode)
    conventions = Conventions(utility_pe=utility_pe, ic_mode=ic_mode, pe_portals=pe_portals)
    agent = MiniDungeonSearch(map_path, policy=policy, conventions=conventions)
    start = time.perf_counter()
    metrics = agent.play_single_tree(
        persona,
        time_limit_s=time_limit,
        seed=trial,
        max_iterations=None if time_limit else iterations,
        fallback=fallback,
    )
    elapsed = time.perf_counter() - start
    map_name = Path(map_path).stem
    return {
        "trajectory": trace_record(
            persona=persona,
            map_name=map_name,
            trial=trial,
            actions=agent.played,
            path=agent.path,
            from_tree=agent.from_tree,
        ),
        "persona": persona,
        "map": map_name,
        "trial": trial,
        "search_policy": (
            f"{policy_name}+tree_terminal_only;pe={pe_mode};pe_portals={pe_portals}"
            f";ic={ic_mode};fallback={fallback};upe={utility_pe}"
        ),
        "win": int(metrics["reached_exit"]),
        "died": int(metrics["died"]),
        "turns": metrics["turns"],
        "steps": metrics["steps"],
        "health_left": metrics["health_left"],
        "monster_ratio": round(float(metrics["monster_ratio"]), 3),
        "potion_ratio": round(float(metrics["potion_ratio"]), 3),
        "treasure_ratio": round(float(metrics["treasure_ratio"]), 3),
        "interactive_ratio": round(float(metrics["interactive_ratio"]), 3),
        "iterations": metrics["iterations"],
        "time_sec": round(elapsed, 3),
    }


def row_key(row: dict) -> TrialKey:
    """Klucz wiersza CSV albo sladu."""

    return str(row["persona"]), str(row["map"]), int(row["trial"])


def task_key(task: tuple) -> TrialKey:
    map_path, persona, trial = task[:3]
    return str(persona), Path(map_path).stem, int(trial)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--policy", choices=("evolved", "ucb1", "ours"), required=True)
    parser.add_argument("--iterations", type=int, default=20_000)
    parser.add_argument("--time-limit", type=float, default=None)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--personas", nargs="*", default=list(PERSONA_NAMES))
    parser.add_argument("--maps", nargs="*", default=None)
    parser.add_argument("--test-generated", type=int, default=0,
                        help="dolacz tyle map testowych genN z domain/splits.py")
    # konwencje: domyslnie obowiazujace (md2_search.STANDARD)
    parser.add_argument("--pe-mode", choices=("binary", "normalized", "manhattan", "graded"),
                        default=STANDARD["pe_mode"])
    parser.add_argument("--pe-portals", choices=("on", "off"), default=STANDARD["pe_portals"])
    parser.add_argument("--ic-mode", choices=("mean3", "combined"), default=STANDARD["ic_mode"])
    parser.add_argument("--fallback", choices=("utility", "mean", "visits"),
                        default=STANDARD["fallback"])
    parser.add_argument("--utility-pe", choices=("binary", "normalized", "manhattan"),
                        default=STANDARD["utility_pe"])
    parser.add_argument(
        "--policies", default=None,
        help="inny plik formul dla --policy ours (domyslnie data/rules/evolved_policies.json)",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--traces", type=Path, default=None)
    parser.add_argument("--restart", action="store_true")
    return parser


def select_maps(names: Sequence[str] | None, generated: int = 0) -> list[Path]:
    """Mapy benchmarku (wszystkie albo wybrane), `genN` z `names` i `generated` map
    testowych z generatora (`domain/splits.py`)."""

    map_paths = sorted(MD2_BENCHMARK_DIR.glob("map??.txt"))
    if names:
        map_paths = [path for path in map_paths if path.stem in set(names)]
    extra = [name for name in names or () if generated_seed(name) is not None]
    return map_paths + [Path(name) for name in (*extra, *test_generated_maps(generated))]


def build_tasks(args: argparse.Namespace, map_paths: list[Path]) -> list[tuple]:
    """Argumenty `run_one` w jej kolejnosci; `run_in_pool` rozpakowuje je na wywolanie."""

    return [
        (
            str(map_path),
            persona,
            trial,
            args.iterations,
            args.policy,
            args.fallback,
            args.utility_pe,
            args.time_limit,
            args.policies,
            args.pe_mode,
            args.pe_portals,
            args.ic_mode,
        )
        for persona in args.personas
        for map_path in map_paths
        for trial in range(args.trials)
    ]


def main() -> None:
    configure_parent_interrupts()
    args = build_parser().parse_args()
    if args.iterations < 1 or args.trials < 0 or args.workers < 1:
        raise SystemExit("iterations/workers musza byc dodatnie, trials nieujemne")

    output = args.out or ROOT / "data" / "results" / f"final_{args.tag}.csv"
    traces = args.traces or trace_path_for(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks(args, select_maps(args.maps, args.test_generated))

    # proba jest gotowa dopiero, gdy ma i wiersz CSV, i slad
    existing = {} if args.restart else load_results(output, SCHEMA)
    trace_keys: set[TrialKey] = set()
    if not args.restart and traces.exists():
        trace_keys = {row_key(record) for record in load_traces(traces)}
    requested = {task_key(task) for task in tasks}
    results = {key: row for key, row in existing.items() if key in requested}
    missing = [
        task for task in tasks
        if task_key(task) not in results or task_key(task) not in trace_keys
    ]
    print(
        f"{len(tasks)} gier, policy={args.policy}, tag={args.tag}, iter={args.iterations}, "
        f"workers={args.workers}; CSV={len(results)}, slady={len(trace_keys & requested)}, "
        f"pozostalo={len(missing)}",
        flush=True,
    )

    csv_new = needs_header(output, restart=args.restart)
    trace_mode = "w" if args.restart else "a"
    started = time.perf_counter()
    with (
        output.open("w" if csv_new else "a", newline="", encoding="utf-8") as csv_handle,
        traces.open(trace_mode, encoding="utf-8") as trace_handle,
    ):
        append = durable_writer(csv_handle, SCHEMA, write_header=csv_new)

        def store(row: dict[str, object]) -> None:
            trajectory = row.pop("trajectory")
            key = row_key(row)
            if key not in trace_keys:
                write_trace(trace_handle, trajectory)  # type: ignore[arg-type]
                os.fsync(trace_handle.fileno())
                trace_keys.add(key)
            if key not in results:
                append(row)
                results[key] = row
            print(
                f"[{len(results)}/{len(tasks)}] {row['persona']:18s} {row['map']} "
                f"trial={int(row['trial']):2d} win={row['win']} "
                f"iter={row['iterations']} ({float(row['time_sec']):.3f}s)",
                flush=True,
            )

        interrupted = run_in_pool(run_one, missing, workers=args.workers, on_result=store)

    elapsed = time.perf_counter() - started
    wins = sum(int(row["win"]) for row in results.values())
    print(
        f"Gotowe {len(results)}/{len(tasks)}, wygrane={wins}, czas={elapsed / 60:.1f} min\n"
        f"CSV: {output}\nSlady: {traces}",
        flush=True,
    )
    if interrupted:
        print("Przerwano bez utraty gotowych prob; uruchom ponownie te sama komende.")


if __name__ == "__main__":
    main()
