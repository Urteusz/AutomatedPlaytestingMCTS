"""Ewolucja tree policy GP wedlug protokolu artykulu (sekcja VI-A).

Zwycieskie uruchomienie wybiera sie po glownej metryce persony, nie po fitnessie.
Z `--val-maps` najlepsza formula kazdej generacji gra tez na mapach walidacyjnych
(`domain/splits.py`, te same co w PPO): uruchomienie konczy sie, gdy walidacja nie
poprawia sie przez `--patience` generacji, a jego wynikiem jest formula najlepsza na
walidacji; wybor runu idzie wtedy po metrykach walidacyjnych.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from minidungeons.domain.engine import (
    IC_MODES,
    PE_PORTAL_MODES,
    UTILITY_PE_MODES,
    generated_seed,
)
from minidungeons.domain.evolution import GenerationStats, evolve
from minidungeons.domain.expression import PE_MODES, Expr, size, to_infix
from minidungeons.domain.gp_fitness import (
    CORE_METRIC,
    TRAINING_MAP_NAMES,
    evaluate_playthrough,
)
from minidungeons.domain.mcts import FALLBACKS
from minidungeons.domain.md2_search import STANDARD
from minidungeons.domain.personas import PERSONA_NAMES
from minidungeons.domain.splits import training_seed, validation_maps
from minidungeons.infrastructure.experiment_runner import (
    CsvSchema,
    Row,
    configure_parent_interrupts,
    durable_writer,
    needs_header,
    run_in_pool,
)
from minidungeons.infrastructure.paths import (
    EVOLVED_POLICIES_PATH,
    MD2_BENCHMARK_DIR,
    RESULTS_DIR,
)

DEFAULT_LOG = RESULTS_DIR / "gp_generations.csv"
DEFAULT_OUT = RESULTS_DIR / "gp_runs.json"

SCHEMA = CsvSchema(
    fields=(
        "persona",
        "run",
        "generation",
        "best_fitness",
        "mean_fitness",
        "unique",
        "size",
        "playthroughs",
        "seconds",
        "formula",
        "val_utility",
        "val_core",
    ),
    key=("persona", "run", "generation"),
    integers=frozenset({"run", "generation", "unique", "size", "playthroughs"}),
    floats=frozenset({"best_fitness", "mean_fitness", "seconds", "val_utility", "val_core"}),
)

# (formula, mapa, seed) - jedna partia fitnessu
PlaythroughKey = tuple[str, str, int]


def generated_maps(seed: int, generation: int, count: int) -> dict[str, Path]:
    """`count` map `genN` dla generacji; ten sam (seed, generacja) daje te same mapy."""

    rng = random.Random(f"{seed}:{generation}")
    names = [f"gen{training_seed(rng)}" for _ in range(count)]
    return {name: Path(name) for name in names}


class PooledFitness:
    """Fitness populacji w puli procesow, z deduplikacja formul i cache miedzy generacjami."""

    def __init__(
        self,
        persona: str,
        map_paths: Sequence[Path],
        *,
        seeds: Sequence[int],
        max_iterations: int,
        pe_mode: str,
        workers: int,
        utility_pe: str = STANDARD["utility_pe"],
        ic_mode: str = STANDARD["ic_mode"],
        fallback: str = STANDARD["fallback"],
        pe_portals: str = STANDARD["pe_portals"],
        generated: int = 0,
        map_seed: int = 0,
    ) -> None:
        self.persona = persona
        self.fixed_maps = {path.stem: path for path in map_paths}
        self.map_paths = dict(self.fixed_maps)
        # co generacje `generated` nowych map z generatora, jak epizody PPO z `--generated`
        self.generated = generated
        self.map_seed = map_seed
        self.generation = 0
        self.seeds = tuple(seeds)
        self.max_iterations = max_iterations
        self.pe_mode = pe_mode
        self.utility_pe = utility_pe
        self.ic_mode = ic_mode
        self.fallback = fallback
        self.pe_portals = pe_portals
        self.workers = workers
        self.utilities: dict[PlaythroughKey, float] = {}
        self.cores: dict[PlaythroughKey, float] = {}
        # partie policzone w ostatniej generacji (bez trafien w cache)
        self.playthroughs = 0

    def _task(self, formula: str, map_path: Path, seed: int) -> tuple[object, ...]:
        """Argumenty `evaluate_playthrough` w kolejnosci jej sygnatury."""

        return (
            formula,
            self.persona,
            str(map_path),
            seed,
            self.max_iterations,
            self.pe_mode,
            self.utility_pe,
            self.ic_mode,
            self.fallback,
            self.pe_portals,
        )

    def _store(self, row: Row) -> None:
        key = (str(row["formula"]), str(row["map"]), int(row["seed"]))  # type: ignore[arg-type]
        self.utilities[key] = float(row["utility"])  # type: ignore[arg-type]
        self.cores[key] = float(row["core"])  # type: ignore[arg-type]

    def _missing(
        self,
        formulas: Sequence[str],
        maps: dict[str, Path] | None = None,
        seeds: Sequence[int] | None = None,
    ) -> list[tuple[object, ...]]:
        tasks: list[tuple[object, ...]] = []
        queued: set[PlaythroughKey] = set()
        for formula in formulas:
            for map_name, map_path in (self.map_paths if maps is None else maps).items():
                for seed in self.seeds if seeds is None else seeds:
                    key = (formula, map_name, seed)
                    if key in self.utilities or key in queued:
                        continue
                    queued.add(key)
                    tasks.append(self._task(formula, map_path, seed))
        return tasks

    def _mean(
        self,
        table: dict[PlaythroughKey, float],
        formula: str,
        maps: dict[str, Path] | None = None,
        seeds: Sequence[int] | None = None,
    ) -> float:
        values = [
            table[(formula, map_name, seed)]
            for map_name in (self.map_paths if maps is None else maps)
            for seed in (self.seeds if seeds is None else seeds)
        ]
        return sum(values) / len(values)

    def _run(self, tasks: list[tuple[object, ...]]) -> None:
        if not tasks:
            return
        # globalna nazwa modulu, bo native/evolve_native.py podmienia ja na wersje C++
        interrupted = run_in_pool(
            evaluate_playthrough, tasks, workers=self.workers, on_result=self._store
        )
        if interrupted:
            raise KeyboardInterrupt

    def scores(self, population: Sequence[Expr]) -> list[float]:
        """`FitnessFn` dla `evolution.evolve` - wyzej znaczy lepiej."""

        if self.generated:
            self.generation += 1
            new_maps = generated_maps(self.map_seed, self.generation, self.generated)
            self.map_paths = {**self.fixed_maps, **new_maps}
        formulas = [to_infix(tree) for tree in population]
        tasks = self._missing(formulas)
        self.playthroughs = len(tasks)
        self._run(tasks)
        return [self._mean(self.utilities, formula) for formula in formulas]

    def validate(
        self, formula: str, maps: dict[str, Path], seeds: Sequence[int]
    ) -> tuple[float, float]:
        """Srednia utility i glowna metryka persony formuly na mapach walidacyjnych."""

        self._run(self._missing([formula], maps, seeds))
        return (self._mean(self.utilities, formula, maps, seeds),
                self._mean(self.cores, formula, maps, seeds))

    def core_value(self, formula: str) -> float:
        """Glowna metryka persony dla formuly policzonej juz w fitnessie."""

        return self._mean(self.cores, formula)


def format_duration(seconds: float) -> str:
    hours, rest = divmod(int(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours:d}:{minutes:02d}:{secs:02d}"


# --- jedno uruchomienie GP ---


def _generation_row(
    persona: str,
    run_index: int,
    stats: GenerationStats,
    playthroughs: int,
    seconds: float,
    validation: tuple[float, float] | None,
) -> Row:
    return {
        "persona": persona,
        "run": run_index,
        "generation": stats.generation,
        "best_fitness": round(stats.best_fitness, 6),
        "mean_fitness": round(stats.mean_fitness, 6),
        "unique": stats.unique_chromosomes,
        "size": size(stats.best_expression),
        "playthroughs": playthroughs,
        "seconds": round(seconds, 3),
        "formula": to_infix(stats.best_expression),
        "val_utility": None if validation is None else round(validation[0], 6),
        "val_core": None if validation is None else round(validation[1], 6),
    }


def _print_generation(
    persona: str,
    run_index: int,
    args: argparse.Namespace,
    stats: GenerationStats,
    playthroughs: int,
    elapsed: float,
    validation: tuple[float, float] | None,
) -> None:
    eta = elapsed / stats.generation * (args.generations - stats.generation)
    val = "" if validation is None else f"  val={validation[0]:+.4f}"
    print(
        f"[{persona} run {run_index + 1}/{args.runs}] {stats.line()}{val}  "
        f"partii={playthroughs:>3d}  {format_duration(elapsed)}"
        f" eta {format_duration(eta)}",
        flush=True,
    )


def run_evolution(
    persona: str,
    run_index: int,
    args: argparse.Namespace,
    map_paths: Sequence[Path],
    append: Callable[[Row], None],
) -> dict[str, Any]:
    """Jedno niezalezne uruchomienie GP; zwraca opis najlepszego osobnika."""

    fitness = PooledFitness(
        persona,
        map_paths,
        seeds=range(args.seeds_per_map),
        max_iterations=args.iterations,
        pe_mode=args.pe_mode,
        workers=args.workers,
        utility_pe=args.utility_pe,
        ic_mode=args.ic_mode,
        fallback=args.fallback,
        pe_portals=args.pe_portals,
        generated=args.generated,
        map_seed=args.seed + run_index,
    )
    seed = args.seed + run_index
    val_maps = {name: Path(name) for name in validation_maps(args.val_maps)}
    val_seeds = range(args.val_seeds)
    # (utility, core, formula, generacja) najlepszej formuly na walidacji
    best: tuple[float, float, str, int] | None = None
    started = time.perf_counter()
    generation_started = started
    last: GenerationStats | None = None

    for stats in evolve(
        fitness.scores,
        generations=args.generations,
        population_size=args.population,
        islands=args.islands,
        elitism=args.elitism,
        mutation_rate=args.mutation,
        seed=seed,
    ):
        formula = to_infix(stats.best_expression)
        validation = fitness.validate(formula, val_maps, val_seeds) if val_maps else None
        now = time.perf_counter()
        append(_generation_row(
            persona, run_index, stats, fitness.playthroughs, now - generation_started, validation
        ))
        _print_generation(persona, run_index, args, stats, fitness.playthroughs,
                          now - started, validation)
        generation_started = now
        last = stats
        if validation is not None and (best is None or validation[0] > best[0] + args.min_delta):
            best = (*validation, formula, stats.generation)
        if best is not None and args.patience and stats.generation - best[3] >= args.patience:
            print(f"[{persona} run {run_index + 1}] walidacja bez poprawy od generacji "
                  f"{best[3]} - stop", flush=True)
            break

    assert last is not None  # evolve zawsze oddaje co najmniej jedna generacje
    entry: dict[str, Any] = {"persona": persona, "run": run_index, "seed": seed,
                             "core_metric": CORE_METRIC[persona]}
    if best is None:
        formula = to_infix(last.best_expression)
        entry |= {"formula": formula, "fitness": round(last.best_fitness, 6),
                  "core_value": round(fitness.core_value(formula), 6)}
    else:
        entry |= {"formula": best[2], "fitness": round(best[0], 6),
                  "core_value": round(best[1], 6), "selected_on": "validation",
                  "best_generation": best[3]}
    return entry | {
        "generations": last.generation,
        "wall_time_s": round(time.perf_counter() - started, 1),
    }


# --- plik uruchomien i wybor zwyciezcow ---


def empty_runs_document() -> dict[str, Any]:
    return {"schema_version": 1, "config": {}, "runs": []}


def load_runs(path: Path) -> dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return empty_runs_document()
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def save_runs(path: Path, document: dict[str, Any]) -> None:
    """Zapis przez plik tymczasowy, zeby przerwany zapis nie zniszczyl poprzednich uruchomien."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(document, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def best_per_persona(runs: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Wybor z artykulu: po glownej metryce persony, remis rozstrzyga fitness."""

    def rank(entry: dict[str, Any]) -> tuple[float, float]:
        return float(entry["core_value"]), float(entry["fitness"])

    best: dict[str, dict[str, Any]] = {}
    for entry in runs:
        persona = str(entry["persona"])
        current = best.get(persona)
        if current is None or rank(entry) > rank(current):
            best[persona] = entry
    return best


def policies_document(runs_document: dict[str, Any], runs_path: Path) -> dict[str, Any]:
    """Plik polityk czytany przez `--policy ours`: zwycieska formula na persone i komplet
    konwencji ewolucji, bo w nich formula ma grac."""

    runs = runs_document["runs"]
    chosen = sorted(best_per_persona(runs).items())
    runs_per_persona = Counter(entry["persona"] for entry in runs)
    config = runs_document.get("config", {})
    missing = [key for key in STANDARD if key not in config]
    if missing:
        raise ValueError(f"{runs_path.name}: config bez konwencji {missing}")
    return {
        "schema_version": 1,
        "source": (
            "Wlasna ewolucja GP (cli/evolve.py), wybor po glownej metryce persony; "
            f"zrodlo: {runs_path.name}"
        ),
        **{key: config[key] for key in STANDARD},
        "policies": {persona: entry["formula"] for persona, entry in chosen},
        "notes": {
            persona: (
                f"run {entry['run']} z {runs_per_persona[persona]}, "
                f"seed {entry['seed']}, fitness {entry['fitness']}, "
                f"{entry['core_metric']}={entry['core_value']} "
                f"{'na walidacji' if entry.get('selected_on') else 'na mapach treningowych'}"
            )
            for persona, entry in chosen
        },
    }


def promote(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Przepisz zwycieskie formuly z `--out` do `--policies-out`."""

    document = load_runs(args.out)
    document.setdefault("runs", [])
    if not document["runs"]:
        parser.error(f"{args.out} nie zawiera zadnego ukonczonego uruchomienia")
    try:
        payload = policies_document(document, args.out)
    except ValueError as error:
        parser.error(str(error))
    args.policies_out.parent.mkdir(parents=True, exist_ok=True)
    with args.policies_out.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    print(f"zapisano {len(payload['policies'])} formul do: {args.policies_out}")
    for persona, entry in sorted(best_per_persona(document["runs"]).items()):
        print(f"  {persona:18s} {entry['core_metric']}={entry['core_value']:.3f}  "
              f"{entry['formula']}")


# --- linia polecen ---


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)

    gp = parser.add_argument_group("ewolucja")
    gp.add_argument("--personas", nargs="*", default=list(PERSONA_NAMES))
    gp.add_argument("--runs", type=int, default=3, help="niezalezne uruchomienia GP na persone")
    gp.add_argument("--generations", type=int, default=100,
                    help="gorny limit; z --patience ewolucja konczy sie po wyplaszczeniu")
    gp.add_argument("--population", type=int, default=100)
    gp.add_argument("--islands", type=int, default=5)
    gp.add_argument("--elitism", type=float, default=0.15)
    gp.add_argument("--mutation", type=float, default=0.10)
    gp.add_argument("--seed", type=int, default=0,
                    help="seed GP dla uruchomienia 0; kolejne dostaja +1")

    fitness = parser.add_argument_group("fitness")
    fitness.add_argument(
        "--iterations", type=int, default=2000,
        help="budzet iteracji MCTS na jedna partie fitnessu (czas nie jest odtwarzalny)",
    )
    fitness.add_argument(
        "--seeds-per-map", type=int, default=1,
        help="ile partii na mape na osobnika; wiecej = mniejszy overfitting, wiecej czasu",
    )
    fitness.add_argument(
        "--maps", nargs="*", default=list(TRAINING_MAP_NAMES),
        help="mapy treningowe (nazwy z benchmarku albo genN); domyslnie 6 map z sekcji VI-A",
    )
    fitness.add_argument(
        "--generated", type=int, default=0,
        help="ile nowych map z generatora (domain/mapgen.py) dochodzi w kazdej generacji",
    )
    fitness.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))

    validation = parser.add_argument_group("walidacja i regula stopu (domain/splits.py)")
    validation.add_argument("--val-maps", type=int, default=30,
                            help="ile map walidacyjnych genN; 0 wylacza walidacje")
    validation.add_argument("--val-seeds", type=int, default=2, help="partii na mape walidacyjna")
    validation.add_argument("--patience", type=int, default=75,
                            help="stop po tylu generacjach bez poprawy walidacji; 0 = bez stopu")
    validation.add_argument("--min-delta", type=float, default=0.01,
                            help="minimalny wzrost utility na walidacji liczony jako poprawa")

    conventions = parser.add_argument_group(
        "konwencje pomiaru (domyslnie obowiazujace, md2_search.STANDARD)")
    conventions.add_argument("--pe-mode", choices=PE_MODES, default=STANDARD["pe_mode"],
                             help="terminal PE tree policy")
    conventions.add_argument("--utility-pe", choices=UTILITY_PE_MODES,
                             default=STANDARD["utility_pe"], help="PE w uzytecznosci person")
    conventions.add_argument("--ic-mode", choices=IC_MODES, default=STANDARD["ic_mode"])
    conventions.add_argument("--fallback", choices=FALLBACKS, default=STANDARD["fallback"],
                             help="sekwencja po wyczerpaniu budzetu")
    conventions.add_argument("--pe-portals", choices=PE_PORTAL_MODES,
                             default=STANDARD["pe_portals"], help="portale w BFS do wyjscia")

    files = parser.add_argument_group("pliki")
    files.add_argument("--log", type=Path, default=DEFAULT_LOG,
                       help="dziennik generacji (CSV, krzywe fitnessu)")
    files.add_argument("--out", type=Path, default=DEFAULT_OUT,
                       help="ukonczone uruchomienia i zwycieskie formuly (JSON)")
    files.add_argument("--restart", action="store_true", help="licz od zera zamiast wznawiac")
    files.add_argument(
        "--promote", action="store_true",
        help="nie ewoluuj; przepisz zwycieskie formuly z --out do --policies-out",
    )
    files.add_argument("--policies-out", type=Path, default=EVOLVED_POLICIES_PATH)
    return parser


def validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    for name in args.personas:
        if name not in PERSONA_NAMES:
            parser.error(f"nieznana persona {name!r}; mam: {list(PERSONA_NAMES)}")
    positive = {
        "--runs": args.runs,
        "--generations": args.generations,
        "--population": args.population,
        "--islands": args.islands,
        "--iterations": args.iterations,
        "--seeds-per-map": args.seeds_per_map,
        "--workers": args.workers,
        "--val-seeds": args.val_seeds,
    }
    for label, value in positive.items():
        if value < 1:
            parser.error(f"{label} musi wynosic co najmniej 1")
    for label, value in (("--generated", args.generated), ("--val-maps", args.val_maps),
                         ("--patience", args.patience)):
        if value < 0:
            parser.error(f"{label} nie moze byc ujemne")


def resolve_maps(names: Sequence[str], parser: argparse.ArgumentParser) -> list[Path]:
    paths = []
    for name in names:
        if generated_seed(name) is not None:
            paths.append(Path(name))
            continue
        path = MD2_BENCHMARK_DIR / f"{name}.txt"
        if not path.exists():
            parser.error(f"nie znaleziono mapy {name!r} w {MD2_BENCHMARK_DIR}")
        paths.append(path)
    return paths


def run_config(args: argparse.Namespace, map_paths: Sequence[Path]) -> dict[str, Any]:
    return {
        "generations": args.generations,
        "population": args.population,
        "islands": args.islands,
        "elitism": args.elitism,
        "mutation": args.mutation,
        "iterations": args.iterations,
        "seeds_per_map": args.seeds_per_map,
        "maps": [path.stem for path in map_paths],
        "generated": args.generated,
        "val_maps": args.val_maps,
        "val_seeds": args.val_seeds,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "pe_mode": args.pe_mode,
        "utility_pe": args.utility_pe,
        "ic_mode": args.ic_mode,
        "fallback": args.fallback,
        "pe_portals": args.pe_portals,
        "seed": args.seed,
    }


def wanted_runs(args: argparse.Namespace) -> list[tuple[str, int]]:
    # Kolejnosc "wszerz": przerwane zadanie zostawia komplet person po jednym
    # uruchomieniu, a nie komplet uruchomien dla polowy person.
    return [
        (persona, run_index)
        for run_index in range(args.runs)
        for persona in args.personas
    ]


def print_plan(
    args: argparse.Namespace, map_paths: Sequence[Path], wanted: int, done: int, todo: int
) -> None:
    print(
        f"{wanted} uruchomien (persony={args.personas}, runs={args.runs}), "
        f"{args.generations} generacji x {args.population} osobnikow x "
        f"({len(map_paths)} map + {args.generated} z generatora) x {args.seeds_per_map} seedow, "
        f"budzet {args.iterations} iteracji, pe_mode={args.pe_mode}, "
        f"utility_pe={args.utility_pe}, ic={args.ic_mode}, fallback={args.fallback}, "
        f"pe_portals={args.pe_portals}, workers={args.workers}; "
        f"gotowe={done}, pozostalo={todo}",
        flush=True,
    )


def run_pending(
    todo: Sequence[tuple[str, int]],
    args: argparse.Namespace,
    map_paths: Sequence[Path],
    document: dict[str, Any],
) -> bool:
    """Policz brakujace uruchomienia, zapisujac kazde ukonczone; True po Ctrl+C."""

    args.log.parent.mkdir(parents=True, exist_ok=True)
    create_file = needs_header(args.log, restart=args.restart)
    started = time.perf_counter()
    with args.log.open("w" if create_file else "a", newline="", encoding="utf-8") as handle:
        append = durable_writer(handle, SCHEMA, write_header=create_file)
        for finished, (persona, run_index) in enumerate(todo, start=1):
            try:
                entry = run_evolution(persona, run_index, args, map_paths, append)
            except KeyboardInterrupt:
                print(
                    f"\nPrzerwano w trakcie uruchomienia {persona} run {run_index + 1}. "
                    "Ukonczone uruchomienia sa zapisane; to jedno policzy sie od poczatku.",
                    flush=True,
                )
                return True
            document["runs"].append(entry)
            save_runs(args.out, document)
            remaining = len(todo) - finished
            eta = (time.perf_counter() - started) / finished * remaining
            print(
                f"ukonczone: {persona} run {run_index + 1}/{args.runs}  "
                f"fitness={entry['fitness']:+.4f}  "
                f"{entry['core_metric']}={entry['core_value']:.3f}  "
                f"czas={format_duration(entry['wall_time_s'])}  "
                f"zostalo {remaining} uruchomien, eta {format_duration(eta)}\n"
                f"  {entry['formula']}",
                flush=True,
            )
    return False


def print_best_runs(runs: Sequence[dict[str, Any]]) -> None:
    print("\nnajlepsze uruchomienie per persona (po glownej metryce):")
    for persona, entry in sorted(best_per_persona(runs).items()):
        print(
            f"  {persona:18s} run {entry['run']}  "
            f"{entry['core_metric']}={entry['core_value']:.3f}  {entry['formula']}"
        )
    print("\nprzepisanie do pliku polityk: dodaj --promote do tej samej komendy")


def main() -> None:
    configure_parent_interrupts()
    parser = build_parser()
    args = parser.parse_args()

    if args.promote:
        promote(args, parser)
        return

    validate_args(args, parser)
    map_paths = resolve_maps(args.maps, parser)
    document = empty_runs_document() if args.restart else load_runs(args.out)
    config = run_config(args, map_paths)
    previous = document.get("config", {})
    changed = [key for key in STANDARD if document["runs"] and previous.get(key) != config[key]]
    if changed:
        parser.error(
            f"{args.out} ma runy w innych konwencjach ({', '.join(changed)}: "
            f"{[previous.get(key) for key in changed]}); podaj te same flagi albo --restart")
    document["config"] = config
    done = {(str(entry["persona"]), int(entry["run"])) for entry in document["runs"]}
    wanted = wanted_runs(args)
    todo = [pair for pair in wanted if pair not in done]

    print_plan(args, map_paths, len(wanted), len(done), len(todo))
    if not todo:
        print("nie ma czego liczyc - wszystkie uruchomienia sa juz w pliku wynikow")
        return

    started = time.perf_counter()
    interrupted = run_pending(todo, args, map_paths, document)
    print(f"\nczas calosci: {format_duration(time.perf_counter() - started)}")
    print(f"dziennik generacji: {args.log}")
    print(f"uruchomienia: {args.out}")
    if not interrupted and document["runs"]:
        print_best_runs(document["runs"])


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass
    main()
