"""Wrazliwosc wynikow na zalozenia rekonstrukcji: wariant regul gry kontra reguly obowiazujace.

Kazdy wariant zmienia jedno zalozenie, ktorego publikacje nie rozstrzygaja
(`docs/rules/decisions.md`). Ten sam agent gra na tych samych mapach testowych z tymi
samymi ziarnami w regulach bazowych i w wariancie, wiec partie sa sparowane.

- `ppo`: `ppo_genval_s0`, probkowanie akcji (ziarno = proba) jak w `rl_eval/`:
  mapy testowe benchmarku x 50 prob + 200 map `genN` x 1 proba. Model uczono na regulach
  bazowych, wiec to wrazliwosc wytrenowanego agenta na zmiane srodowiska.
- `mcts`: UCB1 w Pythonie, `--iterations` (domyslnie 100 tys.), te same mapy x 1 proba;
  planuje na modelu wariantu.

Pliki regul wariantow ida do `data/results/wrazliwosc_reguly/`. Wznawialne; `--report`
drukuje tabele: odsetek wygranych, partie wygrane tylko w jednym wariancie, dokladny test
McNemara i odsetek partii o innym przebiegu.

    python run.py wrazliwosc
    python run.py wrazliwosc --report
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from minidungeons.domain.engine import generated_seed  # noqa: E402
from minidungeons.domain.md2_search import (  # noqa: E402
    STANDARD,
    MiniDungeonSearch,
    conventions_of,
)
from minidungeons.domain.personas import PERSONA_NAMES  # noqa: E402
from minidungeons.domain.selection_policy import UCB1Policy  # noqa: E402
from minidungeons.domain.splits import TEST_MAPS, test_generated_maps  # noqa: E402
from minidungeons.infrastructure.experiment_runner import (  # noqa: E402
    CsvSchema,
    configure_parent_interrupts,
    durable_writer,
    load_results,
    needs_header,
    run_in_pool,
)
from minidungeons.infrastructure.paths import (  # noqa: E402
    DEFAULT_RULES_PATH,
    MD2_BENCHMARK_DIR,
    RESULTS_DIR,
)

BASE = "bazowy"
# wariant: (sekcja, klucz, wartosc) w md2_rules.json
VARIANTS = {
    BASE: None,
    "droga_astar": (("pathfinding",), "monsters", "astar"),
    "los_axis4": (("line_of_sight",), "geometry", "axis4"),
    "dystans_manhattan": (("line_of_sight",), "distance_metric", "manhattan"),
    "czarodziej_idzie_bez_los": (("monsters", "wizard"), "moves_without_los", True),
    "los_raycast": (("line_of_sight",), "geometry", "raycast"),
    "naroznik_przezroczysty": (("line_of_sight",), "corners", "transparent"),
    "naroznik_scisly": (("line_of_sight",), "corners", "strict"),
    "remis_kolejnosc_wsen": (("pathfinding",), "neighbor_order", ["W", "S", "E", "N"]),
    "przeciwnicy_po_wyjsciu": (("turn",), "npcs_act_after_exit", True),
    "pulapka_nie_oglusza_minotaura": (("monsters", "minitaur"), "stunned_by_trap", False),
}
PPO_MODEL = "ppo_genval_s0"
RULES_OUT = RESULTS_DIR / "wrazliwosc_reguly"
SCHEMA = CsvSchema(
    fields=("agent", "variant", "persona", "map", "trial", "win", "died", "turns",
            "monster_ratio", "potion_ratio", "treasure_ratio", "interactive_ratio",
            "actions_hash"),
    key=("agent", "variant", "persona", "map", "trial"),
    integers=frozenset({"trial", "win", "died", "turns"}),
    floats=frozenset({"monster_ratio", "potion_ratio", "treasure_ratio", "interactive_ratio"}),
)

RATIOS = ("monster_ratio", "potion_ratio", "treasure_ratio")

_ppo_cache: dict = {}


def rules_path(variant: str) -> Path:
    return RULES_OUT / f"{variant}.json"


def write_variant_rules() -> None:
    base = json.loads(DEFAULT_RULES_PATH.read_text(encoding="utf-8"))
    RULES_OUT.mkdir(parents=True, exist_ok=True)
    for name, change in VARIANTS.items():
        data = copy.deepcopy(base)
        if change is not None:
            section, key, value = change
            target = data
            for part in section:
                target = target[part]
            target[key] = value
        data["ruleset_id"] = f"{base['ruleset_id']}:{name}"
        rules_path(name).write_text(json.dumps(data, indent=2), encoding="utf-8")


def result(agent, variant, persona, map_name, trial, metrics, actions) -> dict:
    return {
        "agent": agent, "variant": variant, "persona": persona, "map": map_name, "trial": trial,
        "win": int(metrics["reached_exit"]), "died": int(metrics["died"]),
        "turns": int(metrics["turns"]),
        **{name: round(float(metrics[name]), 3) for name in RATIOS},
        # IC jak w STANDARD (mean3), niezaleznie od konwencji silnika
        "interactive_ratio": round(sum(float(metrics[name]) for name in RATIOS) / 3, 3),
        "actions_hash": hashlib.md5(" ".join(map(str, actions)).encode()).hexdigest()[:12],
    }


def play_mcts(agent: str, variant: str, persona: str, map_name: str, trial: int,
              iterations: int) -> dict:
    path = map_name
    if generated_seed(map_name) is None:
        path = MD2_BENCHMARK_DIR / f"{map_name}.txt"
    search = MiniDungeonSearch(path, policy=UCB1Policy(), conventions=conventions_of(STANDARD),
                               rules_path=rules_path(variant))
    metrics = search.play_single_tree(persona, time_limit_s=None, max_iterations=iterations,
                                      seed=trial, fallback=STANDARD["fallback"])
    return result(agent, variant, persona, map_name, trial, metrics, search.played)


def play_ppo(agent: str, variant: str, persona: str, map_name: str, trial: int,
             _iterations: int) -> dict:
    import torch
    from sb3_contrib import MaskablePPO

    from minidungeons.rl.env import MiniDungeonsEnv
    from minidungeons.rl.evaluate import BENCHMARK_MAPS, play_trial
    from minidungeons.rl.train import env_options

    # jeden model na proces naraz: kazdy trzyma bufor rolloutu (~150 MB), ktorego ocena nie uzywa
    if (persona, variant) not in _ppo_cache:
        _ppo_cache.clear()
        torch.set_num_threads(1)
        folder = RESULTS_DIR / PPO_MODEL / persona
        options = env_options(folder)
        options.pop("win_bonus", None)
        options.pop("bonus", None)
        env = MiniDungeonsEnv(persona, BENCHMARK_MAPS, rules_path=rules_path(variant), **options)
        model = MaskablePPO.load(folder / "model", device="cpu")
        model.rollout_buffer = None
        _ppo_cache[(persona, variant)] = (model, env)
    model, env = _ppo_cache[(persona, variant)]
    _, actions, _ = play_trial(model, env, map_name, trial, False)
    return result(agent, variant, persona, map_name, trial, env.env.metric_values(), actions)


def tasks(agents: list[str], iterations: int, generated: int) -> list[tuple]:
    maps = [*TEST_MAPS, *test_generated_maps(generated)]
    jobs = []
    for agent in agents:
        label = PPO_MODEL if agent == "ppo" else f"ucb1_py_{iterations}"
        for variant in VARIANTS:
            for persona in PERSONA_NAMES:
                for map_name in maps:
                    trials = 50 if agent == "ppo" and map_name in TEST_MAPS else 1
                    jobs += [(agent, label, variant, persona, map_name, trial, iterations)
                             for trial in range(trials)]
    return jobs


def play(agent: str, *task) -> dict:
    return (play_ppo if agent == "ppo" else play_mcts)(*task)


def mcnemar_p(only_base: int, only_variant: int) -> float:
    n = only_base + only_variant
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_base, only_variant) + 1)) / 2**n
    return min(1.0, 2 * tail)


def report(path: Path) -> None:
    rows = load_results(path, SCHEMA)
    pairs = defaultdict(dict)
    for (agent, variant, persona, map_name, trial), row in rows.items():
        pairs[(agent, persona, map_name, trial)][variant] = row
    print("| agent | wariant | n | win bazowy | win wariant | roznica pp"
          " | tylko bazowy / tylko wariant | p McNemar | inny przebieg | zgony bazowy / wariant |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for agent in sorted({key[0] for key in pairs}):
        for variant in VARIANTS:
            if variant == BASE:
                continue
            both = [p for key, p in pairs.items()
                    if key[0] == agent and BASE in p and variant in p]
            if not both:
                continue
            n = len(both)
            base_win = sum(p[BASE]["win"] for p in both)
            var_win = sum(p[variant]["win"] for p in both)
            only_base = sum(p[BASE]["win"] > p[variant]["win"] for p in both)
            only_var = sum(p[variant]["win"] > p[BASE]["win"] for p in both)
            other = sum(p[BASE]["actions_hash"] != p[variant]["actions_hash"] for p in both)
            died = (sum(p[BASE]["died"] for p in both), sum(p[variant]["died"] for p in both))
            print(f"| {agent} | {variant} | {n} | {100 * base_win / n:.1f}"
                  f" | {100 * var_win / n:.1f} | {100 * (var_win - base_win) / n:+.1f}"
                  f" | {only_base} / {only_var}"
                  f" | {mcnemar_p(only_base, only_var):.3f} | {100 * other / n:.1f}%"
                  f" | {100 * died[0] / n:.1f} / {100 * died[1] / n:.1f} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--agents", nargs="*", choices=("ppo", "mcts"), default=["ppo", "mcts"])
    parser.add_argument("--iterations", type=int, default=100_000, help="budzet MCTS")
    parser.add_argument("--test-generated", type=int, default=200)
    parser.add_argument("--workers", type=int, default=15)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "wrazliwosc.csv")
    parser.add_argument("--restart", action="store_true")
    parser.add_argument("--report", action="store_true", help="tylko tabela z --out")
    args = parser.parse_args()
    if args.report:
        report(args.out)
        return

    configure_parent_interrupts()
    write_variant_rules()
    done = {} if args.restart else load_results(args.out, SCHEMA)
    pending = [task for task in tasks(args.agents, args.iterations, args.test_generated)
               if SCHEMA.row_key(dict(zip(SCHEMA.key, task[1:6], strict=True))) not in done]
    print(f"partii do policzenia: {len(pending)} (policzone: {len(done)})", flush=True)
    write_header = needs_header(args.out, restart=args.restart)
    counter = [0]
    with args.out.open("w" if write_header else "a", newline="", encoding="utf-8") as handle:
        append = durable_writer(handle, SCHEMA, write_header=write_header)

        def on_result(row: dict) -> None:
            append(row)
            counter[0] += 1
            if counter[0] % 200 == 0:
                print(f"{counter[0]}/{len(pending)}", flush=True)

        run_in_pool(play, pending, workers=args.workers, on_result=on_result)
    report(args.out)


if __name__ == "__main__":
    main()
