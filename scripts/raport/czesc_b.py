"""Czesc B raportu: mapy niewidziane."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from statistics import fmean, median, stdev

from minidungeons.domain.gp_fitness import CORE_COLUMN
from minidungeons.domain.personas import PERSONA_NAMES
from minidungeons.domain.splits import TRAIN_MAPS
from minidungeons.infrastructure.paths import RESULTS_DIR

from .dane import FIGURES, METRICS, SHORT
from .statystyka import t_test_p
from .tabele import p_text, pct, table, thousands
from .wykresy import ppo_curves, radar

TRAINING_HEADER = ["persona", "kroki [mln]", "wybrany punkt [mln]", "czas [h]"]


def _ppo_seeds(variant: str, part: str) -> list[str]:
    return [f"rl_eval/{variant}_s{seed}_test_{part}" for seed in range(3)]


# ramie -> (CSV mapy generatora, CSV mapy benchmarku); PPO = 3 seedy, kazdy na tych samych mapach
SPLIT_ARMS = {
    "GP bez gen.": (["gp_split_test"], ["gp_split_test"]),
    "GP z gen.": (["gp_gen_test"], ["gp_gen_test"]),
    "PPO bez gen.": (_ppo_seeds("ppo_split", "gen"), _ppo_seeds("ppo_split", "bench")),
    "PPO z gen.": (_ppo_seeds("ppo_genval", "gen"), _ppo_seeds("ppo_genval", "bench")),
    "UCB1 3 mln": (["ucb1_test"], ["ucb1_native_3m"]),
    "UCB1 2 tys.": (["ucb1_test_2k"], ["ucb1_test_2k"]),
}
SPLIT_PAIRS = (
    ("generator w GP", "GP bez gen.", "GP z gen."),
    ("generator w PPO", "PPO bez gen.", "PPO z gen."),
    ("PPO vs GP (oba z gen.)", "GP z gen.", "PPO z gen."),
    ("GP 2 tys. vs UCB1 3 mln", "UCB1 3 mln", "GP z gen."),
)


def split_cells(stems: list[str], generated: bool,
                fields: tuple[str, ...] = ("win", "died", *CORE_COLUMN.values()),
                ) -> dict[tuple[str, str], list[dict]]:
    """(persona, mapa) -> wiersze (proby i seedy PPO); tylko mapy genN albo tylko benchmark.
    Stem moze byc wzorcem glob wzgledem `data/results`."""

    cells = defaultdict(list)
    paths = [path for stem in stems for path in sorted(RESULTS_DIR.glob(f"{stem}.csv"))]
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for raw in csv.DictReader(handle):
                if raw["map"].startswith("gen") == generated and raw["map"] not in TRAIN_MAPS:
                    row = {key: float(raw[key]) for key in fields}
                    cells[(raw["persona"], raw["map"])].append(row)
    return cells


def split_table(arms: dict[str, dict], title: str) -> list[str]:
    rows = []
    for arm, cells in arms.items():
        row = [arm]
        for persona in PERSONA_NAMES:
            values = [r for (p, _), rs in cells.items() if p == persona for r in rs]
            core = fmean(r[CORE_COLUMN[persona]] for r in values)
            core = "" if persona == "runner" else f" / {pct(core)}"
            row.append(f"{pct(fmean(r['win'] for r in values))}{core}"
                       f" ({pct(fmean(r['died'] for r in values))})")
        rows.append(row)
    return [title, "", *table(["ramie", *(f"{SHORT[p]} {p}" for p in PERSONA_NAMES)], rows)]


def paired_p(diffs: list[float]) -> float:
    spread = stdev(diffs) / math.sqrt(len(diffs))
    mean = fmean(diffs)
    return t_test_p(mean / spread, len(diffs) - 1) if spread else float(mean == 0)


def paired_row(cells_a: dict, cells_b: dict, persona: str, field: str) -> str:
    """Roznica b - a w pp, sparowana po mapach (srednia prob/seedow na mapie), z p testu t."""

    keys = [key for key in cells_a if key[0] == persona and key in cells_b]
    diffs = [fmean(r[field] for r in cells_b[key]) - fmean(r[field] for r in cells_a[key])
             for key in keys]
    return f"{100 * fmean(diffs):+.1f} ({p_text(paired_p(diffs))})"


def split_section() -> list[str]:
    generated = {arm: split_cells(gen, True) for arm, (gen, _) in SPLIT_ARMS.items()}
    benchmark = {arm: split_cells(bench, False) for arm, (_, bench) in SPLIT_ARMS.items()}
    lines = [
        "## 10. Wyplaszczenie walidacji, generator map i mapy testowe (uklad 2x2)",
        "",
        "Podzial map z `domain/splits.py`: trening 1, 2, 3, 4, 7, 10 (+ mapy generatora z",
        "ziaren >= 100 000 w ramionach \"z gen.\"), walidacja gen0..29, test 5, 6, 8, 9, 11",
        "i gen50000..50199.",
        "GP i PPO ucza sie do wyplaszczenia walidacji (GP: 75 generacji bez poprawy, limit 500;",
        "PPO: 20 ocen co 100 tys. krokow) i oddaja punkt najlepszy na walidacji. GP gra testy",
        "przy 2000 iteracji (budzet fitnessu; 3 mln jest niewykonalne, bo formula bez czlonu",
        "eksploracji buduje drzewo-lancuch o koszcie kwadratowym), PPO probkuje akcje z tarcza 2,",
        "3 seedy na ramie. UCB1 dla skali: 3 mln iteracji (`ucb1_test`, `ucb1_native_3m`) i 2 tys.",
        "",
        "Komorka: win % / metryka persony % (zgony %); u Runnera metryka persony to win.",
        "",
        *split_table(generated, "**200 map testowych generatora x 1 proba (PPO: x 3 seedy)**"),
        *split_table(benchmark, "**5 map testowych benchmarku x 50 prob (PPO: x 3 seedy)**"),
        "Roznice sparowane po 200 mapach generatora: druga minus pierwsza, pp (p testu t).",
        "Przy 200 mapach istotna jest juz roznica ~5-10 pp metryki persony; 5 map benchmarku",
        "wykrywa dopiero ~30 pp, dlatego wnioski opieraja sie na mapach generatora.",
        "",
    ]
    rows = []
    for label, first, second in SPLIT_PAIRS:
        for persona in PERSONA_NAMES:
            fields = ("win",) if persona == "runner" else ("win", CORE_COLUMN[persona])
            cells = [paired_row(generated[first], generated[second], persona, f) for f in fields]
            rows.append([label if persona == "runner" else "", f"{SHORT[persona]} {persona}",
                         cells[0], cells[1] if len(cells) > 1 else "-"])
    lines += table(["porownanie", "persona", "win", "metryka persony"], rows)
    lines += [
        "Koszt treningu PPO z gen., seed 0 (`curve.csv`):",
        "",
        *table(TRAINING_HEADER, ppo_curves(FIGURES / "5_ppo_krzywe.png", "ppo_genval_s0")),
        "![ppo](wykresy/5_ppo_krzywe.png)",
        "",
    ]
    return lines


LOOKAHEAD_ARMS = {
    "GP z gen. (2 tys. iter)": ["gp_gen_test"],
    "UCB1 3 mln": ["ucb1_test"],
    "PPO z gen.": _ppo_seeds("ppo_genval", "gen"),
    "PPO z gen. + tarcza 6": ["lookahead/eval/s0_sh6_*"],
    "PPO z gen. + lookahead H10": ["lookahead/gen/s0_h10_*"],
    "PPO z gen. + lookahead H20": ["lookahead/gen/s0_h20_*"],
    "PPO z gen. + lookahead H40": ["lookahead/gen/s[012]_h40_*"],
    "PPO z gen. + lookahead H80": ["lookahead/gen/s0_h80_*"],
    "lookahead 3 polityk (seedy 0-2, max)": ["lookahead/gen/multi_h40_*"],
    "lookahead 5 polityk (+2 bonus persony, max)": ["lookahead/gen/multi5_h40_*"],
    "lookahead losowy K1 (bez sieci)": ["lookahead/gen/rand_k1_h40_*"],
    "lookahead losowy K4 (bez sieci)": ["lookahead/gen/rand_k4_h40_*"],
    "PPO bez gen.": _ppo_seeds("ppo_split", "gen"),
    "PPO bez gen. + lookahead H40": ["lookahead/gen/split_s0_h40_*"],
    "PPO bonus persony": ["lookahead/eval/pbonus_s*"],
    "PPO bonus persony + lookahead H40": ["lookahead/gen/pbonus_s*_h40_*"],
}


def lookahead_section() -> list[str]:
    fields = ("win", "died", "model_steps", *dict.fromkeys(CORE_COLUMN.values()))
    arms = {arm: split_cells(stems, True, fields) for arm, stems in LOOKAHEAD_ARMS.items()}
    gp = arms["GP z gen. (2 tys. iter)"]
    lines = [
        "## 11. Co pomaga PPO bez lamania regul (lookahead, bonus persony, tarcza)",
        "",
        "200 map testowych generatora; PPO z gen. usrednione po 3 seedach na mapie, roznice",
        "sparowane po mapach wobec GP z gen. (pp, p testu t). Kroki modelu = wywolania `step`",
        "na kopii stanu (MCTS: ekspansje i rollouty; PPO: tarcza, maska petli, rollouty).",
        "",
        "- Lookahead (`python run.py lookahead`): przed ruchem z kazdej legalnej akcji jeden",
        "  rollout polityki argmax na H ruchow w modelu gry (tym samym co w MCTS), wybor po",
        "  utility persony na koncu. Kilka polityk: rollout kazdej, ocena akcji = najlepszy.",
        "- Kontrola: rollouty losowe bez sieci (K = rolloutow na akcje).",
        "- Bonus persony: nagroda za wyjscie = metryka persony (`--bonus persona`), seedy 0-1.",
        "",
    ]
    for persona in PERSONA_NAMES:
        core = CORE_COLUMN[persona]
        rows = []
        for arm, cells in arms.items():
            per_map = {key: rs for key, rs in cells.items() if key[0] == persona}
            if not per_map:
                continue

            def mean_of(field: str, per_map: dict = per_map) -> float:
                return fmean(fmean(r[field] for r in rs) for rs in per_map.values())

            rows.append([
                arm, str(len(per_map)), pct(mean_of("win")),
                "-" if persona == "runner" else pct(mean_of(core)),
                pct(mean_of("died")), thousands(mean_of("model_steps")),
                "-" if arm.startswith("GP") else paired_row(gp, cells, persona, "win"),
                "-" if arm.startswith("GP") or persona == "runner"
                else paired_row(gp, cells, persona, core),
            ])
        lines += [f"### {SHORT[persona]} {persona}", "", *table(
            ["ramie", "map", "win %", "metryka %", "zgony %", "kroki modelu / partie",
             "vs GP win", "vs GP metryka"], rows)]
    return lines


PERSONA_ARMS = {
    "UCB1 3 mln": ["ucb1_test"],
    "GP z gen.": ["gp_gen_test"],
    "PPO z gen.": _ppo_seeds("ppo_genval", "gen"),
    "PPO z gen. + lookahead H40": ["lookahead/gen/s[012]_h40_*"],
    "lookahead 3 polityk": ["lookahead/gen/multi_h40_*"],
}


def separation_cell(cells: dict, persona: str, other: str) -> str:
    """Metryka persony u niej samej i u `other`, sparowane po mapach."""

    if persona == other:
        return "-"
    field = CORE_COLUMN[persona]
    own, others = ([fmean(row[field] for row in cells[who, name])
                    for name in sorted({name for _, name in cells})] for who in (persona, other))
    p = paired_p([a - b for a, b in zip(own, others, strict=True)])
    return f"{pct(fmean(own))} / {pct(fmean(others))}, p={p_text(p)}"


def persona_section() -> list[str]:
    fields = ("win", "died", "monster_ratio", "potion_ratio", "treasure_ratio",
              "interactive_ratio")
    arms = {arm: split_cells(stems, True, fields) for arm, stems in PERSONA_ARMS.items()}
    lines = [
        "## 12. Czy persony graja inaczej na mapach niewidzianych?",
        "",
        "200 map testowych generatora. Dla MK, TC i C: ich metryka persony wobec tej samej",
        "metryki u innej persony tej samej metody. Komorka: srednia persony / srednia drugiej",
        "[%], p testu t sparowanego po mapach (seedy PPO usrednione na mapie).",
        "",
    ]
    for arm, cells in arms.items():
        rows = [[f"{SHORT[persona]} ({METRICS[CORE_COLUMN[persona]]})",
                 *(separation_cell(cells, persona, other) for other in PERSONA_NAMES)]
                for persona in PERSONA_NAMES[1:]]
        lines += [f"### {arm}", "", *table(["persona", *(f"vs {SHORT[p]}" for p in PERSONA_NAMES)],
                                           rows)]
    radar(FIGURES / "9_radar_mapy_niewidziane.png", {
        arm: [{"persona": persona, **row} for (persona, _), rows in cells.items() for row in rows]
        for arm, cells in arms.items()
    })
    return [*lines, "![radar](wykresy/9_radar_mapy_niewidziane.png)", ""]


def decision_section() -> list[str]:
    fields = ("time_sec", "steps", "model_steps")
    rows = []
    for arm, stems in PERSONA_ARMS.items():
        cells = split_cells(stems, True, fields)
        row = [arm]
        for persona in PERSONA_NAMES:
            games = [game for (who, _), rs in cells.items() if who == persona for game in rs]
            per_move = median(1000 * game["time_sec"] / max(game["steps"], 1) for game in games)
            row.append(f"{per_move:.1f} / {median(game['time_sec'] for game in games):.2f}"
                       f" / {thousands(median(game['model_steps'] for game in games))}")
        rows.append(row)
    return [
        "## 13. Czas decyzji i koszt na mapach niewidzianych",
        "",
        "Komorka: ms na ruch / czas partii [s] / kroki modelu gry na partie; mediany po",
        "partiach. MCTS szuka calej sekwencji przed pierwszym ruchem, wiec jego czas na ruch to",
        "czas partii podzielony na ruchy. Czasow metod nie mozna porownywac wprost: MCTS gra tu",
        "w C++, a PPO i lookahead w Pythonie z siecia na CPU, i wszystko liczylo sie przy",
        "obciazonym komputerze. Od sprzetu i jezyka nie zaleza kroki modelu.",
        "",
        *table(["metoda", *(SHORT[p] for p in PERSONA_NAMES)], rows),
    ]


def sections() -> list[str]:
    """Sekcje 10-13 dopiero z kompletem ramion: polowa wynikow dalaby mylace porownania."""

    stems = {stem for arm in SPLIT_ARMS.values() for part in arm for stem in part}
    stems |= {stem for arm in LOOKAHEAD_ARMS.values() for stem in arm}
    missing = sorted(stem for stem in stems if not any(RESULTS_DIR.glob(f"{stem}.csv")))
    if missing:
        return ["## 10-13. Mapy niewidziane", "",
                "Czesc B jeszcze sie liczy (`run.py czesc-b --status`). Brakuje:", "",
                *(f"- `{stem}.csv`" for stem in missing), ""]
    return [*split_section(), *lookahead_section(), *persona_section(), *decision_section()]
