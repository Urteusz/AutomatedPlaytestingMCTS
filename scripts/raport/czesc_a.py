"""Czesc A raportu: replikacja artykulu na 11 mapach benchmarku."""

from __future__ import annotations

import math
from statistics import fmean, median

from minidungeons.domain.gp_fitness import CORE_COLUMN
from minidungeons.domain.personas import PERSONA_NAMES
from minidungeons.domain.splits import BENCHMARK_MAPS, TEST_MAPS, TRAIN_MAPS
from minidungeons.infrastructure.paths import RESULTS_DIR

from .dane import (
    FEATURES,
    FIGURES,
    HEADLINE_ARMS,
    MAIN_ARMS,
    METHODS,
    METRICS,
    PAPER_WON_TIME,
    SHORT,
    TABLE2_METRICS,
    arm_mean,
    compare,
    load,
    metric_of,
    sample,
    unique,
)
from .statystyka import pearson
from .tabele import cell, mean_pair, p_text, pair_table, paper_cell, pct, table, thousands
from .wykresy import gp_curves, grouped_bars, heatmaps, objects_per_map, radar

CAVEATS = [
    "## 9. Zastrzezenia do opisania w pracy",
    "",
    "- Mapy sa rekonstrukcja z rysunkow artykulu, nie oryginalnymi plikami.",
    "- PE (bliskosc wyjscia) w utility liczona BFS-em po terenie; to daje UCB1 ciagly",
    "  kompas do wyjscia i tlumaczy, czemu nasz baseline wygrywa 2-3 razy czesciej.",
    "- IC: artykul najpewniej raportuje laczny odsetek obiektow (IC*), my srednia z trzech.",
    "- Limit 300 s zalezy od sprzetu, dlatego raportujemy tez liczbe iteracji.",
    "- PPO uczy sie z utility persony + bonus 1 za wyjscie, z tarcza 2 ruchow przed",
    "  smiercia (plytkie przeszukanie modelem gry); porownywane tylko na mapach",
    "  niewidzianych (czesc B), bo 6 z 11 map benchmarku to jego mapy treningowe.",
    "",
]


def overview_section() -> list[str]:
    return [
        "# Wyniki - MiniDungeons 2, persony proceduralne (replikacja arXiv:1802.06881 + PPO)",
        "",
        "Wygenerowane przez `python run.py raport` z obowiazujacych CSV - nic tu nie jest",
        "pisane recznie. Kazda sekcja odpowiada na jedno pytanie.",
        "",
        "- **Czesc A (sekcje 1-9)**: replikacja artykulu - UCB1 i GP na 11 mapach benchmarku,",
        "  protokol artykulu (GP uczone na 6 z nich, 300 s na partie).",
        "- **Czesc B (sekcje 10-13)**: mapy niewidziane - GP, UCB1 i PPO uczone do",
        "  wyplaszczenia walidacji i testowane na mapach spoza treningu i walidacji.",
        "",
        "## 0. Co porownujemy",
        "",
        *table(["skrot", "metoda", "plik", "uczenie"], [
            ["Art. UCB1 / Art. GP", "liczby z Tabeli II artykulu", "-", "-"],
            ["UCB1", "MCTS z UCB1 (baseline, bez uczenia)", "`ucb1_bfs.csv`", "brak"],
            ["GP", "MCTS z tree policy ewoluowana przez GP", "`ours_bfs_fix.csv`",
             "ewolucja na 6 mapach treningowych"],
        ], text=True),
        "Kazda metoda: 4 persony x 11 map x 50 prob = 2200 partii, limit 300 s na partie.",
        f"Mapy treningowe GP: {', '.join(TRAIN_MAPS)}; pozostale 5 to mapy testowe.",
        "Persony: R = Runner (cel: wyjscie), MK = Monster Killer (potwory), TC = Treasure",
        "Collector (skarby), C = Completionist (wszystkie obiekty). Metryka persony: R - win",
        "rate, MK - MS, TC - TO, C - IC. `*` przy p = istotne (Welch, p < 0,05).",
        "",
    ]


def headline_bars(data: dict[str, list[dict]], field: str | None, file_name: str,
                  title: str) -> None:
    arms = {
        arm: [100 * arm_mean(data, arm, persona, metric_of(persona, field))
              for persona in PERSONA_NAMES]
        for arm in HEADLINE_ARMS
    }
    grouped_bars(FIGURES / file_name, title, arms, "%")


def headline_section(data: dict[str, list[dict]]) -> list[str]:
    lines = [
        "## 1. Najwazniejsze liczby (slajd)",
        "",
        "Metryka persony i win rate, srednia ± 95% CI [%].",
        "",
    ]
    rows = []
    for persona in PERSONA_NAMES:
        for field in unique(CORE_COLUMN[persona], "win"):
            rows.append([
                f"{SHORT[persona]} - {METRICS[field]}",
                paper_cell("Art. UCB1", field, persona),
                cell(sample(data["UCB1"], persona, field)),
                paper_cell("Art. GP", field, persona),
                cell(sample(data["GP"], persona, field)),
            ])
    lines += table(["persona - metryka", "Art. UCB1", "UCB1", "Art. GP", "GP"], rows)
    lines += [
        "![win rate](wykresy/1_win_rate.png)",
        "",
        "![metryka persony](wykresy/2_metryka_persony.png)",
        "",
    ]
    headline_bars(data, "win", "1_win_rate.png", "Win rate")
    headline_bars(data, None, "2_metryka_persony.png",
                  "Metryka persony (R: win, MK: MS, TC: TO, C: IC)")
    return lines


def won_time_cell(rows: list[dict], paper_arm: str, persona: str) -> str:
    times = [row["time_sec"] for row in rows if row["persona"] == persona and row["win"]]
    reference = PAPER_WON_TIME[paper_arm][PERSONA_NAMES.index(persona)]
    reference_text = "-" if reference is None else f"{reference:g}"
    return f"{fmean(times):.1f} ({reference_text})"


def table2_rows(paper_arm: str, rows: list[dict]) -> list[list[str]]:
    result = []
    for field in TABLE2_METRICS:
        # artykul ma jedno IC, wiec IC* porownujemy z tym samym wierszem
        paper_field = "interactive_ratio" if field == "ic_total" else field
        result.append([f"{METRICS[field]} - artykul",
                       *(paper_cell(paper_arm, paper_field, p) for p in PERSONA_NAMES)])
        result.append([f"{METRICS[field]} - nasze",
                       *(cell(sample(rows, p, field)) for p in PERSONA_NAMES)])
    result.append(["Czas partii [s] - artykul",
                   *(paper_cell(paper_arm, "time_sec", p, False) for p in PERSONA_NAMES)])
    result.append(["Czas partii [s] - nasze",
                   *(cell(sample(rows, p, "time_sec"), False) for p in PERSONA_NAMES)])
    result.append(["Czas wygranej [s] - nasze (artykul)",
                   *(won_time_cell(rows, paper_arm, p) for p in PERSONA_NAMES)])
    result.append(["Iteracje MCTS (mediana)",
                   *(thousands(median(sample(rows, p, "iterations"))) for p in PERSONA_NAMES)])
    return result


def table2_section(data: dict[str, list[dict]]) -> list[str]:
    lines = [
        "## 2. Pelna Tabela II: artykul vs nasze",
        "",
        "IC = srednia z MS, PD, TO (nasza konwencja `ic=mean3`); IC* = laczny odsetek",
        "wszystkich obiektow, najpewniej definicja artykulu.",
        "",
    ]
    header = ["metryka", *(SHORT[p] for p in PERSONA_NAMES)]
    for paper_arm, arm in (("Art. UCB1", "UCB1"), ("Art. GP", "GP")):
        lines += [f"### {arm}", "", *table(header, table2_rows(paper_arm, data[arm]))]
    return lines + completionist_combined_lines(data)


C_COMBINED = ("ucb1_c_combined", "ours_c_combined")


def completionist_combined_lines(data: dict[str, list[dict]]) -> list[str]:
    """Completionist z IC w definicji artykulu (laczny odsetek): ewolucja i ocena od nowa."""

    arms = {stem: load(stem) for stem in C_COMBINED if (RESULTS_DIR / f"{stem}.csv").exists()}
    if not arms:
        return []
    columns = {"Art. UCB1": None, "UCB1": data["UCB1"],
               "UCB1 IC laczne": arms.get("ucb1_c_combined"),
               "Art. GP": None, "GP": data["GP"], "GP IC laczne": arms.get("ours_c_combined")}
    columns = {name: rows for name, rows in columns.items() if name.startswith("Art.") or rows}
    persona = "completionist"
    rows = []
    for field in ("win", "monster_ratio", "potion_ratio", "treasure_ratio", "ic_total",
                  "ic_mean3", "died"):
        row = [METRICS.get(field, field)]
        for name, arm_rows in columns.items():
            if arm_rows is None:
                paper_field = "interactive_ratio" if field == "ic_total" else field
                known = field not in ("ic_mean3", "died")
                row.append(paper_cell(name, paper_field, persona) if known else "-")
            else:
                row.append(cell(sample(arm_rows, persona, field)))
        rows.append(row)
    lines = [
        "### Completionist z IC w definicji artykulu",
        "",
        "Artykul liczy IC jako laczny odsetek obiektow (IC*), w ktorym przewazaja potwory",
        "(srednio 8,6 potwora, 4,5 mikstury, 6,3 skarbu na mape); my domyslnie srednia z",
        "trzech typow (`ic=mean3`). Ramiona \"IC laczne\" licza utility Completionista i",
        "terminal IC tak jak artykul: ewolucja GP od nowa (`ic=combined`, 10 runow,",
        "100 generacji, wybor regula fitness), ocena jak w Tabeli II (11 map x 50 prob, 300 s).",
        "",
        *table(["C - metryka", *columns], rows),
    ]
    gp_combined = arms.get("ours_c_combined")
    if gp_combined:
        p_value = compare(gp_combined, data["GP"], persona, "win")[0]
        lines += [f"Win rate GP IC laczne vs GP IC srednie: p = {p_text(p_value)}.", ""]
    return lines


def gp_vs_ucb1_section(data: dict[str, list[dict]]) -> list[str]:
    return [
        "## 3. Czy GP jest lepsze od UCB1? (odpowiednik Tabeli III)",
        "",
        "Srednia GP / UCB1 [%], p na agregacie (550 vs 550 partii), oraz liczba map z 11,",
        "na ktorych GP jest istotnie lepsze (+) / gorsze (-) (50 vs 50 partii).",
        "",
        *pair_table(data["GP"], data["UCB1"], "GP", "UCB1"),
        *deaths_and_time_lines(data),
    ]


def ms_per_move(rows: list[dict], persona: str) -> float:
    return 1000 * median(row["time_sec"] / max(row["steps"], 1)
                         for row in rows if row["persona"] == persona)


def deaths_and_time_lines(data: dict[str, list[dict]]) -> list[str]:
    lines = [
        "### Zgony i czas",
        "",
        "Czas na ruch = czas partii / liczba krokow. Dla MCTS to czas znalezienia",
        "rozwiazania podzielony na ruchy (drzewo szuka do wyjscia albo 300 s, potem gra).",
        "",
    ]
    rows = []
    for name, arm_rows in data.items():
        rows.append([name, *(
            f"{pct(fmean(sample(arm_rows, p, 'died')))} / {ms_per_move(arm_rows, p):.1f}"
            for p in PERSONA_NAMES
        )])
    lines += table(["metoda", *(f"{SHORT[p]}: zgony % / ms na ruch" for p in PERSONA_NAMES)], rows)
    mean_times = {
        name: [fmean(sample(data[name], p, "time_sec")) for p in PERSONA_NAMES] for name in METHODS
    }
    grouped_bars(FIGURES / "4_czas_partii.png", "Sredni czas partii (skala log)",
                 mean_times, "s", log=True)
    lines += ["![czas](wykresy/4_czas_partii.png)", ""]
    return lines


def persona_separation_row(rows: list[dict], persona: str) -> list[str]:
    field = CORE_COLUMN[persona]
    result = [f"{SHORT[persona]} ({METRICS[field]})"]
    for other in PERSONA_NAMES:
        if other == persona:
            result.append("-")
            continue
        p, better, _ = compare(rows, rows, persona, field, other)
        result.append(f"{mean_pair(rows, rows, field, persona, other)}, "
                      f"p={p_text(p)}, {better}/11")
    return result


def persona_section(data: dict[str, list[dict]]) -> list[str]:
    lines = [
        "## 4. Czy persony graja inaczej? (odpowiednik Tabeli IV)",
        "",
        "Dla MK, TC i C: ich metryka persony wobec tej samej metryki u kazdej innej",
        "persony tej samej metody. Komorka: srednia persony / srednia drugiej [%], p,",
        "liczba map z 11, na ktorych persona jest istotnie wyzej.",
        "",
    ]
    header = ["persona", *(f"vs {SHORT[p]}" for p in PERSONA_NAMES)]
    for name in MAIN_ARMS:
        rows = [persona_separation_row(data[name], persona) for persona in PERSONA_NAMES[1:]]
        lines += [f"### {name}", "", *table(header, rows)]
    radar(FIGURES / "6_radar.png", {name: data[name] for name in MAIN_ARMS})
    lines += ["![radar](wykresy/6_radar.png)", ""]
    return lines


def train_test_cell(rows: list[dict], persona: str) -> str:
    parts = []
    for field in unique("win", CORE_COLUMN[persona]):
        on_train = pct(fmean(sample(rows, persona, field, TRAIN_MAPS)))
        on_test = pct(fmean(sample(rows, persona, field, TEST_MAPS)))
        parts.append(f"{on_train}/{on_test}")
    return " ; ".join(parts)


def generalization_section(data: dict[str, list[dict]]) -> list[str]:
    lines = [
        "## 5. Generalizacja: mapy treningowe vs testowe",
        "",
        "Win rate i metryka persony [%] na 6 mapach treningowych / 5 testowych. Mapy nie sa",
        "rownie trudne (UCB1, ktory sie nie uczy, ma rozne wyniki w obu grupach), wiec",
        "spadek trzeba czytac wzgledem UCB1.",
        "",
    ]
    rows = [
        [name, *(train_test_cell(arm_rows, persona) for persona in PERSONA_NAMES)]
        for name, arm_rows in data.items()
    ]
    lines += table(["metoda", "R win", "MK win ; MS", "TC win ; TO", "C win ; IC"], rows)
    lines += ["Win rate na kazdej mapie [%] (`t` = mapa treningowa):", ""]
    header = ["metoda", *(name[3:] + ("t" if name in TRAIN_MAPS else "")
                          for name in BENCHMARK_MAPS)]
    for persona in PERSONA_NAMES:
        rows = [
            [arm, *(pct(fmean(sample(data[arm], persona, "win", {name})))
                    for name in BENCHMARK_MAPS)]
            for arm in data
        ]
        lines += [f"**{persona}**", "", *table(header, rows)]
    return lines


def budget_section(data: dict[str, list[dict]]) -> list[str]:
    budget = load("ucb1_native_3m")
    lines = [
        "## 6. Czy wynik UCB1 zalezy od budzetu?",
        "",
        "Artykul: 2-5 mln wezlow na partie; nasz UCB1 miesci ~400 tys. iteracji w 300 s.",
        "Ten sam UCB1 przy 3 mln iteracji (port C++, `ucb1_native_3m.csv`):",
        "",
    ]
    rows = []
    for label, field in (("win", "win"), ("metryka persony", None)):
        for budget_label, arm_rows in (("300 s", data["UCB1"]), ("3 mln iteracji", budget)):
            rows.append([f"{label}, {budget_label}", *(
                pct(fmean(sample(arm_rows, p, metric_of(p, field)))) for p in PERSONA_NAMES
            )])
    lines += table(["", *(SHORT[p] for p in PERSONA_NAMES)], rows)
    lines += [
        "Wiekszy budzet podnosi win rate UCB1, wiec luka obliczeniowa nie tlumaczy",
        "tego, ze nasz baseline wygrywa czesciej niz baseline artykulu.",
        "",
    ]
    return lines


def correlation_text(r: float, p: float) -> str:
    if math.isnan(r):
        return "-"
    return f"{r:+.2f}{'*' if p < 0.05 else ''}"


def correlation_row(data: dict[str, list[dict]], feature: str) -> list[str]:
    xs = [FEATURES[name][feature] for name in BENCHMARK_MAPS]
    row = [feature]
    for arm in MAIN_ARMS:
        for persona in PERSONA_NAMES:
            ys = [fmean(sample(data[arm], persona, "win", {name})) for name in BENCHMARK_MAPS]
            row.append(correlation_text(*pearson(xs, ys)))
    return row


def map_features_section(data: dict[str, list[dict]]) -> list[str]:
    feature_names = list(FEATURES["map01"])
    feature_rows = [
        [name + (" (t)" if name in TRAIN_MAPS else ""),
         *(f"{v:g}" for v in FEATURES[name].values())]
        for name in BENCHMARK_MAPS
    ]
    lines = [
        "## 7. Cechy map a wyniki (Pearson, n = 11 map)",
        "",
        *table(["mapa", *feature_names], feature_rows),
        "Korelacja cechy mapy z win rate persony na tej mapie. Przy n = 11 istotne",
        "dopiero |r| >= 0,60 - to tendencje, nie dowod zaleznosci.",
        "",
    ]
    rows = [correlation_row(data, feature) for feature in feature_names]
    header = ["cecha", *(f"{arm} {SHORT[p]}" for arm in MAIN_ARMS for p in PERSONA_NAMES)]
    lines += table(header, rows)
    objects_per_map(FIGURES / "7_obiekty_na_mapach.png")
    gp_curves(FIGURES / "8_gp_fitness.png")
    lines += [
        "![obiekty](wykresy/7_obiekty_na_mapach.png)",
        "",
        "![gp](wykresy/8_gp_fitness.png)",
        "",
    ]
    return lines


def heatmap_section() -> list[str]:
    lines = [
        "## 8. Heatmapy zachowania",
        "",
        "Wiersze: metody, kolumny: persony. Interaktywnie:",
        "`python -m src.minidungeons.frontend.heatmap --results data/results/<plik>.csv`.",
        "",
    ]
    arms = {arm: METHODS[arm] for arm in MAIN_ARMS}
    for name in BENCHMARK_MAPS:
        heatmaps(FIGURES / f"heatmapa_{name}.png", name, arms)
        lines += [f"![{name}](wykresy/heatmapa_{name}.png)", ""]
    return lines


def sections() -> list[str]:
    data = {name: load(stem) for name, stem in METHODS.items()}
    return [
        *overview_section(),
        *headline_section(data),
        *table2_section(data),
        *gp_vs_ucb1_section(data),
        *persona_section(data),
        *generalization_section(data),
        *budget_section(data),
        *map_features_section(data),
        *heatmap_section(),
        *CAVEATS,
    ]
