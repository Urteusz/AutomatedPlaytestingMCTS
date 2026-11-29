"""Wszystkie wyniki pracy w jednym raporcie: `data/results/WYNIKI.md` + `data/results/wykresy/`.

Nic nie liczy od nowa - czyta obowiazujace CSV. Kazda sekcja raportu odpowiada na jedno
pytanie. Istotnosc jak w artykule (VI-A): dwustronny test t Welcha, p < 0,05, na agregacie
i mapa po mapie (50 prob na mape). Korelacje cech map: Pearson, jednostka obserwacji = mapa.

    .venv/Scripts/python.exe scripts/wyniki.py
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median, stdev, variance

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from merge_ppo_eval import merge  # noqa: E402

from minidungeons.domain.engine import WALL, MiniDungeon  # noqa: E402
from minidungeons.infrastructure.paths import MD2_BENCHMARK_DIR  # noqa: E402
from minidungeons.infrastructure.traces import load_traces, trace_path_for  # noqa: E402

RESULTS = ROOT / "data" / "results"
OUT = RESULTS / "WYNIKI.md"
FIGURES = RESULTS / "wykresy"

PERSONAS = ("runner", "monster_killer", "treasure_collector", "completionist")
SHORT = {
    "runner": "R",
    "monster_killer": "MK",
    "treasure_collector": "TC",
    "completionist": "C",
}
CORE = {
    "runner": "win",
    "monster_killer": "monster_ratio",
    "treasure_collector": "treasure_ratio",
    "completionist": "interactive_ratio",
}
METRICS = {
    "win": "Win rate",
    "monster_ratio": "Potwory (MS)",
    "potion_ratio": "Mikstury (PD)",
    "treasure_ratio": "Skarby (TO)",
    "interactive_ratio": "Obiekty (IC)",
    "ic_total": "Obiekty laczne (IC*)",
    "died": "Zgony",
}
PAIR_METRICS = ("win", "monster_ratio", "potion_ratio", "treasure_ratio", "interactive_ratio")
TABLE2_METRICS = (
    "monster_ratio",
    "potion_ratio",
    "treasure_ratio",
    "interactive_ratio",
    "ic_total",
    "win",
)
TEXT_COLUMNS = ("persona", "map", "search_policy")
# (cecha mapy, kolumna CSV z odsetkiem zebranych obiektow tego rodzaju)
OBJECT_KINDS = (
    ("potwory", "monster_ratio"),
    ("mikstury", "potion_ratio"),
    ("skarby", "treasure_ratio"),
)
NEIGHBOURS = ((-1, 0), (1, 0), (0, -1), (0, 1))

TRAIN = ("map01", "map02", "map03", "map04", "map07", "map10")
MAPS = tuple(f"map{i:02d}" for i in range(1, 12))
TEST = tuple(name for name in MAPS if name not in TRAIN)

METHODS = {
    "UCB1": "ucb1_bfs",
    "GP": "ours_bfs_fix",
    "PPO": "ppo_gen_sample",
    "PPO argmax": "ppo_gen_argmax",
}
PPO_EVALUATIONS = ("ppo_gen_sample", "ppo_gen_argmax", "ppo_persona_sample", "ppo_persona_argmax")
MAIN_ARMS = ("UCB1", "GP", "PPO")
PERSONA_ARMS = ("UCB1", "GP", "PPO", "PPO persona")
HEADLINE_ARMS = ("Art. UCB1", "UCB1", "Art. GP", "GP", "PPO")
TRAINING_HEADER = ["persona", "kroki [mln]", "wybrany punkt [mln]", "czas [h]"]

COLORS = {
    "Art. UCB1": "#c9c9c9",
    "UCB1": "#7f7f7f",
    "Art. GP": "#9ecae1",
    "GP": "#2171b5",
    "PPO": "#e6550d",
    "PPO argmax": "#fdae6b",
    "PPO persona": "#8c2d04",
}
PERSONA_COLORS = {
    "runner": "#2ca02c",
    "monster_killer": "#d62728",
    "treasure_collector": "#ff7f0e",
    "completionist": "#9467bd",
}

# Tabela II artykulu: (srednia, 95% CI) w kolejnosci R, MK, TC, C
PAPER = {
    "Art. UCB1": {
        "monster_ratio": ((0.25, 0.01), (0.29, 0.01), (0.25, 0.01), (0.28, 0.00)),
        "potion_ratio": ((0.05, 0.01), (0.05, 0.01), (0.06, 0.01), (0.05, 0.00)),
        "treasure_ratio": ((0.05, 0.01), (0.05, 0.01), (0.17, 0.02), (0.06, 0.00)),
        "interactive_ratio": ((0.13, 0.01), (0.16, 0.01), (0.19, 0.01), (0.15, 0.00)),
        "win": ((0.10, 0.03), (0.12, 0.03), (0.09, 0.03), (0.13, 0.00)),
        "time_sec": ((277.0, 6.0), (285.0, 4.0), (279.0, 5.0), (278.0, 0.0)),
    },
    "Art. GP": {
        "monster_ratio": ((0.46, 0.02), (0.67, 0.02), (0.59, 0.02), (0.66, 0.03)),
        "potion_ratio": ((0.08, 0.01), (0.04, 0.01), (0.25, 0.02), (0.08, 0.01)),
        "treasure_ratio": ((0.10, 0.01), (0.07, 0.01), (0.35, 0.02), (0.10, 0.01)),
        "interactive_ratio": ((0.25, 0.01), (0.33, 0.01), (0.41, 0.01), (0.34, 0.01)),
        "win": ((1.0, 0.0), (0.73, 0.04), (0.54, 0.04), (1.0, 0.0)),
        "time_sec": ((3.2, 0.3), (83.0, 11.0), (151.0, 12.0), (8.1, 1.2)),
    },
}
# sekcja VI-C1: czas tylko po wygranych partiach - inna miara niz wiersz Tabeli II
PAPER_WON_TIME = {
    "Art. UCB1": (71.0, 167.0, 72.0, 133.0),
    "Art. GP": (None, 2.06, 23.0, None),
}

CAVEATS = [
    "## 10. Zastrzezenia do opisania w pracy",
    "",
    "- Mapy sa rekonstrukcja z rysunkow artykulu, nie oryginalnymi plikami.",
    "- PE (bliskosc wyjscia) w utility liczona BFS-em po terenie; to daje UCB1 ciagly",
    "  kompas do wyjscia i tlumaczy, czemu nasz baseline wygrywa 2-3 razy czesciej.",
    "- IC: artykul najpewniej raportuje laczny odsetek obiektow (IC*), my srednia z trzech.",
    "- Limit 300 s zalezy od sprzetu, dlatego raportujemy tez liczbe iteracji.",
    "- PPO uczy sie z utility persony + bonus 1 za wyjscie, z tarcza 2 ruchow przed",
    "  smiercia (plytkie przeszukanie modelem gry) i z PE liczonym przez portale",
    "  (`pe_portals=on`); MCTS ma `pe_portals=off`. Metryki MS/PD/TO/IC i win od PE nie",
    "  zaleza.",
    "- PPO persona ma wlasne modele tylko dla MK, TC i C; wiersz R to ten sam model co",
    "  w PPO (bonus persony nie zmienia nagrody Runnera).",
    "- PPO argmax gra deterministycznie: 50 prob na mapie to ta sama partia, wiec jego",
    "  przedzial ufnosci i testy sa pozorne - do testow brany jest PPO z losowaniem akcji.",
    "",
]


# --- statystyka (bez scipy: rozklad t przez niekompletna funkcje beta) ---

_TINY = 1e-300


def _nonzero(value: float) -> float:
    return value if abs(value) > _TINY else _TINY


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    """Ulamek lancuchowy niekompletnej funkcji beta, metoda Lentza (Numerical Recipes, betacf)."""

    c = 1.0
    d = 1.0 / _nonzero(1.0 - (a + b) * x / (a + 1.0))
    result = d
    for m in range(1, 300):
        even_term = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        odd_term = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
        for term in (even_term, odd_term):
            d = 1.0 / _nonzero(1.0 + term * d)
            c = _nonzero(1.0 + term / c)
            result *= d * c
        if abs(d * c - 1.0) < 1e-12:
            break
    return result


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """I_x(a, b); powyzej (a+1)/(a+b+2) z symetrii 1 - I_(1-x)(b, a), bo tam ulamek zbiega."""

    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_continued_fraction(a, b, x) / a
    return 1.0 - front * _beta_continued_fraction(b, a, 1.0 - x) / b


def t_test_p(t: float, df: float) -> float:
    """p dwustronne rozkladu t: I_(df/(df+t^2))(df/2, 1/2)."""

    return _regularized_incomplete_beta(df / 2.0, 0.5, df / (df + t * t))


def welch(a: list[float], b: list[float]) -> float:
    """p dwustronnego testu Welcha; przy zerowych wariancjach roznica jest pewna albo zadna."""

    variance_a = variance(a)
    variance_b = variance(b)
    if variance_a == 0.0 and variance_b == 0.0:
        return 1.0 if fmean(a) == fmean(b) else 0.0
    error_a = variance_a / len(a)
    error_b = variance_b / len(b)
    error = error_a + error_b
    df = error ** 2 / (error_a ** 2 / (len(a) - 1) + error_b ** 2 / (len(b) - 1))
    return t_test_p((fmean(a) - fmean(b)) / math.sqrt(error), df)


def pearson(xs: list[float], ys: list[float]) -> tuple[float, float]:
    mean_x = fmean(xs)
    mean_y = fmean(ys)
    sum_xy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    sum_xx = sum((x - mean_x) ** 2 for x in xs)
    sum_yy = sum((y - mean_y) ** 2 for y in ys)
    if sum_xx == 0.0 or sum_yy == 0.0:
        return math.nan, math.nan
    r = max(-1.0, min(1.0, sum_xy / math.sqrt(sum_xx * sum_yy)))
    if abs(r) == 1.0:
        return r, 0.0
    df = len(xs) - 2
    return r, t_test_p(r * math.sqrt(df / (1.0 - r * r)), df)


def mean_ci(values: list[float]) -> tuple[float, float]:
    return fmean(values), 1.96 * stdev(values) / math.sqrt(len(values))


# --- dane ---

def map_features() -> dict[str, dict[str, float]]:
    features = {}
    for name in MAPS:
        game = MiniDungeon(MD2_BENCHMARK_DIR / f"{name}.txt")
        walkable = set(game.passable_cells())
        mean_degree = fmean(
            sum((row + dr, column + dc) in walkable for dr, dc in NEIGHBOURS)
            for row, column in walkable
        )
        kinds = list(game.initial_objects.values())
        features[name] = {
            "potwory": game.initial_killable_monsters,
            "mikstury": game.initial_potions,
            "skarby": game.initial_treasures,
            "portale": kinds.count("portal"),
            "pulapki": kinds.count("trap"),
            "pola przechodnie": len(walkable),
            "dystans wej-wyj": game.exit_distances.get(game.entrance, -1),
            "korytarzowosc": round(4.0 - mean_degree, 2),
        }
    return features


FEATURES = map_features()


def ic_total(row: dict, features: dict[str, float]) -> float:
    """IC jako laczny odsetek obiektow (najpewniej definicja artykulu); nasze IC = mean3."""

    collected = sum(features[kind] * row[ratio] for kind, ratio in OBJECT_KINDS)
    return collected / sum(features[kind] for kind, _ in OBJECT_KINDS)


def parse_row(raw: dict[str, str]) -> dict:
    row = {key: float(value) for key, value in raw.items() if key not in TEXT_COLUMNS}
    row.update(persona=raw["persona"], map=raw["map"])
    row["ic_total"] = ic_total(row, FEATURES[raw["map"]])
    return row


def load(stem: str) -> list[dict]:
    with (RESULTS / f"{stem}.csv").open(encoding="utf-8") as handle:
        return [parse_row(raw) for raw in csv.DictReader(handle)]


def sample(rows: list[dict], persona: str, field: str, maps=None) -> list[float]:
    return [
        row[field] for row in rows
        if row["persona"] == persona and (maps is None or row["map"] in maps)
    ]


def unique(*fields: str) -> tuple[str, ...]:
    """Pola bez powtorzen; u Runnera metryka persony to win."""

    return tuple(dict.fromkeys(fields))


def metric_of(persona: str, field: str | None) -> str:
    """`None` oznacza metryke persony."""

    return field or CORE[persona]


def arm_mean(data: dict[str, list[dict]], arm: str, persona: str, field: str) -> float:
    if arm in PAPER:
        return PAPER[arm][field][PERSONAS.index(persona)][0]
    return fmean(sample(data[arm], persona, field))


def compare(a: list[dict], b: list[dict], persona: str, field: str,
            persona_b: str | None = None) -> tuple[float, int, int]:
    """p na agregacie i liczba map, na ktorych `a` jest istotnie lepsze / gorsze od `b`."""

    persona_b = persona_b or persona
    better = 0
    worse = 0
    for name in MAPS:
        values_a = sample(a, persona, field, {name})
        values_b = sample(b, persona_b, field, {name})
        if welch(values_a, values_b) < 0.05:
            better += fmean(values_a) > fmean(values_b)
            worse += fmean(values_a) < fmean(values_b)
    return welch(sample(a, persona, field), sample(b, persona_b, field)), better, worse


# --- formatowanie ---

def pct(value: float) -> str:
    return f"{100 * value:.1f}"


def thousands(value: float) -> str:
    return f"{value:,.0f}".replace(",", " ")


def cell(values: list[float], percent: bool = True) -> str:
    mean, ci = mean_ci(values)
    return f"{pct(mean)} ± {pct(ci)}" if percent else f"{mean:.1f} ± {ci:.1f}"


def paper_cell(arm: str, field: str, persona: str, percent: bool = True) -> str:
    mean, ci = PAPER[arm][field][PERSONAS.index(persona)]
    return f"{100 * mean:.0f} ± {100 * ci:.0f}" if percent else f"{mean:g} ± {ci:g}"


def mean_pair(first: list[dict], second: list[dict], field: str, persona: str,
              other_persona: str | None = None) -> str:
    first_mean = pct(fmean(sample(first, persona, field)))
    second_mean = pct(fmean(sample(second, other_persona or persona, field)))
    return f"{first_mean} / {second_mean}"


def p_text(p: float) -> str:
    star = "*" if p < 0.05 else ""
    return f"{p:.0e}{star}" if p < 0.001 else f"{p:.3f}{star}"


def table_row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def table(header: list[str], rows: list[list[str]], text: bool = False) -> list[str]:
    align = " --- |" if text else " ---: |"
    separator = "|" + " --- |" + align * (len(header) - 1)
    return [table_row(header), separator, *(table_row(row) for row in rows), ""]


def pair_table(a: list[dict], b: list[dict], name_a: str, name_b: str) -> list[str]:
    rows = []
    for persona in PERSONAS:
        for field in PAIR_METRICS:
            p, better, worse = compare(a, b, persona, field)
            core = " **(persona)**" if field == CORE[persona] else ""
            rows.append([
                f"{SHORT[persona]} - {METRICS[field]}{core}",
                mean_pair(a, b, field, persona),
                p_text(p),
                f"{better}+ / {worse}-",
            ])
    return table(["persona - metryka", f"{name_a} / {name_b}", "p", "mapy"], rows)


# --- wykresy ---

def save(fig, path: Path, dpi: int = 150) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def grouped_bars(path: Path, title: str, arms: dict[str, list[float]], ylabel: str,
                 log: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.2))
    width = 0.8 / len(arms)
    x = np.arange(len(PERSONAS))
    for i, (name, values) in enumerate(arms.items()):
        offset = (i - (len(arms) - 1) / 2) * width
        ax.bar(x + offset, values, width, label=name, color=COLORS.get(name))
    ax.set_xticks(x, [f"{SHORT[p]}\n{p}" for p in PERSONAS])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if log:
        ax.set_yscale("log")
    ax.legend(ncol=len(arms), fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax.grid(axis="y", alpha=0.3)
    save(fig, path)


def radar(path: Path, data: dict[str, list[dict]]) -> None:
    labels = ("MS", "PD", "TO", "IC", "Win")
    fields = ("monster_ratio", "potion_ratio", "treasure_ratio", "interactive_ratio", "win")
    angles = np.linspace(0, 2 * np.pi, len(fields), endpoint=False).tolist()
    closed_angles = angles + angles[:1]
    fig, axes = plt.subplots(1, len(data), figsize=(4.2 * len(data), 4.4),
                             subplot_kw={"polar": True})
    for ax, (name, rows) in zip(axes, data.items(), strict=True):
        for persona in PERSONAS:
            values = [fmean(sample(rows, persona, field)) for field in fields]
            closed_values = values + values[:1]
            color = PERSONA_COLORS[persona]
            ax.plot(closed_angles, closed_values, color=color, label=SHORT[persona])
            ax.fill(closed_angles, closed_values, color=color, alpha=0.08)
        ax.set_xticks(angles, labels)
        ax.set_ylim(0, 1)
        ax.set_title(name, pad=14)
    axes[0].legend(loc="lower left", bbox_to_anchor=(-0.25, -0.15), fontsize=8)
    save(fig, path)


def gp_best_fitness() -> dict[str, dict[int, list[float]]]:
    """persona -> run -> najlepszy fitness w kolejnych generacjach."""

    runs = defaultdict(lambda: defaultdict(list))
    with (RESULTS / "gp_generations_bfs_fix.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            runs[row["persona"]][int(row["run"])].append(float(row["best_fitness"]))
    return runs


def chosen_gp_runs() -> dict[str, int]:
    policies = json.loads(
        (ROOT / "data" / "rules" / "evolved_policies.json").read_text(encoding="utf-8")
    )
    return {
        persona: int(re.search(r"run (\d+)", note).group(1))
        for persona, note in policies["notes"].items()
    }


def gp_curves(path: Path) -> None:
    runs = gp_best_fitness()
    chosen_runs = chosen_gp_runs()
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), sharey=True)
    for ax, persona in zip(axes, PERSONAS, strict=True):
        chosen = chosen_runs[persona]
        for run, values in sorted(runs[persona].items()):
            is_chosen = run == chosen
            ax.plot(range(1, len(values) + 1), values, color=PERSONA_COLORS[persona],
                    alpha=1.0 if is_chosen else 0.18, lw=2 if is_chosen else 1,
                    label=f"wybrany run {chosen}" if is_chosen else None)
        ax.set_title(persona)
        ax.set_xlabel("generacja")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("najlepszy fitness (utility persony)")
    fig.suptitle("Ewolucja GP: 10 uruchomien na persone, mapy treningowe")
    save(fig, path)


def read_ppo_curve(path: Path) -> tuple[dict, dict, float]:
    """Utility i wygrane wg (kroki, mapa treningowa?) oraz czas treningu w godzinach.

    Ocena okresowa idzie na wszystkich 11 mapach.
    """

    utility = defaultdict(list)
    wins = defaultdict(list)
    finished_segments = 0.0
    last = 0.0
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (int(row["timesteps"]), row["map"] in TRAIN)
            utility[key].append(float(row["utility"]))
            wins[key].append(float(row["win"]))
            # zegar zeruje sie przy --resume, wiec sumujemy odcinki
            seconds = float(row["seconds"])
            if seconds < last:
                finished_segments += last
            last = seconds
    return utility, wins, (finished_segments + last) / 3600


def ppo_curves(path: Path, variant: str = "ppo_gen") -> list[list[str]]:
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), sharex=True)
    summary = []
    for persona in PERSONAS:
        folder = RESULTS / variant / persona
        if not folder.exists():
            continue
        utility, wins, hours = read_ppo_curve(folder / "curve.csv")
        steps = sorted({step for step, _ in utility})
        millions = [step / 1e6 for step in steps]
        for col, on_train_maps in enumerate((True, False)):
            for row, series in enumerate((utility, wins)):
                means = [fmean(series[step, on_train_maps]) for step in steps]
                axes[row][col].plot(millions, means, color=PERSONA_COLORS[persona],
                                    label=SHORT[persona])
        best = json.loads((folder / "best.json").read_text(encoding="utf-8"))
        summary.append([
            persona,
            f"{steps[-1] / 1e6:.1f}",
            f"{best['timesteps'] / 1e6:.1f}",
            f"{hours:.1f}",
        ])
    for col, title in enumerate(("6 map treningowych", "5 map testowych")):
        axes[0][col].set_title(title)
        axes[1][col].set_xlabel("kroki treningu [mln]")
        for row, label in enumerate(("srednia utility persony", "win rate")):
            axes[row][col].set_ylabel(label)
            axes[row][col].grid(alpha=0.3)
    axes[0][0].legend(fontsize=8)
    fig.suptitle(f"{variant}: krzywe uczenia (sample efficiency), ocena okresowa na mapach "
                 "treningowych i testowych")
    save(fig, path)
    return summary


def tradeoff(path: Path, data: dict[str, list[dict]]) -> None:
    """Win rate wobec metryki persony; strzalka PPO -> PPO z bonusem persony."""

    fig, ax = plt.subplots(figsize=(7, 5))
    markers = {"GP": "s", "PPO": "o", "PPO persona": "^"}
    for persona in PERSONAS[1:]:
        color = PERSONA_COLORS[persona]
        points = {
            name: (100 * fmean(sample(data[name], persona, "win")),
                   100 * fmean(sample(data[name], persona, CORE[persona])))
            for name in markers
        }
        for name, (x, y) in points.items():
            ax.scatter(x, y, marker=markers[name], s=70, color=color,
                       edgecolor="black", linewidth=0.6)
        ax.annotate("", points["PPO persona"], points["PPO"],
                    arrowprops={"arrowstyle": "->", "color": color})
        ax.annotate(f"{SHORT[persona]} ({METRICS[CORE[persona]]})", points["PPO persona"],
                    textcoords="offset points", xytext=(8, 4), fontsize=8)
    for name, marker in markers.items():
        ax.scatter([], [], marker=marker, color="white", edgecolor="black", label=name)
    ax.set_xlabel("win rate [%]")
    ax.set_ylabel("metryka persony [%]")
    ax.set_title("Bonus persony: czy PPO zbiera wiecej kosztem wygranych?")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    save(fig, path)


def objects_per_map(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.6))
    stacked = np.zeros(len(MAPS))
    for kind, color in (("potwory", "#d62728"), ("mikstury", "#2ca02c"), ("skarby", "#ff7f0e")):
        values = np.array([FEATURES[name][kind] for name in MAPS], dtype=float)
        ax.bar(MAPS, values, bottom=stacked, label=kind, color=color)
        stacked += values
    for i, name in enumerate(MAPS):
        if name in TRAIN:
            ax.text(i, stacked[i] + 0.4, "tren.", ha="center", fontsize=7)
    ax.set_ylabel("liczba obiektow")
    ax.set_title("Obiekty interaktywne na mapach (tren. = mapa treningowa GP i PPO)")
    ax.legend(fontsize=8)
    save(fig, path)


def visit_heat(traces: list[dict], persona: str, shape: tuple[int, int]) -> np.ndarray:
    """Srednia liczba odwiedzin pola na partie."""

    heat = np.zeros(shape)
    games = [trace for trace in traces if trace["persona"] == persona]
    for trace in games:
        for row, column in trace["path"]:
            heat[row, column] += 1
    heat /= max(len(games), 1)
    return heat


def heatmaps(path: Path, map_name: str, arms: dict[str, str]) -> None:
    game = MiniDungeon(MD2_BENCHMARK_DIR / f"{map_name}.txt")
    walls = np.array([[game.terrain[row][column] == WALL for column in range(game.width)]
                      for row in range(game.height)])
    panel = 2.0
    figsize = (4 * panel + 0.6, len(arms) * panel * game.height / game.width + 0.7)
    fig, axes = plt.subplots(len(arms), 4, figsize=figsize)
    for row, (name, stem) in enumerate(arms.items()):
        traces = [trace for trace in load_traces(trace_path_for(RESULTS / f"{stem}.csv"))
                  if trace["map"] == map_name]
        for col, persona in enumerate(PERSONAS):
            heat = visit_heat(traces, persona, walls.shape)
            shown = np.ma.masked_where(walls | (heat == 0), np.log1p(heat))
            ax = axes[row][col]
            ax.imshow(walls, cmap="Greys", vmin=0, vmax=1.6)
            ax.imshow(shown, cmap="inferno_r")
            for (y, x), marker in ((game.entrance, "o"), (game.exit, "s")):
                ax.plot(x, y, marker, color="#00a0ff", ms=5)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(persona, fontsize=9)
            if col == 0:
                ax.set_ylabel(name, fontsize=9)
    fig.suptitle(f"{map_name}: odwiedziny pol (srednio na partie, skala log); "
                 "kolko = wejscie, kwadrat = wyjscie", fontsize=10)
    save(fig, path, dpi=130)


# --- sekcje raportu ---

def overview_section() -> list[str]:
    return [
        "# Wyniki - MiniDungeons 2, persony proceduralne (replikacja arXiv:1802.06881 + PPO)",
        "",
        "Wygenerowane przez `scripts/wyniki.py` z obowiazujacych CSV - nic tu nie jest pisane",
        "recznie. Kazda sekcja odpowiada na jedno pytanie.",
        "",
        "## 0. Co porownujemy",
        "",
        *table(["skrot", "metoda", "plik", "uczenie"], [
            ["Art. UCB1 / Art. GP", "liczby z Tabeli II artykulu", "-", "-"],
            ["UCB1", "MCTS z UCB1 (baseline, bez uczenia)", "`ucb1_bfs.csv`", "brak"],
            ["GP", "MCTS z tree policy ewoluowana przez GP", "`ours_bfs_fix.csv`",
             "ewolucja na 6 mapach treningowych"],
            ["PPO", "PPO, akcje losowane z polityki", "`ppo_gen_sample.csv`",
             "6 map treningowych + 75% map z generatora"],
            ["PPO argmax", "ten sam model, zawsze najlepsza akcja", "`ppo_gen_argmax.csv`",
             "jak wyzej"],
            ["PPO persona", "PPO, bonus za wyjscie = metryka persony, akcje losowane",
             "`ppo_persona_sample.csv` (R z `ppo_gen`)", "jak PPO"],
        ], text=True),
        "Kazda metoda: 4 persony x 11 map x 50 prob = 2200 partii. MCTS ma limit 300 s na",
        f"partie. Mapy treningowe: {', '.join(TRAIN)}; pozostale 5 to mapy testowe.",
        "Persony: R = Runner (cel: wyjscie), MK = Monster Killer (potwory), TC = Treasure",
        "Collector (skarby), C = Completionist (wszystkie obiekty). Metryka persony: R - win",
        "rate, MK - MS, TC - TO, C - IC. `*` przy p = istotne (Welch, p < 0,05).",
        "",
    ]


def headline_bars(data: dict[str, list[dict]], field: str | None, file_name: str,
                  title: str) -> None:
    arms = {
        arm: [100 * arm_mean(data, arm, persona, metric_of(persona, field))
              for persona in PERSONAS]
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
    for persona in PERSONAS:
        for field in unique(CORE[persona], "win"):
            rows.append([
                f"{SHORT[persona]} - {METRICS[field]}",
                paper_cell("Art. UCB1", field, persona),
                cell(sample(data["UCB1"], persona, field)),
                paper_cell("Art. GP", field, persona),
                cell(sample(data["GP"], persona, field)),
                cell(sample(data["PPO"], persona, field)),
            ])
    lines += table(["persona - metryka", "Art. UCB1", "UCB1", "Art. GP", "GP", "PPO"], rows)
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
    reference = PAPER_WON_TIME[paper_arm][PERSONAS.index(persona)]
    reference_text = "-" if reference is None else f"{reference:g}"
    return f"{fmean(times):.1f} ({reference_text})"


def table2_rows(paper_arm: str, rows: list[dict]) -> list[list[str]]:
    result = []
    for field in TABLE2_METRICS:
        # artykul ma jedno IC, wiec IC* porownujemy z tym samym wierszem
        paper_field = "interactive_ratio" if field == "ic_total" else field
        result.append([f"{METRICS[field]} - artykul",
                       *(paper_cell(paper_arm, paper_field, p) for p in PERSONAS)])
        result.append([f"{METRICS[field]} - nasze",
                       *(cell(sample(rows, p, field)) for p in PERSONAS)])
    result.append(["Czas partii [s] - artykul",
                   *(paper_cell(paper_arm, "time_sec", p, False) for p in PERSONAS)])
    result.append(["Czas partii [s] - nasze",
                   *(cell(sample(rows, p, "time_sec"), False) for p in PERSONAS)])
    result.append(["Czas wygranej [s] - nasze (artykul)",
                   *(won_time_cell(rows, paper_arm, p) for p in PERSONAS)])
    result.append(["Iteracje MCTS (mediana)",
                   *(thousands(median(sample(rows, p, "iterations"))) for p in PERSONAS)])
    return result


def table2_section(data: dict[str, list[dict]]) -> list[str]:
    lines = [
        "## 2. Pelna Tabela II: artykul vs nasze",
        "",
        "IC = srednia z MS, PD, TO (nasza konwencja `ic=mean3`); IC* = laczny odsetek",
        "wszystkich obiektow, najpewniej definicja artykulu.",
        "",
    ]
    header = ["metryka", *(SHORT[p] for p in PERSONAS)]
    for paper_arm, arm in (("Art. UCB1", "UCB1"), ("Art. GP", "GP")):
        lines += [f"### {arm}", "", *table(header, table2_rows(paper_arm, data[arm]))]
    return lines


def gp_vs_ucb1_section(data: dict[str, list[dict]]) -> list[str]:
    return [
        "## 3. Czy GP jest lepsze od UCB1? (odpowiednik Tabeli III)",
        "",
        "Srednia GP / UCB1 [%], p na agregacie (550 vs 550 partii), oraz liczba map z 11,",
        "na ktorych GP jest istotnie lepsze (+) / gorsze (-) (50 vs 50 partii).",
        "",
        *pair_table(data["GP"], data["UCB1"], "GP", "UCB1"),
    ]


def ms_per_move(rows: list[dict], persona: str) -> float:
    return 1000 * median(row["time_sec"] / max(row["steps"], 1)
                         for row in rows if row["persona"] == persona)


def deaths_and_time_lines(data: dict[str, list[dict]]) -> list[str]:
    lines = [
        "### Zgony i czas",
        "",
        "Czas na ruch = czas partii / liczba krokow. Dla MCTS to czas znalezienia",
        "rozwiazania podzielony na ruchy (drzewo szuka do wyjscia albo 300 s, potem gra);",
        "dla PPO to czysty czas decyzji sieci (bez treningu).",
        "",
    ]
    rows = []
    for name, arm_rows in data.items():
        rows.append([name, *(
            f"{pct(fmean(sample(arm_rows, p, 'died')))} / {ms_per_move(arm_rows, p):.1f}"
            for p in PERSONAS
        )])
    lines += table(["metoda", *(f"{SHORT[p]}: zgony % / ms na ruch" for p in PERSONAS)], rows)
    mean_times = {
        name: [fmean(sample(data[name], p, "time_sec")) for p in PERSONAS] for name in METHODS
    }
    grouped_bars(FIGURES / "4_czas_partii.png", "Sredni czas partii (skala log)",
                 mean_times, "s", log=True)
    lines += ["![czas](wykresy/4_czas_partii.png)", ""]
    training = ppo_curves(FIGURES / "5_ppo_krzywe.png")
    lines += [
        "Koszt treningu PPO (zapisany w `curve.csv`):",
        "",
        *table(TRAINING_HEADER, training),
        "![ppo](wykresy/5_ppo_krzywe.png)",
        "",
    ]
    return lines


def ppo_bonus_lines(data: dict[str, list[dict]]) -> list[str]:
    ppo = data["PPO"]
    bonus = data["PPO persona"]
    lines = [
        "### PPO z bonusem persony",
        "",
        "PPO dostaje za wyjscie stala premie 1, wiec oplaca mu sie wyjsc jak najszybciej,",
        "niezaleznie od persony. Wariant `--bonus persona` mnozy te premie przez metryke",
        "persony w chwili wyjscia (MK: MS, TC: TO, C: IC): wyjscie z pustymi rekami jest",
        "warte malo, wyjscie po zebraniu wszystkiego - pelna premie. Runner bez zmian.",
        "Ten sam budzet (6 mln krokow), generator i tarcza co PPO. Srednia PPO / PPO",
        "persona [%], p na agregacie, mapy z 11 z istotna roznica (+ lepiej, - gorzej).",
        "",
    ]
    rows = []
    for persona in PERSONAS[1:]:
        for field in unique(CORE[persona], "interactive_ratio", "win", "died"):
            p, better, worse = compare(bonus, ppo, persona, field)
            rows.append([
                f"{SHORT[persona]} - {METRICS[field]}",
                mean_pair(ppo, bonus, field, persona),
                p_text(p),
                f"{better}+ / {worse}-",
            ])
    lines += table(["persona - metryka", "PPO / PPO persona", "p", "mapy"], rows)
    tradeoff(FIGURES / "9_ppo_bonus_persony.png", data)
    training = ppo_curves(FIGURES / "5b_ppo_persona_krzywe.png", "ppo_persona")
    lines += [
        "![bonus](wykresy/9_ppo_bonus_persony.png)",
        "",
        *table(TRAINING_HEADER, training),
        "![ppo persona](wykresy/5b_ppo_persona_krzywe.png)",
        "",
    ]
    return lines


def ppo_section(data: dict[str, list[dict]]) -> list[str]:
    lines = ["## 4. PPO wobec MCTS", ""]
    for label in ("UCB1", "GP"):
        lines += [f"### PPO vs {label}", "", *pair_table(data["PPO"], data[label], "PPO", label)]
    lines += deaths_and_time_lines(data)
    lines += ppo_bonus_lines(data)
    return lines


def persona_separation_row(rows: list[dict], persona: str) -> list[str]:
    field = CORE[persona]
    result = [f"{SHORT[persona]} ({METRICS[field]})"]
    for other in PERSONAS:
        if other == persona:
            result.append("-")
            continue
        p, better, _ = compare(rows, rows, persona, field, other)
        result.append(f"{mean_pair(rows, rows, field, persona, other)}, "
                      f"p={p_text(p)}, {better}/11")
    return result


def persona_section(data: dict[str, list[dict]]) -> list[str]:
    lines = [
        "## 5. Czy persony graja inaczej? (odpowiednik Tabeli IV)",
        "",
        "Dla MK, TC i C: ich metryka persony wobec tej samej metryki u kazdej innej",
        "persony tej samej metody. Komorka: srednia persony / srednia drugiej [%], p,",
        "liczba map z 11, na ktorych persona jest istotnie wyzej.",
        "",
    ]
    header = ["persona", *(f"vs {SHORT[p]}" for p in PERSONAS)]
    for name in PERSONA_ARMS:
        rows = [persona_separation_row(data[name], persona) for persona in PERSONAS[1:]]
        lines += [f"### {name}", "", *table(header, rows)]
    radar(FIGURES / "6_radar.png", {name: data[name] for name in PERSONA_ARMS})
    lines += ["![radar](wykresy/6_radar.png)", ""]
    return lines


def train_test_cell(rows: list[dict], persona: str) -> str:
    parts = []
    for field in unique("win", CORE[persona]):
        on_train = pct(fmean(sample(rows, persona, field, TRAIN)))
        on_test = pct(fmean(sample(rows, persona, field, TEST)))
        parts.append(f"{on_train}/{on_test}")
    return " ; ".join(parts)


def generalization_section(data: dict[str, list[dict]]) -> list[str]:
    lines = [
        "## 6. Generalizacja: mapy treningowe vs testowe",
        "",
        "Win rate i metryka persony [%] na 6 mapach treningowych / 5 testowych. Mapy nie sa",
        "rownie trudne (UCB1, ktory sie nie uczy, ma rozne wyniki w obu grupach), wiec",
        "spadek trzeba czytac wzgledem UCB1.",
        "",
    ]
    rows = [
        [name, *(train_test_cell(arm_rows, persona) for persona in PERSONAS)]
        for name, arm_rows in data.items()
    ]
    lines += table(["metoda", "R win", "MK win ; MS", "TC win ; TO", "C win ; IC"], rows)
    lines += ["Win rate na kazdej mapie [%] (`t` = mapa treningowa):", ""]
    header = ["metoda", *(name[3:] + ("t" if name in TRAIN else "") for name in MAPS)]
    for persona in PERSONAS:
        rows = [
            [arm, *(pct(fmean(sample(data[arm], persona, "win", {name}))) for name in MAPS)]
            for arm in data
        ]
        lines += [f"**{persona}**", "", *table(header, rows)]
    return lines


def budget_section(data: dict[str, list[dict]]) -> list[str]:
    budget = load("ucb1_native_3m")
    lines = [
        "## 7. Czy wynik UCB1 zalezy od budzetu?",
        "",
        "Artykul: 2-5 mln wezlow na partie; nasz UCB1 miesci ~400 tys. iteracji w 300 s.",
        "Ten sam UCB1 przy 3 mln iteracji (port C++, `ucb1_native_3m.csv`):",
        "",
    ]
    rows = []
    for label, field in (("win", "win"), ("metryka persony", None)):
        for budget_label, arm_rows in (("300 s", data["UCB1"]), ("3 mln iteracji", budget)):
            rows.append([f"{label}, {budget_label}", *(
                pct(fmean(sample(arm_rows, p, metric_of(p, field)))) for p in PERSONAS
            )])
    lines += table(["", *(SHORT[p] for p in PERSONAS)], rows)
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
    xs = [FEATURES[name][feature] for name in MAPS]
    row = [feature]
    for arm in MAIN_ARMS:
        for persona in PERSONAS:
            ys = [fmean(sample(data[arm], persona, "win", {name})) for name in MAPS]
            row.append(correlation_text(*pearson(xs, ys)))
    return row


def map_features_section(data: dict[str, list[dict]]) -> list[str]:
    feature_names = list(FEATURES["map01"])
    feature_rows = [
        [name + (" (t)" if name in TRAIN else ""), *(f"{v:g}" for v in FEATURES[name].values())]
        for name in MAPS
    ]
    lines = [
        "## 8. Cechy map a wyniki (Pearson, n = 11 map)",
        "",
        *table(["mapa", *feature_names], feature_rows),
        "Korelacja cechy mapy z win rate persony na tej mapie. Przy n = 11 istotne",
        "dopiero |r| >= 0,60 - to tendencje, nie dowod zaleznosci.",
        "",
    ]
    rows = [correlation_row(data, feature) for feature in feature_names]
    header = ["cecha", *(f"{arm} {SHORT[p]}" for arm in MAIN_ARMS for p in PERSONAS)]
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
        "## 9. Heatmapy zachowania",
        "",
        "Wiersze: metody, kolumny: persony. Interaktywnie:",
        "`python -m src.minidungeons.frontend.heatmap --results data/results/<plik>.csv`.",
        "",
    ]
    arms = {arm: METHODS[arm] for arm in MAIN_ARMS}
    for name in MAPS:
        heatmaps(FIGURES / f"heatmapa_{name}.png", name, arms)
        lines += [f"![{name}](wykresy/heatmapa_{name}.png)", ""]
    return lines


def main() -> None:
    for name in PPO_EVALUATIONS:
        merge(name)
    data = {name: load(stem) for name, stem in METHODS.items()}
    # bonus persony nie zmienia nagrody Runnera, wiec R bierzemy z ppo_gen
    ppo_runner = [row for row in data["PPO"] if row["persona"] == "runner"]
    data["PPO persona"] = ppo_runner + load("ppo_persona_sample")
    FIGURES.mkdir(exist_ok=True)
    lines = [
        *overview_section(),
        *headline_section(data),
        *table2_section(data),
        *gp_vs_ucb1_section(data),
        *ppo_section(data),
        *persona_section(data),
        *generalization_section(data),
        *budget_section(data),
        *map_features_section(data),
        *heatmap_section(),
        *CAVEATS,
    ]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"{OUT}\n{FIGURES} ({len(list(FIGURES.glob('*.png')))} wykresow)")


if __name__ == "__main__":
    main()
