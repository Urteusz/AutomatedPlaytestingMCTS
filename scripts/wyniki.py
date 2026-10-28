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
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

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
SHORT = dict(zip(PERSONAS, ("R", "MK", "TC", "C"), strict=True))
CORE = {"runner": "win", "monster_killer": "monster_ratio",
        "treasure_collector": "treasure_ratio", "completionist": "interactive_ratio"}
METRICS = {"win": "Win rate", "monster_ratio": "Potwory (MS)", "potion_ratio": "Mikstury (PD)",
           "treasure_ratio": "Skarby (TO)", "interactive_ratio": "Obiekty (IC)",
           "ic_total": "Obiekty laczne (IC*)", "died": "Zgony"}
TRAIN = ("map01", "map02", "map03", "map04", "map07", "map10")
MAPS = tuple(f"map{i:02d}" for i in range(1, 12))
METHODS = {"UCB1": "ucb1_bfs", "GP": "ours_bfs_fix", "PPO": "ppo_gen_sample",
           "PPO argmax": "ppo_gen_argmax"}
COLORS = {"Art. UCB1": "#c9c9c9", "UCB1": "#7f7f7f", "Art. GP": "#9ecae1", "GP": "#2171b5",
          "PPO": "#e6550d", "PPO argmax": "#fdae6b", "PPO persona": "#8c2d04"}
PERSONA_COLORS = dict(zip(PERSONAS, ("#2ca02c", "#d62728", "#ff7f0e", "#9467bd"), strict=True))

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
PAPER_WON_TIME = {"Art. UCB1": (71.0, 167.0, 72.0, 133.0), "Art. GP": (None, 2.06, 23.0, None)}


# --- statystyka (bez scipy: rozklad t przez niekompletna funkcje beta) -------

def _betacf(a: float, b: float, x: float) -> float:
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        for num in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                    -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1.0 + num * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + num / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-12:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0 or x >= 1.0:
        return 0.0 if x <= 0.0 else 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                     + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_p(t: float, df: float) -> float:
    """p dwustronne rozkladu t."""

    return _betai(df / 2.0, 0.5, df / (df + t * t))


def welch(a: list[float], b: list[float]) -> float:
    """p dwustronnego testu Welcha; przy zerowych wariancjach roznica jest pewna albo zadna."""

    va, vb = st.variance(a), st.variance(b)
    if va == 0.0 and vb == 0.0:
        return 1.0 if st.fmean(a) == st.fmean(b) else 0.0
    na, nb = len(a), len(b)
    se2 = va / na + vb / nb
    df = se2 ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    return t_p((st.fmean(a) - st.fmean(b)) / math.sqrt(se2), df)


def pearson(xs: list[float], ys: list[float]) -> tuple[float, float]:
    mx, my = st.fmean(xs), st.fmean(ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    sxx, syy = sum((x - mx) ** 2 for x in xs), sum((y - my) ** 2 for y in ys)
    if sxx == 0.0 or syy == 0.0:
        return math.nan, math.nan
    r = max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))
    df = len(xs) - 2
    return r, 0.0 if abs(r) == 1.0 else t_p(r * math.sqrt(df / (1.0 - r * r)), df)


def mean_ci(values: list[float]) -> tuple[float, float]:
    return st.fmean(values), 1.96 * st.stdev(values) / math.sqrt(len(values))


# --- dane ----------------------------------------------------------------------

def map_features() -> dict[str, dict[str, float]]:
    features = {}
    for name in MAPS:
        game = MiniDungeon(MD2_BENCHMARK_DIR / f"{name}.txt")
        walkable = {(r, c) for r in range(game.height) for c in range(game.width)
                    if game.terrain[r][c] != WALL}
        degree = st.fmean(sum((r + dr, c + dc) in walkable
                              for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)))
                          for r, c in walkable)
        kinds = list(game._object_template.values())
        features[name] = {
            "potwory": game._initial_killable_monsters, "mikstury": game._initial_potions,
            "skarby": game._initial_treasures, "portale": kinds.count("portal"),
            "pulapki": kinds.count("trap"), "pola przechodnie": len(walkable),
            "dystans wej-wyj": game.exit_distances.get(game.entrance, -1),
            "korytarzowosc": round(4.0 - degree, 2),
        }
    return features


FEATURES = map_features()


def load(stem: str) -> list[dict]:
    path = RESULTS / f"{stem}.csv"
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    out = []
    for row in rows:
        value = {k: float(v) for k, v in row.items()
                 if k not in ("persona", "map", "search_policy")}
        value.update(persona=row["persona"], map=row["map"])
        f = FEATURES[row["map"]]
        # IC jako laczny odsetek obiektow (najpewniej definicja artykulu); nasze IC = mean3
        counts = (f["potwory"], f["mikstury"], f["skarby"])
        value["ic_total"] = sum(n * value[k] for n, k in zip(
            counts, ("monster_ratio", "potion_ratio", "treasure_ratio"), strict=True)) / sum(counts)
        out.append(value)
    return out


def sample(rows: list[dict], persona: str, field: str, maps=None) -> list[float]:
    return [r[field] for r in rows
            if r["persona"] == persona and (maps is None or r["map"] in maps)]


def pct(value: float) -> str:
    return f"{100 * value:.1f}"


def cell(values: list[float], percent: bool = True) -> str:
    mean, ci = mean_ci(values)
    return f"{pct(mean)} ± {pct(ci)}" if percent else f"{mean:.1f} ± {ci:.1f}"


def paper_cell(arm: str, field: str, persona: str, percent: bool = True) -> str:
    mean, ci = PAPER[arm][field][PERSONAS.index(persona)]
    return f"{100 * mean:.0f} ± {100 * ci:.0f}" if percent else f"{mean:g} ± {ci:g}"


def p_text(p: float) -> str:
    star = "*" if p < 0.05 else ""
    return f"{p:.0e}{star}" if p < 0.001 else f"{p:.3f}{star}"


def compare(a: list[dict], b: list[dict], persona: str, field: str,
            persona_b: str | None = None) -> tuple[float, int, int]:
    """p na agregacie i liczba map, na ktorych `a` jest istotnie lepsze / gorsze od `b`."""

    persona_b = persona_b or persona
    better = worse = 0
    for name in MAPS:
        xa, xb = sample(a, persona, field, {name}), sample(b, persona_b, field, {name})
        if welch(xa, xb) < 0.05:
            better += st.fmean(xa) > st.fmean(xb)
            worse += st.fmean(xa) < st.fmean(xb)
    return welch(sample(a, persona, field), sample(b, persona_b, field)), better, worse


def table(header: list[str], rows: list[list[str]], text: bool = False) -> list[str]:
    align = " --- |" if text else " ---: |"
    return ["| " + " | ".join(header) + " |", "|" + " --- |" + align * (len(header) - 1),
            *("| " + " | ".join(row) + " |" for row in rows), ""]


# --- wykresy -------------------------------------------------------------------

def grouped_bars(path: Path, title: str, arms: dict[str, list[float]], ylabel: str,
                 log: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.2))
    width = 0.8 / len(arms)
    x = np.arange(len(PERSONAS))
    for i, (name, values) in enumerate(arms.items()):
        ax.bar(x + (i - (len(arms) - 1) / 2) * width, values, width, label=name,
               color=COLORS.get(name))
    ax.set_xticks(x, [f"{SHORT[p]}\n{p}" for p in PERSONAS])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if log:
        ax.set_yscale("log")
    ax.legend(ncol=len(arms), fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def radar(path: Path, data: dict[str, list[dict]]) -> None:
    axes_names = ("MS", "PD", "TO", "IC", "Win")
    fields = ("monster_ratio", "potion_ratio", "treasure_ratio", "interactive_ratio", "win")
    angles = np.linspace(0, 2 * np.pi, len(fields), endpoint=False).tolist()
    fig, axes = plt.subplots(1, len(data), figsize=(4.2 * len(data), 4.4),
                             subplot_kw={"polar": True})
    for ax, (name, rows) in zip(axes, data.items(), strict=True):
        for persona in PERSONAS:
            values = [st.fmean(sample(rows, persona, f)) for f in fields]
            ax.plot(angles + angles[:1], values + values[:1], color=PERSONA_COLORS[persona],
                    label=SHORT[persona])
            ax.fill(angles + angles[:1], values + values[:1], color=PERSONA_COLORS[persona],
                    alpha=0.08)
        ax.set_xticks(angles, axes_names)
        ax.set_ylim(0, 1)
        ax.set_title(name, pad=14)
    axes[0].legend(loc="lower left", bbox_to_anchor=(-0.25, -0.15), fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def gp_curves(path: Path) -> None:
    runs = defaultdict(lambda: defaultdict(list))
    with (RESULTS / "gp_generations_bfs_fix.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            runs[row["persona"]][int(row["run"])].append(float(row["best_fitness"]))
    notes = json.loads((ROOT / "data" / "rules" / "evolved_policies.json")
                       .read_text(encoding="utf-8"))["notes"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), sharey=True)
    for ax, persona in zip(axes, PERSONAS, strict=True):
        chosen = int(re.search(r"run (\d+)", notes[persona]).group(1))
        for run, values in sorted(runs[persona].items()):
            ax.plot(range(1, len(values) + 1), values, color=PERSONA_COLORS[persona],
                    alpha=1.0 if run == chosen else 0.18, lw=2 if run == chosen else 1,
                    label=f"wybrany run {chosen}" if run == chosen else None)
        ax.set_title(persona)
        ax.set_xlabel("generacja")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("najlepszy fitness (utility persony)")
    fig.suptitle("Ewolucja GP: 10 uruchomien na persone, mapy treningowe")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ppo_curves(path: Path, variant: str = "ppo_gen") -> list[list[str]]:
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), sharex=True)
    summary = []
    for persona in PERSONAS:
        folder = RESULTS / variant / persona
        if not folder.exists():
            continue
        # (kroki, mapy treningowe?) -> (utility, wygrane); ocena idzie na wszystkich 11 mapach
        by_step = defaultdict(lambda: ([], []))
        done = last = 0.0
        with (folder / "curve.csv").open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                utility, wins = by_step[int(row["timesteps"]), row["map"] in TRAIN]
                utility.append(float(row["utility"]))
                wins.append(float(row["win"]))
                # zegar zeruje sie przy --resume, wiec sumujemy odcinki
                now = float(row["seconds"])
                if now < last:
                    done += last
                last = now
        steps = sorted({step for step, _ in by_step})
        for col, train in enumerate((True, False)):
            for row_, index in ((0, 0), (1, 1)):
                axes[row_][col].plot([s / 1e6 for s in steps],
                                     [st.fmean(by_step[s, train][index]) for s in steps],
                                     color=PERSONA_COLORS[persona], label=SHORT[persona])
        best = json.loads((folder / "best.json").read_text(encoding="utf-8"))
        summary.append([persona, f"{steps[-1] / 1e6:.1f}", f"{best['timesteps'] / 1e6:.1f}",
                        f"{(done + last) / 3600:.1f}"])
    for col, maps in enumerate(("6 map treningowych", "5 map testowych")):
        axes[0][col].set_title(maps)
        axes[1][col].set_xlabel("kroki treningu [mln]")
        for row_, label in enumerate(("srednia utility persony", "win rate")):
            axes[row_][col].set_ylabel(label)
            axes[row_][col].grid(alpha=0.3)
    axes[0][0].legend(fontsize=8)
    fig.suptitle(f"{variant}: krzywe uczenia (sample efficiency), ocena okresowa na mapach "
                 "treningowych i testowych")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return summary


def tradeoff(path: Path, data: dict[str, list[dict]]) -> None:
    """Win rate wobec metryki persony; strzalka PPO -> PPO z bonusem persony."""

    fig, ax = plt.subplots(figsize=(7, 5))
    markers = {"GP": "s", "PPO": "o", "PPO persona": "^"}
    for persona in PERSONAS[1:]:
        points = {name: (100 * st.fmean(sample(data[name], persona, "win")),
                         100 * st.fmean(sample(data[name], persona, CORE[persona])))
                  for name in markers}
        for name, (x, y) in points.items():
            ax.scatter(x, y, marker=markers[name], s=70, color=PERSONA_COLORS[persona],
                       edgecolor="black", linewidth=0.6)
        ax.annotate("", points["PPO persona"], points["PPO"],
                    arrowprops={"arrowstyle": "->", "color": PERSONA_COLORS[persona]})
        ax.annotate(f"{SHORT[persona]} ({METRICS[CORE[persona]]})", points["PPO persona"],
                    textcoords="offset points", xytext=(8, 4), fontsize=8)
    for name, marker in markers.items():
        ax.scatter([], [], marker=marker, color="white", edgecolor="black", label=name)
    ax.set_xlabel("win rate [%]")
    ax.set_ylabel("metryka persony [%]")
    ax.set_title("Bonus persony: czy PPO zbiera wiecej kosztem wygranych?")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def objects_per_map(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.6))
    bottom = np.zeros(len(MAPS))
    for kind, color in (("potwory", "#d62728"), ("mikstury", "#2ca02c"), ("skarby", "#ff7f0e")):
        values = np.array([FEATURES[m][kind] for m in MAPS], dtype=float)
        ax.bar(MAPS, values, bottom=bottom, label=kind, color=color)
        bottom += values
    for i, name in enumerate(MAPS):
        if name in TRAIN:
            ax.text(i, bottom[i] + 0.4, "tren.", ha="center", fontsize=7)
    ax.set_ylabel("liczba obiektow")
    ax.set_title("Obiekty interaktywne na mapach (tren. = mapa treningowa GP i PPO)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def heatmaps(path: Path, map_name: str, arms: dict[str, str]) -> None:
    game = MiniDungeon(MD2_BENCHMARK_DIR / f"{map_name}.txt")
    walls = np.array([[game.terrain[r][c] == WALL for c in range(game.width)]
                      for r in range(game.height)])
    panel = 2.0
    fig, axes = plt.subplots(len(arms), 4, figsize=(
        4 * panel + 0.6, len(arms) * panel * game.height / game.width + 0.7))
    for row, (name, stem) in enumerate(arms.items()):
        records = [t for t in load_traces(trace_path_for(RESULTS / f"{stem}.csv"))
                   if t["map"] == map_name]
        for col, persona in enumerate(PERSONAS):
            heat = np.zeros(walls.shape)
            games = [t for t in records if t["persona"] == persona]
            for trace in games:
                for r, c in trace["path"]:
                    heat[r, c] += 1
            heat /= max(len(games), 1)
            shown = np.ma.masked_where(walls | (heat == 0), np.log1p(heat))
            ax = axes[row][col]
            ax.imshow(walls, cmap="Greys", vmin=0, vmax=1.6)
            ax.imshow(shown, cmap="inferno_r")
            for (r, c), marker in ((game.entrance, "o"), (game.exit, "s")):
                ax.plot(c, r, marker, color="#00a0ff", ms=5)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(persona, fontsize=9)
            if col == 0:
                ax.set_ylabel(name, fontsize=9)
    fig.suptitle(f"{map_name}: odwiedziny pol (srednio na partie, skala log); "
                 "kolko = wejscie, kwadrat = wyjscie", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --- raport --------------------------------------------------------------------

def main() -> None:
    for name in ("ppo_gen_sample", "ppo_gen_argmax", "ppo_persona_sample", "ppo_persona_argmax"):
        merge(name)
    data = {name: load(stem) for name, stem in METHODS.items()}
    ucb, gp, ppo = data["UCB1"], data["GP"], data["PPO"]
    # bonus persony nie zmienia nagrody Runnera, wiec R bierzemy z ppo_gen
    data["PPO persona"] = ([r for r in ppo if r["persona"] == "runner"]
                           + load("ppo_persona_sample"))
    FIGURES.mkdir(exist_ok=True)
    lines = [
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

    # 1. najwazniejsze liczby
    lines += ["## 1. Najwazniejsze liczby (slajd)", "",
              "Metryka persony i win rate, srednia ± 95% CI [%].", ""]
    rows = []
    for persona in PERSONAS:
        for field in dict.fromkeys((CORE[persona], "win")):
            rows.append([f"{SHORT[persona]} - {METRICS[field]}",
                         paper_cell("Art. UCB1", field, persona), cell(sample(ucb, persona, field)),
                         paper_cell("Art. GP", field, persona), cell(sample(gp, persona, field)),
                         cell(sample(ppo, persona, field))])
    lines += table(["persona - metryka", "Art. UCB1", "UCB1", "Art. GP", "GP", "PPO"], rows)
    lines += [
        "![win rate](wykresy/1_win_rate.png)", "",
        "![metryka persony](wykresy/2_metryka_persony.png)", "",
    ]
    for field, file, title in (("win", "1_win_rate.png", "Win rate"),
                               (None, "2_metryka_persony.png",
                                "Metryka persony (R: win, MK: MS, TC: TO, C: IC)")):
        arms = {}
        for name in ("Art. UCB1", "UCB1", "Art. GP", "GP", "PPO"):
            arms[name] = [100 * (PAPER[name][field or CORE[p]][i][0] if name in PAPER
                                 else st.fmean(sample(data[name], p, field or CORE[p])))
                          for i, p in enumerate(PERSONAS)]
        grouped_bars(FIGURES / file, title, arms, "%")

    # 2. tabela II
    lines += ["## 2. Pelna Tabela II: artykul vs nasze", "",
              "IC = srednia z MS, PD, TO (nasza konwencja `ic=mean3`); IC* = laczny odsetek",
              "wszystkich obiektow, najpewniej definicja artykulu.", ""]
    for arm_paper, name in (("Art. UCB1", "UCB1"), ("Art. GP", "GP")):
        rows = []
        for field in ("monster_ratio", "potion_ratio", "treasure_ratio", "interactive_ratio",
                      "ic_total", "win"):
            for label, source in ((f"{METRICS[field]} - artykul", arm_paper),
                                  (f"{METRICS[field]} - nasze", name)):
                if source in PAPER:
                    key = "interactive_ratio" if field == "ic_total" else field
                    rows.append([label] + [paper_cell(source, key, p) for p in PERSONAS])
                else:
                    rows.append([label] + [cell(sample(data[source], p, field)) for p in PERSONAS])
        rows.append(["Czas partii [s] - artykul"]
                    + [paper_cell(arm_paper, "time_sec", p, False) for p in PERSONAS])
        rows.append(["Czas partii [s] - nasze"]
                    + [cell(sample(data[name], p, "time_sec"), False) for p in PERSONAS])
        won = []
        for i, p in enumerate(PERSONAS):
            times = [r["time_sec"] for r in data[name] if r["persona"] == p and r["win"]]
            ref = PAPER_WON_TIME[arm_paper][i]
            won.append(f"{st.fmean(times):.1f} ({ref:g})" if ref else f"{st.fmean(times):.1f} (-)")
        rows.append(["Czas wygranej [s] - nasze (artykul)", *won])
        rows.append(["Iteracje MCTS (mediana)"]
                    + [f"{st.median(sample(data[name], p, 'iterations')):,.0f}".replace(",", " ")
                       for p in PERSONAS])
        lines += [f"### {name}", "", *table(["metryka", *(SHORT[p] for p in PERSONAS)], rows)]

    # 3. GP vs UCB1
    lines += ["## 3. Czy GP jest lepsze od UCB1? (odpowiednik Tabeli III)", "",
              "Srednia GP / UCB1 [%], p na agregacie (550 vs 550 partii), oraz liczba map z 11,",
              "na ktorych GP jest istotnie lepsze (+) / gorsze (-) (50 vs 50 partii).", ""]
    lines += pair_table(gp, ucb, "GP", "UCB1")

    # 4. PPO vs MCTS
    lines += ["## 4. PPO wobec MCTS", ""]
    for other, label in ((ucb, "UCB1"), (gp, "GP")):
        lines += [f"### PPO vs {label}", "", *pair_table(ppo, other, "PPO", label)]
    lines += ["### Zgony i czas", "",
              "Czas na ruch = czas partii / liczba krokow. Dla MCTS to czas znalezienia",
              "rozwiazania podzielony na ruchy (drzewo szuka do wyjscia albo 300 s, potem gra);",
              "dla PPO to czysty czas decyzji sieci (bez treningu).", ""]
    rows = []
    for name, rows_ in data.items():
        per_move = {p: 1000 * st.median(r["time_sec"] / max(r["steps"], 1)
                                        for r in rows_ if r["persona"] == p) for p in PERSONAS}
        rows.append([name, *(f"{pct(st.fmean(sample(rows_, p, 'died')))} / {per_move[p]:.1f}"
                             for p in PERSONAS)])
    lines += table(["metoda", *(f"{SHORT[p]}: zgony % / ms na ruch" for p in PERSONAS)], rows)
    grouped_bars(FIGURES / "4_czas_partii.png", "Sredni czas partii (skala log)",
                 {name: [st.fmean(sample(data[name], p, "time_sec")) for p in PERSONAS]
                  for name in METHODS}, "s", log=True)
    lines += ["![czas](wykresy/4_czas_partii.png)", ""]
    training = ppo_curves(FIGURES / "5_ppo_krzywe.png")
    lines += ["Koszt treningu PPO (zapisany w `curve.csv`):", "",
              *table(["persona", "kroki [mln]", "wybrany punkt [mln]", "czas [h]"], training),
              "![ppo](wykresy/5_ppo_krzywe.png)", ""]

    bonus = data["PPO persona"]
    lines += ["### PPO z bonusem persony", "",
              "PPO dostaje za wyjscie stala premie 1, wiec oplaca mu sie wyjsc jak najszybciej,",
              "niezaleznie od persony. Wariant `--bonus persona` mnozy te premie przez metryke",
              "persony w chwili wyjscia (MK: MS, TC: TO, C: IC): wyjscie z pustymi rekami jest",
              "warte malo, wyjscie po zebraniu wszystkiego - pelna premie. Runner bez zmian.",
              "Ten sam budzet (6 mln krokow), generator i tarcza co PPO. Srednia PPO / PPO",
              "persona [%], p na agregacie, mapy z 11 z istotna roznica (+ lepiej, - gorzej).", ""]
    rows = []
    for persona in PERSONAS[1:]:
        for field in dict.fromkeys((CORE[persona], "interactive_ratio", "win", "died")):
            p, better, worse = compare(bonus, ppo, persona, field)
            rows.append([f"{SHORT[persona]} - {METRICS[field]}",
                         f"{pct(st.fmean(sample(ppo, persona, field)))} / "
                         f"{pct(st.fmean(sample(bonus, persona, field)))}",
                         p_text(p), f"{better}+ / {worse}-"])
    lines += table(["persona - metryka", "PPO / PPO persona", "p", "mapy"], rows)
    tradeoff(FIGURES / "9_ppo_bonus_persony.png", data)
    training = ppo_curves(FIGURES / "5b_ppo_persona_krzywe.png", "ppo_persona")
    lines += ["![bonus](wykresy/9_ppo_bonus_persony.png)", "",
              *table(["persona", "kroki [mln]", "wybrany punkt [mln]", "czas [h]"], training),
              "![ppo persona](wykresy/5b_ppo_persona_krzywe.png)", ""]

    # 5. persony
    lines += ["## 5. Czy persony graja inaczej? (odpowiednik Tabeli IV)", "",
              "Dla MK, TC i C: ich metryka persony wobec tej samej metryki u kazdej innej",
              "persony tej samej metody. Komorka: srednia persony / srednia drugiej [%], p,",
              "liczba map z 11, na ktorych persona jest istotnie wyzej.", ""]
    for name in ("UCB1", "GP", "PPO", "PPO persona"):
        rows = []
        for persona in PERSONAS[1:]:
            field = CORE[persona]
            row = [f"{SHORT[persona]} ({METRICS[field]})"]
            for other in PERSONAS:
                if other == persona:
                    row.append("-")
                    continue
                rows_ = data[name]
                p, better, _ = compare(rows_, rows_, persona, field, other)
                row.append(f"{pct(st.fmean(sample(rows_, persona, field)))} / "
                           f"{pct(st.fmean(sample(rows_, other, field)))}, "
                           f"p={p_text(p)}, {better}/11")
            rows.append(row)
        header = ["persona", *(f"vs {SHORT[p]}" for p in PERSONAS)]
        lines += [f"### {name}", "", *table(header, rows)]
    radar(FIGURES / "6_radar.png", {n: data[n] for n in ("UCB1", "GP", "PPO", "PPO persona")})
    lines += ["![radar](wykresy/6_radar.png)", ""]

    # 6. generalizacja
    lines += ["## 6. Generalizacja: mapy treningowe vs testowe", "",
              "Win rate i metryka persony [%] na 6 mapach treningowych / 5 testowych. Mapy nie sa",
              "rownie trudne (UCB1, ktory sie nie uczy, ma rozne wyniki w obu grupach), wiec",
              "spadek trzeba czytac wzgledem UCB1.", ""]
    test = tuple(m for m in MAPS if m not in TRAIN)
    rows = []
    for name, rows_ in data.items():
        row = [name]
        for persona in PERSONAS:
            parts = []
            for field in dict.fromkeys(("win", CORE[persona])):
                parts.append(f"{pct(st.fmean(sample(rows_, persona, field, TRAIN)))}/"
                             f"{pct(st.fmean(sample(rows_, persona, field, test)))}")
            row.append(" ; ".join(parts))
        rows.append(row)
    lines += table(["metoda", "R win", "MK win ; MS", "TC win ; TO", "C win ; IC"], rows)
    lines += ["Win rate na kazdej mapie [%] (`t` = mapa treningowa):", ""]
    for persona in PERSONAS:
        rows = [[name] + [f"{pct(st.fmean(sample(data[name], persona, 'win', {m})))}"
                          for m in MAPS] for name in data]
        lines += [f"**{persona}**", "",
                  *table(["metoda", *(m[3:] + ("t" if m in TRAIN else "") for m in MAPS)], rows)]

    # 7. budzet
    budget = load("ucb1_native_3m")
    lines += ["## 7. Czy wynik UCB1 zalezy od budzetu?", "",
              "Artykul: 2-5 mln wezlow na partie; nasz UCB1 miesci ~400 tys. iteracji w 300 s.",
              "Ten sam UCB1 przy 3 mln iteracji (port C++, `ucb1_native_3m.csv`):", ""]
    rows = [[f"{label}, {budget_label}"]
            + [pct(st.fmean(sample(rows_, p, field or CORE[p]))) for p in PERSONAS]
            for label, field in (("win", "win"), ("metryka persony", None))
            for budget_label, rows_ in (("300 s", ucb), ("3 mln iteracji", budget))]
    lines += table(["", *(SHORT[p] for p in PERSONAS)], rows)
    lines += ["Wiekszy budzet podnosi win rate UCB1, wiec luka obliczeniowa nie tlumaczy",
              "tego, ze nasz baseline wygrywa czesciej niz baseline artykulu.", ""]

    # 8. cechy map
    lines += ["## 8. Cechy map a wyniki (Pearson, n = 11 map)", "",
              *table(["mapa", *FEATURES["map01"]],
                     [[m + (" (t)" if m in TRAIN else ""),
                       *(f"{v:g}" for v in FEATURES[m].values())] for m in MAPS]),
              "Korelacja cechy mapy z win rate persony na tej mapie. Przy n = 11 istotne",
              "dopiero |r| >= 0,60 - to tendencje, nie dowod zaleznosci.", ""]
    rows = []
    for feature in FEATURES["map01"]:
        xs = [FEATURES[m][feature] for m in MAPS]
        row = [feature]
        for name in ("UCB1", "GP", "PPO"):
            for persona in PERSONAS:
                ys = [st.fmean(sample(data[name], persona, "win", {m})) for m in MAPS]
                r, p = pearson(xs, ys)
                row.append("-" if math.isnan(r) else f"{r:+.2f}{'*' if p < 0.05 else ''}")
        rows.append(row)
    lines += table(["cecha", *(f"{n} {SHORT[p]}" for n in ("UCB1", "GP", "PPO") for p in PERSONAS)],
                   rows)
    objects_per_map(FIGURES / "7_obiekty_na_mapach.png")
    gp_curves(FIGURES / "8_gp_fitness.png")
    lines += ["![obiekty](wykresy/7_obiekty_na_mapach.png)", "",
              "![gp](wykresy/8_gp_fitness.png)", ""]

    # 9. heatmapy
    lines += ["## 9. Heatmapy zachowania", "",
              "Wiersze: metody, kolumny: persony. Interaktywnie:",
              "`python -m src.minidungeons.frontend.heatmap --results data/results/<plik>.csv`.",
              ""]
    for name in MAPS:
        heatmaps(FIGURES / f"heatmapa_{name}.png", name,
                 {n: METHODS[n] for n in ("UCB1", "GP", "PPO")})
        lines += [f"![{name}](wykresy/heatmapa_{name}.png)", ""]

    lines += [
        "## 10. Zastrzezenia do opisania w pracy", "",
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
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"{OUT}\n{FIGURES} ({len(list(FIGURES.glob('*.png')))} wykresow)")


def pair_table(a: list[dict], b: list[dict], name_a: str, name_b: str) -> list[str]:
    rows = []
    for persona in PERSONAS:
        for field in list(METRICS)[:5]:
            p, better, worse = compare(a, b, persona, field)
            core = " **(persona)**" if field == CORE[persona] else ""
            rows.append([f"{SHORT[persona]} - {METRICS[field]}{core}",
                         f"{pct(st.fmean(sample(a, persona, field)))} / "
                         f"{pct(st.fmean(sample(b, persona, field)))}",
                         p_text(p), f"{better}+ / {worse}-"])
    return table(["persona - metryka", f"{name_a} / {name_b}", "p", "mapy"], rows)


if __name__ == "__main__":
    main()
