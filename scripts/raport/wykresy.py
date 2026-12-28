"""Wykresy raportu (matplotlib)."""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from minidungeons.domain.engine import WALL, MiniDungeon
from minidungeons.domain.personas import PERSONA_NAMES
from minidungeons.domain.splits import BENCHMARK_MAPS, TRAIN_MAPS
from minidungeons.infrastructure.paths import EVOLVED_POLICIES_PATH, MD2_BENCHMARK_DIR, RESULTS_DIR
from minidungeons.infrastructure.traces import load_traces, trace_path_for

from .dane import FEATURES, SHORT, sample

COLORS = {
    "Art. UCB1": "#c9c9c9",
    "UCB1": "#7f7f7f",
    "Art. GP": "#9ecae1",
    "GP": "#2171b5",
    "PPO": "#e6550d",
}
PERSONA_COLORS = {
    "runner": "#2ca02c",
    "monster_killer": "#d62728",
    "treasure_collector": "#ff7f0e",
    "completionist": "#9467bd",
}


def save(fig, path: Path, dpi: int = 150) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def grouped_bars(path: Path, title: str, arms: dict[str, list[float]], ylabel: str,
                 log: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.2))
    width = 0.8 / len(arms)
    x = np.arange(len(PERSONA_NAMES))
    for i, (name, values) in enumerate(arms.items()):
        offset = (i - (len(arms) - 1) / 2) * width
        ax.bar(x + offset, values, width, label=name, color=COLORS.get(name))
    ax.set_xticks(x, [f"{SHORT[p]}\n{p}" for p in PERSONA_NAMES])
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
        for persona in PERSONA_NAMES:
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
    with (RESULTS_DIR / "gp_generations_bfs_fix.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            runs[row["persona"]][int(row["run"])].append(float(row["best_fitness"]))
    return runs


def chosen_gp_runs() -> dict[str, int]:
    policies = json.loads(
        EVOLVED_POLICIES_PATH.read_text(encoding="utf-8")
    )
    return {
        persona: int(re.search(r"run (\d+)", note).group(1))
        for persona, note in policies["notes"].items()
    }


def gp_curves(path: Path) -> None:
    runs = gp_best_fitness()
    chosen_runs = chosen_gp_runs()
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), sharey=True)
    for ax, persona in zip(axes, PERSONA_NAMES, strict=True):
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

    Ocena okresowa: 6 map treningowych i mapy walidacyjne generatora.
    """

    utility = defaultdict(list)
    wins = defaultdict(list)
    finished_segments = 0.0
    last = 0.0
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (int(row["timesteps"]), row["map"] in TRAIN_MAPS)
            utility[key].append(float(row["utility"]))
            wins[key].append(float(row["win"]))
            # zegar zeruje sie przy --resume, wiec sumujemy odcinki
            seconds = float(row["seconds"])
            if seconds < last:
                finished_segments += last
            last = seconds
    return utility, wins, (finished_segments + last) / 3600


def ppo_curves(path: Path, variant: str) -> list[list[str]]:
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), sharex=True)
    summary = []
    for persona in PERSONA_NAMES:
        folder = RESULTS_DIR / variant / persona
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
    for col, title in enumerate(("6 map treningowych", "mapy walidacyjne generatora")):
        axes[0][col].set_title(title)
        axes[1][col].set_xlabel("kroki treningu [mln]")
        for row, label in enumerate(("srednia utility persony", "win rate")):
            axes[row][col].set_ylabel(label)
            axes[row][col].grid(alpha=0.3)
    axes[0][0].legend(fontsize=8)
    fig.suptitle(f"{variant}: krzywe uczenia, ocena okresowa na mapach treningowych "
                 "i walidacyjnych")
    save(fig, path)
    return summary


def objects_per_map(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.6))
    stacked = np.zeros(len(BENCHMARK_MAPS))
    for kind, color in (("potwory", "#d62728"), ("mikstury", "#2ca02c"), ("skarby", "#ff7f0e")):
        values = np.array([FEATURES[name][kind] for name in BENCHMARK_MAPS], dtype=float)
        ax.bar(BENCHMARK_MAPS, values, bottom=stacked, label=kind, color=color)
        stacked += values
    for i, name in enumerate(BENCHMARK_MAPS):
        if name in TRAIN_MAPS:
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
        traces = [trace for trace in load_traces(trace_path_for(RESULTS_DIR / f"{stem}.csv"))
                  if trace["map"] == map_name]
        for col, persona in enumerate(PERSONA_NAMES):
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
