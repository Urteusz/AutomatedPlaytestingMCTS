"""Formatowanie liczb i tabel Markdown."""

from __future__ import annotations

from statistics import fmean

from minidungeons.domain.gp_fitness import CORE_COLUMN
from minidungeons.domain.personas import PERSONA_NAMES

from .dane import METRICS, PAIR_METRICS, PAPER, SHORT, compare, sample
from .statystyka import mean_ci


def pct(value: float) -> str:
    return f"{100 * value:.1f}"


def thousands(value: float) -> str:
    return f"{value:,.0f}".replace(",", " ")


def cell(values: list[float], percent: bool = True) -> str:
    mean, ci = mean_ci(values)
    return f"{pct(mean)} ± {pct(ci)}" if percent else f"{mean:.1f} ± {ci:.1f}"


def paper_cell(arm: str, field: str, persona: str, percent: bool = True) -> str:
    mean, ci = PAPER[arm][field][PERSONA_NAMES.index(persona)]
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
    for persona in PERSONA_NAMES:
        for field in PAIR_METRICS:
            p, better, worse = compare(a, b, persona, field)
            core = " **(persona)**" if field == CORE_COLUMN[persona] else ""
            rows.append([
                f"{SHORT[persona]} - {METRICS[field]}{core}",
                mean_pair(a, b, field, persona),
                p_text(p),
                f"{better}+ / {worse}-",
            ])
    return table(["persona - metryka", f"{name_a} / {name_b}", "p", "mapy"], rows)
