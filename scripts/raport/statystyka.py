"""Testy istotnosci i korelacje bez scipy: rozklad t przez niekompletna funkcje beta."""

from __future__ import annotations

import math
from statistics import fmean, stdev, variance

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
