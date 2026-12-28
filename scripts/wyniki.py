"""Wszystkie wyniki pracy w jednym raporcie: `data/results/WYNIKI.md` + `data/results/wykresy/`.

Nic nie liczy od nowa - czyta obowiazujace CSV. Kazda sekcja raportu odpowiada na jedno
pytanie. Istotnosc jak w artykule (VI-A): dwustronny test t Welcha, p < 0,05, na agregacie
i mapa po mapie (50 prob na mape). Korelacje cech map: Pearson, jednostka obserwacji = mapa.

    python run.py raport
"""

from __future__ import annotations

from raport import czesc_a, czesc_b
from raport.dane import FIGURES

from minidungeons.infrastructure.paths import RESULTS_DIR

OUT = RESULTS_DIR / "WYNIKI.md"


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    OUT.write_text("\n".join([*czesc_a.sections(), *czesc_b.sections()]), encoding="utf-8")
    print(f"{OUT}\n{FIGURES} ({len(list(FIGURES.glob('*.png')))} wykresow)")


if __name__ == "__main__":
    main()
