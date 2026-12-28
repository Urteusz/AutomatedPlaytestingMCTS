"""Dowody liczbowe dla rozdzialu o grze: mapy, MD2 Fig. 1, warianty regul, zalozenia, generator.

Kazda sekcja odpowiada na pytanie "na czym opiera sie ta decyzja rekonstrukcji":

1. mapy: zestawienie 11 poziomow i miary ukladu z artykulu MCTS (sciany, waskie gardla,
   slepe zaulki, pola otwarte, najkrotsza droga);
2. sciany kontra ilustracje: siatka na obrazach map z PDF artykulu MCTS (str. 6);
3. MD2 Fig. 1 (`map02`): liczby z MD2 §3 i prawy panel po trzech ruchach w kazdym wariancie
   regul z `run.py wrazliwosc`;
4. odtworzenie zapisanych partii: determinizm i czestosc sytuacji, ktorych dotycza
   zalozenia (zajety portal, pulapka na minotaurze, jednoczesne obrazenia...);
5. generator `genN` wobec map treningowych.

    python run.py analiza-gry
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import re
import sys
from collections import Counter, deque
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from wrazliwosc import VARIANTS, report, rules_path, write_variant_rules  # noqa: E402

from minidungeons.domain.engine import Action, MiniDungeon  # noqa: E402
from minidungeons.domain.mapgen import COUNTS, OPEN_RATIO, generate  # noqa: E402
from minidungeons.domain.splits import BENCHMARK_MAPS, TRAIN_MAPS  # noqa: E402
from minidungeons.infrastructure.paths import MD2_BENCHMARK_DIR, RESULTS_DIR  # noqa: E402

ARTICLE_PDF = ROOT / "docs" / "reference" / "articles" / "1802.06881v1_MCTS.pdf"
OUT = RESULTS_DIR / "analiza_gry.md"
FIGURE = ROOT / "docs" / "inzynierka" / "rysunki" / "poziomy_generatora.png"
FIGURE_MAPS = [f"gen{50_000 + index}" for index in range(6)]  # pierwsze mapy testowe generatora
STEPS4 = ((-1, 0), (0, 1), (1, 0), (0, -1))
STEPS8 = (*STEPS4, (-1, -1), (-1, 1), (1, -1), (1, 1))
SYMBOLS = {"g": "goblin", "w": "czarodziej", "b": "blob", "o": "ogr", "M": "minotaur",
           "r": "skarb", "p": "mikstura", "^": "pulapka", "P": "portal"}
# MD2 Fig. 1, prawy panel: bohater po trzech ruchach N stoi na (15, 1); id -> pole (None = zginal)
FIG1_PANEL = {0: (4, 1), 1: (1, 3), 2: (1, 7), 3: (2, 4), 4: (4, 7), 5: (4, 5), 6: (14, 1),
              7: (12, 4), 8: (13, 7), 9: None, 10: (18, 6)}
REPLAYS = {
    "UCB1 (Python, 300 s)": ("ucb1_bfs_paths.jsonl", "ucb1_bfs.csv"),
    "GP (nasza tree policy)": ("ours_bfs_fix_paths.jsonl", "ours_bfs_fix.csv"),
    "PPO, mapy benchmarku": ("rl_eval/ppo_genval_s0_test_bench_paths.jsonl",
                             "rl_eval/ppo_genval_s0_test_bench.csv"),
    "PPO, mapy generatora": ("rl_eval/ppo_genval_s0_test_gen_paths.jsonl",
                             "rl_eval/ppo_genval_s0_test_gen.csv"),
}


def load(name: str, rules: Path | None = None) -> MiniDungeon:
    path = name if name.startswith("gen") else MD2_BENCHMARK_DIR / f"{name}.txt"
    return MiniDungeon(path, rules_path=rules)


def table(header: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return [*out, ""]


def pct(part: float, whole: float) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "-"


# --- 1. uklad map ---

def layout(rows: list[str]) -> dict:
    height, width = len(rows), len(rows[0])
    floor = {(r, c) for r in range(height) for c in range(width) if rows[r][c] != "#"}

    def degree(cell, steps):
        return sum((cell[0] + dr, cell[1] + dc) in floor for dr, dc in steps)

    start = next(cell for cell in floor if rows[cell[0]][cell[1]] == "E")
    goal = next(cell for cell in floor if rows[cell[0]][cell[1]] == "X")
    dist = {start: 0}
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        for dr, dc in STEPS4:
            nxt = (cell[0] + dr, cell[1] + dc)
            if nxt in floor and nxt not in dist:
                dist[nxt] = dist[cell] + 1
                queue.append(nxt)
    symbols = Counter("".join(rows))
    return {
        "size": f"{width} x {height}",
        "floor": len(floor),
        "walls": height * width - len(floor),
        "path": dist.get(goal),
        "choke": sum(degree(cell, STEPS4) == 2 for cell in floor),
        "dead": sum(degree(cell, STEPS4) == 1 for cell in floor),
        "open": sum(degree(cell, STEPS8) == 8 for cell in floor),
        "connected": len(dist) == len(floor),
        **{name: symbols.get(symbol, 0) for symbol, name in SYMBOLS.items()},
    }


def map_rows(name: str) -> list[str]:
    return [line.rstrip() for line in (MD2_BENCHMARK_DIR / f"{name}.txt").read_text().splitlines()
            if line.strip()]


def section_maps() -> list[str]:
    stats = {name: layout(map_rows(name)) for name in BENCHMARK_MAPS}
    out = ["## 1. Poziomy gry", "",
           "Wymiary: szerokosc x wysokosc z zewnetrznymi scianami. Droga: najkrotsza sciezka "
           "wejscie-wyjscie bez portali i bez przeciwnikow. Waskie gardlo: pole podlogi z dwoma "
           "sasiadami w 4 kierunkach; slepy zaulek: z jednym; pole otwarte: wszystkie 8 sasiadow "
           "to podloga (miary z art. MCTS, sekcja VI).", ""]
    header = ["Mapa", "Wymiary", "Pola", "Sciany", "Droga", "Waskie gardla", "Slepe zaulki",
              "Pola otwarte", "Goblin", "Czarodziej", "Blob", "Ogr", "Minotaur", "Skarb",
              "Mikstura", "Pulapka", "Portal"]
    keys = ["size", "floor", "walls", "path", "choke", "dead", "open", "goblin", "czarodziej",
            "blob", "ogr", "minotaur", "skarb", "mikstura", "pulapka", "portal"]
    out += table(header, [[name[3:]] + [stats[name][k] for k in keys] for name in BENCHMARK_MAPS])
    numeric = keys[1:]
    out += ["Zakresy (min-max, srednia):", ""]
    out += table(["Miara", "min", "max", "srednia"], [
        [k, min(stats[n][k] for n in BENCHMARK_MAPS), max(stats[n][k] for n in BENCHMARK_MAPS),
         f"{mean(stats[n][k] for n in BENCHMARK_MAPS):.1f}"] for k in numeric])
    out.append(f"Wszystkie mapy spojne (kazde pole podlogi osiagalne z wejscia): "
               f"{all(stats[n]['connected'] for n in BENCHMARK_MAPS)}.")
    return [*out, ""]


# --- 2. sciany kontra ilustracje ---

def article_images() -> list:
    from pypdf import PdfReader

    images = list(PdfReader(ARTICLE_PDF).pages[5].images)
    return [image.image.convert("L") for image in
            sorted(images, key=lambda image: int(re.findall(r"\d+", image.name)[0]))]


def classify(image, rows: list[str]) -> list[tuple[str, str, float]]:
    height, width = len(rows), len(rows[0])
    pixels = image.load()
    dark = [(x, y) for y in range(image.height) for x in range(image.width) if pixels[x, y] < 235]
    left, right = min(x for x, _ in dark), max(x for x, _ in dark) + 1
    top, bottom = min(y for _, y in dark), max(y for _, y in dark) + 1
    tile_w, tile_h = (right - left) / width, (bottom - top) / height
    result = []
    for r in range(height):
        for c in range(width):
            x0, y0 = left + c * tile_w, top + r * tile_h
            inset_x, inset_y = 0.28 * tile_w, 0.28 * tile_h
            box = image.crop((int(x0 + inset_x), int(y0 + inset_y),
                              int(x0 + tile_w - inset_x), int(y0 + tile_h - inset_y)))
            values = list(box.getdata())
            brightness = sum(values) / len(values)
            result.append((rows[r][c], "#" if brightness < 120 else ".", brightness))
    return result


def section_walls() -> list[str]:
    out = ["## 2. Uklad scian wobec ilustracji z artykulu MCTS", "",
           "Obrazy map z PDF (str. 6, oryginalna rozdzielczosc), siatka wg obrysu mapy, kafel "
           "klasyfikowany jako sciana, gdy srednia jasnosc srodka < 120 (kamien ok. 50-119, "
           "podloga ok. 150-220). Pola z obiektem lub postacia sa ciemniejsze przez grafike, "
           "wiec nie sa porownywane; osobno liczone sa pola tuz nad postacia, bo wysoka grafika "
           "(ogr, bohater) zachodzi na kafel powyzej.", ""]
    rows_out = []
    totals = Counter()
    for name, image in zip(BENCHMARK_MAPS, article_images(), strict=True):
        rows = map_rows(name)
        width = len(rows[0])
        cells = classify(image, rows)
        compared = overlapped = errors = errors_overlapped = 0
        for index, (ours, seen, _) in enumerate(cells):
            if ours not in "#.":
                continue
            r, c = divmod(index, width)
            below = rows[r + 1][c] if r + 1 < len(rows) else "#"
            covered = below not in "#."
            wrong = (ours == "#") != (seen == "#")
            compared += 1
            overlapped += covered
            errors += wrong and not covered
            errors_overlapped += wrong and covered
        totals.update(cells=len(cells), compared=compared, overlapped=overlapped, errors=errors,
                      errors_overlapped=errors_overlapped)
        rows_out.append([name[3:], len(cells), compared, errors, overlapped, errors_overlapped])
    out += table(["Mapa", "Pola", "Porownane pola bez grafiki", "Niezgodne",
                  "W tym pola nad postacia", "Niezgodne nad postacia"], rows_out)
    out.append(f"Razem: {totals['errors']} niezgodnych pol na "
               f"{totals['compared'] - totals['overlapped']} polach niezaslonietych i "
               f"{totals['errors_overlapped']} na {totals['overlapped']} polach, na ktore "
               f"zachodzi grafika postaci z pola ponizej ({totals['cells']} pol na 11 mapach).")
    return [*out, ""]


# kolory slupkow rys. 3 artykulu MCTS (legenda na tej samej stronie)
FIG3_COLORS = {(0.75, 0.75, 0.0): "skarb", (1.0, 0.0, 0.0): "mikstura", (0.0, 0.8, 0.0): "goblin",
               (0.0, 0.67, 0.0): "czarodziej", (0.0, 0.6, 0.0): "minotaur",
               (0.0, 0.47, 0.0): "blob", (0.0, 0.33, 0.0): "ogr"}


def article_figure3() -> list[dict]:
    """Liczebnosci z wektorowego wykresu rys. 3: wysokosc segmentu / skala osi Y."""

    import pymupdf

    page = pymupdf.open(ARTICLE_PDF)[7]
    ticks = {w[4]: (w[1] + w[3]) / 2 for w in page.get_text("words")
             if w[0] < 80 and 50 < w[1] < 170 and w[4] in ("0", "30")}
    unit = (ticks["0"] - ticks["30"]) / 30
    bars: dict[float, dict] = {}
    for drawing in page.get_drawings():
        fill = tuple(round(c, 2) for c in drawing.get("fill") or ())
        for item in drawing["items"]:
            rect = item[1] if item[0] == "re" else None
            if rect is None or fill not in FIG3_COLORS or rect.y1 < 80 or rect.width > 15:
                continue  # legenda lezy nad osia
            bars.setdefault(round(rect.x0, 1), {})[FIG3_COLORS[fill]] = rect.height / unit
    return [bars[x] for x in sorted(bars)]


def section_counts() -> list[str]:
    out = ["## 2a. Liczebnosci wobec rys. 3 artykulu MCTS", "",
           "Wartosci odczytane z wektorowego wykresu w PDF (wysokosc segmentu slupka podzielona "
           "przez skale osi Y), bez odczytu na oko.", ""]
    kinds = list(FIG3_COLORS.values())
    rows_out = []
    worst = 0.0
    agree = 0
    for name, bar in zip(BENCHMARK_MAPS, article_figure3(), strict=True):
        ours = layout(map_rows(name))
        read = {k: bar.get(k, 0.0) for k in kinds}
        worst = max(worst, max(abs(v - round(v)) for v in read.values()))
        same = all(round(read[k]) == ours[k] for k in kinds)
        agree += same
        rows_out.append([name[3:]] + [f"{ours[k]} / {round(read[k])}" for k in kinds]
                        + ["tak" if same else "NIE"])
    out += table(["Mapa"] + [f"{k} (nasze / rys. 3)" for k in kinds] + ["Zgodne"], rows_out)
    out.append(f"Zgodne mapy: {agree}/11; najwieksze odchylenie odczytu od liczby calkowitej: "
               f"{worst:.3f}.")
    return [*out, ""]


# --- 3. MD2 Fig. 1 ---

def javelin_targets(env: MiniDungeon) -> int:
    return sum(env.has_line_of_sight((r, c), npc.position)
               for r in range(env.height) for c in range(env.width) if env.terrain[r][c] != "#"
               for npc in env.npcs.values())


def section_figure1() -> list[str]:
    write_variant_rules()
    base = load("map02")
    floor = {(r, c) for r in range(base.height) for c in range(base.width)
             if base.terrain[r][c] != "#"}
    moves = sum((r + dr, c + dc) in floor for r, c in floor for dr, dc in STEPS4)
    out = ["## 3. Poziom z rysunku 1 w MD2 (`map02`)", "",
           "MD2 §3: 105 pol, 240 ruchow, 118 rzutow oszczepem w ukladzie poczatkowym, "
           "wspolczynnik rozgalezienia 3,41 = (240 + 118) / 105.", "",
           f"- pola dostepne: {len(floor)} (MD2: 105)",
           f"- ruchy: {moves} (MD2: 240); gdyby ruch w sciane byl dozwolony: {4 * len(floor)}",
           f"- akcja czekania dodalaby {len(floor)} akcji: wspolczynnik "
           f"{(moves + 118 + len(floor)) / len(floor):.2f} zamiast 3,41", ""]
    rows_out = []
    for variant in VARIANTS:
        env = load("map02", rules_path(variant))
        throws = javelin_targets(env)
        for _ in range(3):
            env.step(Action.move("N"))
        positions = {npc.npc_id: npc.position for npc in env.npcs.values()}
        hits = sum(positions.get(npc_id) == where for npc_id, where in FIG1_PANEL.items())
        wrong = [f"{npc_id}:{positions.get(npc_id)}!={where}"
                 for npc_id, where in FIG1_PANEL.items() if positions.get(npc_id) != where]
        rows_out.append([variant, throws, f"{(moves + throws) / len(floor):.2f}",
                         f"{hits}/{len(FIG1_PANEL)}", ", ".join(wrong) or "-"])
    out += table(["Wariant regul", "Rzuty oszczepem", "Wspolczynnik", "Panel po 3 turach",
                  "Niezgodne postacie (id: nasze!=rysunek)"], rows_out)
    return out


# --- 4. odtworzenie partii ---

EVENT_LABELS = {
    "portal_blocked": "portal zablokowany",
    "pass_stunned_minitaur": "przejscie przez ogluszonego minotaura",
    "npc_collision": "zderzenie przeciwnikow",
    "blob_merge": "laczenie blobow",
    "potion_consumed_by_blob": "blob zjada miksture",
    "treasure_consumed_by_ogre": "ogr zjada skarb",
    "wizard_spell": "czar czarodzieja",
}
HERO_HITS = ("monster_slain", "npc_damaged", "blob_power_lost", "minitaur_knockout")
WIZARD_TURN_EVENTS = ("wizard_spell", "npc_move", "npc_stay", "npc_collision", "collision")


def event_label(event: dict) -> str | None:
    """Sytuacja z zalozen rekonstrukcji, ktorej dotyczy zdarzenie."""

    kind = event["type"]
    if kind == "teleport":
        return f"teleport {'bohatera' if event.get('actor') == 'hero' else 'przeciwnika'}"
    if kind == "trap" and "actor_kind" in event:
        return ("pulapka oglusza minotaura" if event["actor_kind"] == "minitaur"
                else "pulapka rani przeciwnika")
    return EVENT_LABELS.get(kind)


def collision_labels(types: Counter) -> list[str]:
    if not (types["collision"] and types["hero_damaged"] and any(types[k] for k in HERO_HITS)):
        return []
    labels = ["zderzenie z bohaterem (obrazenia obu stron)"]
    if types["death"] and types["monster_slain"]:
        labels.append("wzajemne zabicie w zderzeniu")
    return labels


def enemy_next_to_exit(env: MiniDungeon) -> bool:
    row, column = env.hero_position
    return env.outcome == "exit" and any(
        abs(npc.position[0] - row) + abs(npc.position[1] - column) == 1
        and not (npc.kind == "minitaur" and npc.stunned_actions)
        for npc in env.npcs.values())


def replay(name: str, actions: list[str]) -> tuple[MiniDungeon, Counter, Counter]:
    """Stan po partii, liczba wystapien sytuacji i tury czarodziejow (wszystkie, bez LOS)."""

    env = load(name)
    seen: Counter = Counter()
    wizard_turns: Counter = Counter()
    wizards = {npc.npc_id for npc in env.npcs.values() if npc.kind == "wizard"}
    for token in actions:
        kind, _, arg = token.partition(":")
        _, info = env.step(Action.move(arg) if kind == "move" else Action.throw(int(arg)))
        events = info["events"]
        seen.update(label for event in events if (label := event_label(event)))
        seen.update(collision_labels(Counter(event["type"] for event in events)))
        for event in events:
            actor = event.get("actor_id", event.get("mover"))
            if actor in wizards and event["type"] in WIZARD_TURN_EVENTS:
                wizard_turns["all"] += 1
                wizard_turns["no_los"] += (event["type"] == "npc_stay"
                                           and event.get("reason") == "no_los")
        if enemy_next_to_exit(env):
            seen["wyjscie z przeciwnikiem obok (koniec przed tura przeciwnikow)"] += 1
        if env.done:
            break
    return env, seen, wizard_turns


def section_replays() -> list[str]:
    out = ["## 4. Odtworzenie zapisanych partii", "",
           "Zapisane sekwencje akcji odegrane ponownie w silniku. Zgodnosc: wygrana i liczba tur "
           "takie jak w pliku wynikow. Czestosc: odsetek partii, w ktorych sytuacja wystapila "
           "co najmniej raz, i laczna liczba wystapien.", ""]
    labels: list[str] = []
    per_source = {}
    wizard = {}
    for source, (paths_file, csv_file) in REPLAYS.items():
        paths = RESULTS_DIR / paths_file
        if not paths.exists():
            continue
        with (RESULTS_DIR / csv_file).open(encoding="utf-8") as handle:
            expected = {(row["persona"], row["map"], row["trial"]): row
                        for row in csv.DictReader(handle)}
        games = agree = 0
        wizard_turns: Counter = Counter()
        occurrences: Counter = Counter()
        games_with: Counter = Counter()
        for line in paths.open(encoding="utf-8"):
            record = json.loads(line)
            env, seen, turns = replay(record["map"], record["actions"])
            wizard_turns.update(turns)
            row = expected.get((record["persona"], record["map"], str(record["trial"])))
            games += 1
            if row is not None and int(row["win"]) == int(env.outcome == "exit") \
                    and int(row["turns"]) == env.metrics.turns_taken:
                agree += 1
            occurrences.update(seen)
            games_with.update(seen.keys())
            labels += [label for label in seen if label not in labels]
        per_source[source] = (games, agree, occurrences, games_with)
        wizard[source] = (wizard_turns["all"], wizard_turns["no_los"])
    out += table(["Agent", "Partie", "Zgodne z plikiem wynikow"],
                 [[s, g, f"{a} ({pct(a, g)})"] for s, (g, a, _, _) in per_source.items()])
    header = ["Sytuacja", *per_source]
    rows_out = [[label] + [f"{pct(w[label], g)} ({o[label]})"
                           for g, _, o, w in per_source.values()] for label in labels]
    out += table(header, rows_out)
    out += ["Czarodziej: tury, w ktorych nie widzi bohatera (tu reguly MD2 i MCTS sie roznia):", ""]
    out += table(["Agent", "Tury czarodziejow", "Bez linii wzroku"],
                 [[s, t, f"{n} ({pct(n, t)})"] for s, (t, n) in wizard.items()])
    return out


def section_sensitivity() -> list[str]:
    path = RESULTS_DIR / "wrazliwosc.csv"
    if not path.exists():
        return ["## 6. Wrazliwosc wynikow", "", "Brak `wrazliwosc.csv` (`run.py wrazliwosc`).", ""]
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        report(path)
    return ["## 6. Wrazliwosc wynikow na zalozenia (`run.py wrazliwosc`)", "",
            buffer.getvalue(), ""]


# --- 5. generator ---

def section_generator(seeds: int) -> list[str]:
    train = {name: layout(map_rows(name)) for name in TRAIN_MAPS if name in BENCHMARK_MAPS}
    generated = [layout(generate(100_000 + seed)[0]) for seed in range(seeds)]
    for rows in (generate(100_000 + seed)[0] for seed in range(min(seeds, 200))):
        assert len(rows) == 20 and all(len(line) == 10 for line in rows)
    out = ["## 5. Generator poziomow (`genN`) wobec map treningowych", "",
           f"{seeds} map z ziaren 100 000+ (zakres treningowy) wobec map treningowych "
           f"{', '.join(n[3:] for n in train)}. Zakresy liczebnosci w generatorze: "
           + ", ".join(f"{SYMBOLS[s]} {lo}-{hi}" for s, (lo, hi) in COUNTS.items())
           + f"; minotaur zawsze 1; odsetek pol otwartych {OPEN_RATIO[0]}-{OPEN_RATIO[1]}.", ""]
    keys = ["floor", "path", "choke", "dead", "open", "goblin", "czarodziej", "blob", "ogr",
            "minotaur", "skarb", "mikstura", "pulapka", "portal"]
    rows_out = []
    for k in keys:
        t = [train[n][k] for n in train]
        g = [m[k] for m in generated]
        rows_out.append([k, f"{min(t)}-{max(t)} ({mean(t):.1f})",
                         f"{min(g)}-{max(g)} ({mean(g):.1f})"])
    out += table(["Miara", "Mapy treningowe min-max (sr.)", "Generator min-max (sr.)"], rows_out)
    out.append(f"Mapy spojne: {sum(m['connected'] for m in generated)}/{seeds}; "
               f"z portalami: {pct(sum(m['portal'] > 0 for m in generated), seeds)}; "
               f"z pulapkami: {pct(sum(m['pulapka'] > 0 for m in generated), seeds)}.")
    return [*out, ""]


def figure_generator(path: Path, maps: list[str], tile: int = 40) -> None:
    """Mapy generatora obok siebie, rysowane jak w oknie gry (bez numerow wierszy i kolumn)."""

    import os

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame

    from minidungeons.frontend import game_loop

    pygame.init()
    game_loop.set_block_size(tile)
    games = [load(name) for name in maps]
    gap = tile
    label = game_loop.LABEL
    sizes = [game_loop.board_size(game) for game in games]
    width = sum(w - label for w, _ in sizes) + gap * (len(games) + 1)
    height = max(h - label for _, h in sizes) + 2 * gap
    screen = pygame.Surface((width, height))
    screen.fill(game_loop.WHITE)
    left = gap
    for game, (board_width, _) in zip(games, sizes, strict=True):
        game_loop.place(left - label, gap - label)
        game_loop._draw_terrain(screen, game, {})
        game_loop._draw_pieces(screen, game, False)
        left += board_width - label + gap
    path.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(screen, str(path))
    pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=1000, help="liczba map generatora")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--figure", type=Path, default=FIGURE,
                        help="rysunek przykladowych map generatora")
    args = parser.parse_args()
    lines = ["# Analiza gry i zalozen rekonstrukcji", "",
             "Wygenerowane przez `run.py analiza-gry`.", ""]
    for section in (section_maps, section_walls, section_counts, section_figure1,
                    section_replays):
        lines += section()
    lines += section_generator(args.seeds)
    lines += section_sensitivity()
    figure_generator(args.figure, FIGURE_MAPS)
    lines += [f"Rysunek map {', '.join(FIGURE_MAPS)}: `{args.figure.relative_to(ROOT)}`.", ""]
    text = "\n".join(lines)
    args.out.write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
