"""Plansza MiniDungeons 2 w PyGame: paleta, kafle, opisy zdarzen i tryb recznej gry.

Warstwy rysujemy wprost ze stanu silnika, nie z render(), bo siatka tekstowa
gubi nakladajace sie postacie i HP. Akcje biore z legal_actions(). Okno z trzema
trybami (gra, odtwarzacz, heatmapa) sklada `frontend/app.py`; teksty interfejsu
sa w `teksty.json`, bo kod zostaje bez polskich znakow."""

from __future__ import annotations

import argparse
import json
import os
from itertools import pairwise
from pathlib import Path

import pygame

from minidungeons.domain import Action, MiniDungeon
from minidungeons.domain.engine import NPC, WALL, Coord
from minidungeons.infrastructure.paths import MD2_BENCHMARK_DIR

TEXTS = json.loads(Path(__file__).with_name("teksty.json").read_text(encoding="utf-8"))

block_size = 36
block_gap = 0
block_max_size = block_size + block_gap
LABEL = 16  # pasek z numerami kolumn i wierszy
origin = (LABEL, LABEL)
DESIGN_TILE = 36  # rozmiar kafla, dla ktorego narysowano ksztalty; inne kafle skaluja je

DEFAULT_MAP = MD2_BENCHMARK_DIR / "map02.txt"
FPS = 60
FADED_ALPHA = 115
KEYCAP_HEIGHT = 19

# grafit wokol planszy, zeby jasna plansza byla jedynym punktem skupienia;
# jeden akcent (bursztyn) wylacznie dla celu rzutu
BG = (21, 23, 26)
PANEL = (27, 30, 34)
CARD = (23, 25, 29)
LINE = (42, 46, 52)
CONTROL = (51, 56, 63)
KEY_BG = (34, 38, 43)
KEY_EDGE = (58, 63, 70)
TEXT = (232, 230, 225)
TEXT_SOFT = (201, 199, 194)
MUTED = (154, 157, 163)
FAINT = (139, 143, 150)
SELECTED_HINT = (74, 77, 82)
INK = (34, 37, 42)
WHITE = (255, 255, 255)
FLOOR = (230, 227, 220)
TILE_EDGE_SHADE = (20, 22, 26)
WALL_COLOR = (43, 47, 54)
ACCENT = (240, 162, 59)
HP_LOSS = (229, 103, 94)
HP_GAIN = (79, 180, 119)
HP_EMPTY = (47, 52, 58)
HERO = (37, 99, 235)
MONSTER = {
    "goblin": ("G", (78, 122, 34)),
    "wizard": ("W", (123, 63, 160)),
    "blob": ("B", (180, 80, 31)),
    "ogre": ("O", (107, 74, 43)),
    "minitaur": ("M", (28, 29, 33)),
}
TREASURE = (211, 155, 33)
TREASURE_LID = (226, 176, 58)
TREASURE_INK = (90, 62, 8)
POTION = (214, 69, 107)
POTION_INK = (92, 16, 34)
PORTAL = (14, 143, 163)
PORTAL_INK = (11, 95, 108)
TRAP = (106, 111, 120)
EXIT = (31, 122, 74)
JAVELIN = (122, 74, 34)
IRON = (59, 63, 70)

MOVE_KEYS = {
    pygame.K_w: "N",
    pygame.K_UP: "N",
    pygame.K_s: "S",
    pygame.K_DOWN: "S",
    pygame.K_a: "W",
    pygame.K_LEFT: "W",
    pygame.K_d: "E",
    pygame.K_RIGHT: "E",
}

# IBM Plex z katalogu fonts/ obok tego pliku, jesli ktos go tam polozy; inaczej
# systemowy Segoe UI / Consolas (Windows) albo DejaVu (Linux)
FONT_FILES = {
    "sans": ("IBMPlexSans-Regular.ttf", "segoeui.ttf", "DejaVuSans.ttf"),
    "semibold": ("IBMPlexSans-SemiBold.ttf", "seguisb.ttf", "DejaVuSans-Bold.ttf"),
    "mono": ("IBMPlexMono-Regular.ttf", "consola.ttf", "DejaVuSansMono.ttf"),
    "monobold": ("IBMPlexMono-SemiBold.ttf", "consolab.ttf", "DejaVuSansMono-Bold.ttf"),
}
FONT_DIRS = (
    Path(__file__).with_name("fonts"),
    Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
    Path("/usr/share/fonts/truetype/dejavu"),
)
_fonts: dict[tuple[int, str], pygame.font.Font] = {}


def _font_path(style: str) -> Path | None:
    for name in FONT_FILES[style]:
        for folder in FONT_DIRS:
            if (folder / name).exists():
                return folder / name
    return None


def font(size: int, style: str = "sans") -> pygame.font.Font:
    """Fonty tworzone raz, nie w kazdej klatce."""

    key = (size, style)
    if key not in _fonts:
        path = _font_path(style)
        if path:
            _fonts[key] = pygame.font.Font(path, size)
        else:
            _fonts[key] = pygame.font.Font(None, round(size * 1.35))
    return _fonts[key]


def text(surface, string: str, pos, size: int = 13, color=TEXT, style: str = "sans",
         anchor: str = "topleft") -> pygame.Rect:
    image = font(size, style).render(string, True, color)
    rect = image.get_rect(**{anchor: pos})
    surface.blit(image, rect)
    return rect


def set_block_size(size: int) -> None:
    """Ustawia rozmiar kafla dla calego modulu (opcja --tile-size)."""

    global block_size, block_max_size
    block_size = size
    block_max_size = size + block_gap


def board_size(game: MiniDungeon) -> tuple[int, int]:
    """Plansza razem z paskami numerow kolumn i wierszy."""

    return LABEL + game.width * block_max_size, LABEL + game.height * block_max_size


def place(left: int, top: int) -> None:
    """Lewy gorny rog planszy (z numerami) na ekranie."""

    global origin
    origin = (left + LABEL, top + LABEL)


def cell_rect(cell: Coord) -> pygame.Rect:
    row, column = cell
    return pygame.Rect(origin[0] + column * block_max_size, origin[1] + row * block_max_size,
                       block_size, block_size)


def cell_center(cell: Coord) -> tuple[int, int]:
    return cell_rect(cell).center


def cell_at(pos, game: MiniDungeon) -> Coord | None:
    """Piksel okna na (wiersz, kolumna), None poza plansza."""

    column = (pos[0] - origin[0]) // block_max_size
    row = (pos[1] - origin[1]) // block_max_size
    right_of_origin = pos[0] >= origin[0] and pos[1] >= origin[1]
    inside = 0 <= row < game.height and 0 <= column < game.width
    if right_of_origin and inside:
        return row, column
    return None


def check_npc(pos, game: MiniDungeon) -> NPC | None:
    """NPC pod kursorem. Dwa NPC nigdy nie stoja na jednym kaflu."""

    cell = cell_at(pos, game)
    return next((npc for npc in game.npcs.values() if npc.position == cell), None)


def throw_targets(game: MiniDungeon) -> dict[Coord, Action]:
    """Pozycja na legalny rzut, wprost z legal_actions()."""

    targets: dict[Coord, Action] = {}
    for action in game.legal_actions():
        if action.kind == "throw":
            npc = game.npcs.get(action.target_id)
            if npc is not None:
                targets[npc.position] = action
    return targets


def portal_numbers(game: MiniDungeon) -> dict[Coord, int]:
    """Numer pary dla kazdego portalu - zamiast linii przez cala mape."""

    numbers: dict[Coord, int] = {}
    for source, destination in sorted(game.portal_links.items()):
        if source not in numbers:
            number = len(numbers) // 2 + 1
            numbers[source] = number
            numbers[destination] = number
    return numbers


# --- dziennik zdarzen ---

def _who(source: str) -> str:
    kind = str(source).split(":")[-1]
    if kind == "wizard_spell":
        return TEXTS["events"]["spell"]
    if kind == "trap":
        return TEXTS["events"]["trap_hit"]
    return TEXTS["names"].get(kind, kind)


def describe_event(event: dict) -> tuple[str, str, tuple[int, int, int] | None] | None:
    """(opis, zmiana HP, kolor zmiany) dla wpisu dziennika; None dla zdarzen, ktore
    powiela inne (kolizja przed obrazeniami, czar przed obrazeniami) albo ruchow NPC."""

    events = TEXTS["events"]
    kind = event.get("type")
    by_hero = event.get("actor") == "hero"
    if kind == "hero_damaged":
        description = events["hero_damaged"].format(who=_who(event["source"]))
        return description, f"-{event['amount']} HP", HP_LOSS
    if kind == "potion":
        return events["potion"], f"+{event['healed']} HP", HP_GAIN
    if kind == "trap" and not by_hero:
        return events["trap_npc"], "", None
    if kind == "teleport":
        return events["teleport" if by_hero else "teleport_npc"], "", None
    if kind == "monster_slain":
        return events["monster_slain"].format(who=_who(event["target_kind"])), "", None
    if kind == "minitaur_knockout":
        return events["minitaur_knockout"].format(n=event["stunned_actions"]), "", None
    if kind in ("blob_power_lost", "blob_merge"):
        return events[kind].format(n=event["power"]), "", None
    if kind in ("treasure", "portal_blocked", "javelin_throw", "javelin_pickup", "death", "exit"):
        return events[kind], "", None
    return None


def log_entry(event: dict, turn: int, previous: tuple | None) -> tuple | None:
    """(tura, opis, zmiana HP, kolor) albo None, gdy zdarzenie nie ma opisu
    lub powtarza poprzedni wpis tej samej tury."""

    described = describe_event(event)
    if described is None:
        return None
    if previous is not None and previous[:2] == (turn, described[0]):
        return None
    return (turn, *described)


# --- ksztalty ---

def blend(color, other, amount: float) -> tuple[int, int, int]:
    return tuple(round(a + (b - a) * amount) for a, b in zip(color, other, strict=True))


def dashed_line(surface, color, start, end, width: int = 2, dash: int = 5, gap: int = 4) -> None:
    (x1, y1), (x2, y2) = start, end
    length = max(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5, 1)
    dx = (x2 - x1) / length
    dy = (y2 - y1) / length
    position = 0.0
    while position < length:
        stop = min(position + dash, length)
        pygame.draw.line(surface, color, (x1 + dx * position, y1 + dy * position),
                         (x1 + dx * stop, y1 + dy * stop), width)
        position = stop + gap


def dashed_rect(surface, color, rect: pygame.Rect, width: int = 2) -> None:
    corners = (rect.topleft, rect.topright, rect.bottomright, rect.bottomleft, rect.topleft)
    for start, end in pairwise(corners):
        dashed_line(surface, color, start, end, width, 4, 3)


def _px(value: float) -> int:
    """Wymiar z rysunku dla DESIGN_TILE przeskalowany do biezacego kafla."""

    return max(1, round(value * block_size / DESIGN_TILE))


def draw_treasure(surface, rect: pygame.Rect) -> None:
    body = pygame.Rect(0, 0, _px(18), _px(10))
    body.midtop = (rect.centerx, rect.centery - _px(1))
    lid = pygame.Rect(body.left, body.top - _px(6), body.width, _px(7))
    lid_radius = _px(5)
    pygame.draw.rect(surface, TREASURE_LID, lid, border_top_left_radius=lid_radius,
                     border_top_right_radius=lid_radius)
    pygame.draw.rect(surface, TREASURE_INK, lid, 2, border_top_left_radius=lid_radius,
                     border_top_right_radius=lid_radius)
    pygame.draw.rect(surface, TREASURE, body)
    pygame.draw.rect(surface, TREASURE_INK, body, 2)
    lock = pygame.Rect(rect.centerx - _px(2), body.top, _px(4), _px(5))
    pygame.draw.rect(surface, TREASURE_INK, lock)


def draw_potion(surface, rect: pygame.Rect) -> None:
    center = (rect.centerx, rect.centery + _px(3))
    neck = pygame.Rect(0, 0, _px(6), _px(8))
    neck.midbottom = (rect.centerx, center[1] - _px(5))
    pygame.draw.rect(surface, POTION, neck)
    pygame.draw.rect(surface, POTION_INK, neck, 2)
    pygame.draw.circle(surface, POTION, center, _px(8))
    pygame.draw.circle(surface, POTION_INK, center, _px(8), 2)
    pygame.draw.line(surface, POTION_INK, (neck.left - _px(2), neck.top),
                     (neck.right + _px(1), neck.top), 2)


def draw_portal(surface, rect: pygame.Rect, number: int | None) -> None:
    pygame.draw.circle(surface, PORTAL, rect.center, _px(11), _px(3))
    pygame.draw.circle(surface, PORTAL, rect.center, _px(5), 2)
    if number is not None and block_size >= 20:
        text(surface, str(number), (rect.right - 2, rect.bottom), 11, PORTAL_INK, "monobold",
             "bottomright")


def draw_trap(surface, rect: pygame.Rect) -> None:
    base = rect.centery + _px(9)
    spikes = (
        (-_px(7), _px(12)),
        (0, _px(15)),
        (_px(7), _px(12)),
    )
    for offset, height in spikes:
        x = rect.centerx + offset
        points = [(x - _px(5), base), (x, base - height), (x + _px(5), base)]
        pygame.draw.polygon(surface, TRAP, points)
        pygame.draw.polygon(surface, WALL_COLOR, points, 1)
    pygame.draw.line(surface, WALL_COLOR, (rect.centerx - _px(13), base),
                     (rect.centerx + _px(13), base), 2)


def draw_exit(surface, rect: pygame.Rect) -> None:
    box = rect.inflate(-_px(8), -_px(8))
    pygame.draw.rect(surface, EXIT, box, border_radius=_px(4))
    door = box.inflate(-_px(12), -_px(8))
    pygame.draw.lines(surface, WHITE, False,
                      [door.bottomleft, door.topleft, door.topright, door.bottomright], 2)
    x, y = box.center
    pygame.draw.line(surface, WHITE, (x, y + _px(5)), (x, y - _px(4)), 2)
    pygame.draw.lines(surface, WHITE, False, [(x - _px(4), y), (x, y - _px(4)), (x + _px(4), y)], 2)


def draw_entrance(surface, rect: pygame.Rect) -> None:
    dashed_rect(surface, TRAP, rect.inflate(-_px(8), -_px(8)))
    pygame.draw.circle(surface, TRAP, rect.center, _px(3))


def draw_javelin(surface, rect: pygame.Rect) -> None:
    tip_x = rect.right - _px(7)
    tip_y = rect.top + _px(7)
    pygame.draw.line(surface, JAVELIN, (rect.left + _px(8), rect.bottom - _px(8)), (tip_x, tip_y),
                     _px(3))
    head = [(tip_x + _px(3), tip_y - _px(3)), (tip_x - _px(5), tip_y), (tip_x, tip_y + _px(5))]
    pygame.draw.polygon(surface, IRON, head)


OBJECT_DRAWERS = {
    "treasure": draw_treasure,
    "potion": draw_potion,
    "trap": draw_trap,
    "exit": draw_exit,
}


def _pip_count(npc: NPC) -> int:
    """Kropki pod litera: HP ogra albo moc bloba, inni maja jedna (niewidoczna)."""

    if npc.kind == "ogre":
        count = npc.hp
    elif npc.kind == "blob":
        count = npc.power
    else:
        count = 1
    return count or 1


def draw_npc(surface, npc: NPC) -> None:
    glyph, color = MONSTER[npc.kind]
    rect = cell_rect(npc.position).inflate(-_px(8), -_px(8))
    pygame.draw.rect(surface, color, rect, border_radius=_px(6))
    if npc.kind == "minitaur":
        pygame.draw.rect(surface, TEXT_SOFT, rect, 2, border_radius=_px(6))
    pips = _pip_count(npc)
    letter_y = rect.centery - (_px(3) if pips > 1 else 0)
    if block_size >= 16:
        text(surface, glyph, (rect.centerx, letter_y), max(10, _px(15)), WHITE, "monobold",
             "center")
    if pips > 1:
        width = pips * _px(4) + (pips - 1) * _px(2)
        for index in range(pips):
            x = rect.centerx - width // 2 + index * _px(6) + _px(2)
            pygame.draw.circle(surface, WHITE, (x, rect.bottom - _px(6)), _px(2))
    if npc.stunned_actions > 0:
        badge = (rect.right, rect.top)
        pygame.draw.circle(surface, BG, badge, _px(8))
        pygame.draw.circle(surface, WHITE, badge, _px(7))
        text(surface, str(npc.stunned_actions), badge, max(8, _px(10)), BG, "monobold", "center")


def draw_hero(surface, game: MiniDungeon) -> None:
    center = cell_center(game.hero_position)
    pygame.draw.circle(surface, BG, center, _px(14))
    pygame.draw.circle(surface, WHITE, center, _px(12))
    pygame.draw.circle(surface, HERO, center, _px(9))


# --- plansza ---

def draw_board(screen, game: MiniDungeon, *, tint: dict[Coord, tuple] | None = None,
               trail: list[Coord] | tuple = (), targets=(), active: Coord | None = None,
               faded: bool = False, highlight: Coord | None = None,
               aim_key: str = TEXTS["click"]) -> None:
    """Cala plansza: numery, teren (z opcjonalna warstwa cieplna), slad, obiekty, postacie,
    cele rzutu. `faded` przyciemnia obiekty i postacie, gdy glowna informacja jest kolor."""

    _draw_coordinates(screen, game)
    _draw_terrain(screen, game, tint or {})
    if trail:
        _draw_trail(screen, game, trail)
    _draw_pieces(screen, game, faded)
    if highlight is not None:
        pygame.draw.rect(screen, BG, cell_rect(highlight), 2)
    _draw_targets(screen, targets, active)
    if active is not None:
        _draw_aim(screen, game, active, aim_key)


def _draw_coordinates(screen, game: MiniDungeon) -> None:
    for column in range(game.width):
        position = (cell_rect((0, column)).centerx, origin[1] - LABEL // 2)
        text(screen, str(column), position, 10, FAINT, "mono", "center")
    for row in range(game.height):
        position = (origin[0] - 3, cell_rect((row, 0)).centery)
        text(screen, str(row), position, 10, FAINT, "mono", "midright")


def _draw_terrain(screen, game: MiniDungeon, tint: dict[Coord, tuple]) -> None:
    for row in range(game.height):
        for column in range(game.width):
            rect = cell_rect((row, column))
            if game.terrain[row][column] == WALL:
                pygame.draw.rect(screen, WALL_COLOR, rect)
                continue
            color = tint.get((row, column), FLOOR)
            pygame.draw.rect(screen, color, rect)
            edge = blend(color, TILE_EDGE_SHADE, 0.10)
            pygame.draw.line(screen, edge, rect.topright, rect.bottomright)
            pygame.draw.line(screen, edge, rect.bottomleft, rect.bottomright)


def _draw_trail(screen, game: MiniDungeon, trail) -> None:
    """Kropki na odwiedzonych kaflach, tym wyrazniejsze, im pozniej bohater tam byl."""

    overlay = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
    last_visit = {cell: index for index, cell in enumerate(trail)}
    newest = max(len(trail) - 1, 1)
    for cell, index in last_visit.items():
        if cell != game.hero_position:
            alpha = round(255 * (0.2 + 0.6 * index / newest))
            pygame.draw.circle(overlay, (*HERO, alpha), cell_center(cell), _px(4))
    screen.blit(overlay, (0, 0))


def _draw_pieces(screen, game: MiniDungeon, faded: bool) -> None:
    layer = pygame.Surface(screen.get_size(), pygame.SRCALPHA) if faded else screen
    occupied = {npc.position for npc in game.npcs.values()} | {game.hero_position}
    entrance_visible = game.entrance not in occupied and game.entrance not in game.objects
    if entrance_visible:
        draw_entrance(layer, cell_rect(game.entrance))
    _draw_objects(layer, game)
    if game.javelin_position is not None and game.javelin_position not in occupied:
        draw_javelin(layer, cell_rect(game.javelin_position))
    for npc in sorted(game.npcs.values(), key=lambda value: value.initial_order):
        draw_npc(layer, npc)
    draw_hero(layer, game)
    if faded:
        layer.set_alpha(FADED_ALPHA)
        screen.blit(layer, (0, 0))


def _draw_objects(surface, game: MiniDungeon) -> None:
    numbers = portal_numbers(game)
    for cell, kind in game.objects.items():
        rect = cell_rect(cell)
        if kind == "portal":
            draw_portal(surface, rect, numbers.get(cell))
        elif kind in OBJECT_DRAWERS:
            OBJECT_DRAWERS[kind](surface, rect)


def _draw_targets(screen, targets, active: Coord | None) -> None:
    for cell in targets:
        rect = cell_rect(cell).inflate(-2, -2)
        if cell == active:
            pygame.draw.rect(screen, ACCENT, rect, 2, border_radius=4)
        else:
            dashed_rect(screen, ACCENT, rect)


def _draw_aim(screen, game: MiniDungeon, target: Coord, key_label: str) -> None:
    hero_row, hero_column = game.hero_position
    target_row, target_column = target
    adjacent = max(abs(hero_row - target_row), abs(hero_column - target_column)) <= 1
    if not adjacent:  # przy sasiednim kaflu linia tylko zaslania
        dashed_line(screen, ACCENT, cell_center(game.hero_position), cell_center(target))
    npc = next(npc for npc in game.npcs.values() if npc.position == target)
    if npc.kind == "minitaur":
        label = TEXTS["aim_minitaur"]
    else:
        label = TEXTS["aim"].format(name=TEXTS["names"][npc.kind], hp=npc.hp or 1)
    _tooltip(screen, label, cell_rect(target), key_label)


def _tooltip(screen, label: str, target: pygame.Rect, key_label: str) -> None:
    label_width = font(12).size(label)[0]
    key_width = font(10, "mono").size(key_label)[0]
    box = pygame.Rect(0, 0, 10 + label_width + 8 + key_width + 10 + 10, 28)
    box.midtop = (target.centerx, target.bottom + 6)
    box.clamp_ip(screen.get_rect())
    pygame.draw.rect(screen, BG, box, border_radius=6)
    pygame.draw.rect(screen, ACCENT, box, 1, border_radius=6)
    text(screen, label, (box.left + 10, box.centery), 12, TEXT, anchor="midleft")
    keycap(screen, (box.right - 10 - key_width - 10, box.centery - 9), key_label)


def keycap(surface, pos, label: str) -> int:
    """Klawisz w stylu nasadki; zwraca szerokosc."""

    width = font(11, "mono").size(label)[0] + 12
    rect = pygame.Rect(pos[0], pos[1], width, KEYCAP_HEIGHT)
    pygame.draw.rect(surface, KEY_BG, rect, border_radius=4)
    pygame.draw.rect(surface, KEY_EDGE, rect, 1, border_radius=4)
    pygame.draw.line(surface, KEY_EDGE, (rect.left + 3, rect.bottom),
                     (rect.right - 4, rect.bottom), 1)
    text(surface, label, rect.center, 11, TEXT, "mono", "center")
    return width


def main(argv: list[str] | None = None) -> None:
    """Punkt wejscia minidungeons-play: okno w trybie gry."""

    args = build_parser().parse_args(argv)
    if not args.map.exists():
        raise SystemExit(f"Nie znaleziono mapy: {args.map}")
    if args.tile_size:
        set_block_size(args.tile_size)
    from minidungeons.frontend.app import run_app

    run_app("play", map_path=args.map, rules=args.rules, portal_pairs=args.portal_pairs,
            fps=args.fps)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reczna rozgrywka w MiniDungeons 2.")
    parser.add_argument("--map", type=Path, default=DEFAULT_MAP)
    parser.add_argument("--rules", type=Path, default=None, help="alternatywny plik regul")
    parser.add_argument("--portal-pairs", type=Path, default=None, help="metadane portali")
    parser.add_argument("--tile-size", type=int, default=None, help="rozmiar kafla w px")
    parser.add_argument("--fps", type=int, default=FPS)
    return parser


if __name__ == "__main__":
    main()
