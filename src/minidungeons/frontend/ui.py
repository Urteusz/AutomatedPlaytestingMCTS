"""Panel boczny: przelaczniki, krokowniki, karty, dziennik i klawisze.

Kazdy klikalny element rejestruje swoj prostokat w `Hits`, wiec mysz i klawiatura
uruchamiaja te same akcje. Rysuje sie od gory; funkcje zwracaja dolna krawedz.
"""

from __future__ import annotations

from collections.abc import Callable

import pygame

from minidungeons.frontend.game_loop import (
    BG,
    CARD,
    CONTROL,
    FLOOR,
    INK,
    KEY_BG,
    LINE,
    MUTED,
    SELECTED_HINT,
    TEXT,
    TEXT_SOFT,
    font,
    keycap,
    text,
)

SIDEBAR_WIDTH = 356
PAD = 20
INNER = SIDEBAR_WIDTH - 2 * PAD
CARD_PAD = 14
FOOTER_MARGIN = 18  # odstep klawiszy od dolu okna
FOOTER_ROW = 26
FOOTER_GAP = 14  # miedzy klawiszami w jednym wierszu
KEYCAP_GAP = 6  # miedzy nasadka a opisem
LOG_ROW = 22


class Hits:
    def __init__(self) -> None:
        self.areas: list[tuple[pygame.Rect, Callable[[], None]]] = []

    def add(self, rect: pygame.Rect, action: Callable[[], None]) -> None:
        self.areas.append((rect, action))

    def click(self, pos) -> bool:
        for rect, action in self.areas:
            if rect.collidepoint(pos):
                action()
                return True
        return False


def label(surface, string: str, x: int, y: int) -> int:
    text(surface, string, (x, y), 12, MUTED)
    return y + 18


def segmented(surface, hits: Hits, rect: pygame.Rect, options: list[str], selected: int,
              pick: Callable[[int], None], hints: list[str] | None = None) -> int:
    """Przelacznik z kilku przyciskow; wybrany wypelniony jasno."""

    pygame.draw.rect(surface, CONTROL, rect, 1, border_radius=6)
    width = rect.width / len(options)
    for index, option in enumerate(options):
        cell = pygame.Rect(round(rect.left + index * width), rect.top, round(width), rect.height)
        is_selected = index == selected
        if is_selected:
            pygame.draw.rect(surface, TEXT, cell.inflate(-2, -2), border_radius=5)
        elif index:
            pygame.draw.line(surface, CONTROL, cell.topleft, (cell.left, cell.bottom - 1))
        if hints:
            _option_with_hint(surface, cell, option, hints[index], is_selected)
        else:
            style = "semibold" if is_selected else "sans"
            color = BG if is_selected else TEXT_SOFT
            text(surface, option, cell.center, 12, color, style, "center")
        hits.add(cell, lambda i=index: pick(i))
    return rect.bottom


def _option_with_hint(surface, cell: pygame.Rect, option: str, hint: str,
                      is_selected: bool) -> None:
    style = "semibold" if is_selected else "sans"
    color = BG if is_selected else TEXT_SOFT
    option_width = font(13, style).size(option)[0]
    hint_width = font(10, "mono").size(hint)[0]
    left = cell.centerx - (option_width + 6 + hint_width) // 2
    text(surface, option, (left, cell.centery), 13, color, style, "midleft")
    hint_color = SELECTED_HINT if is_selected else MUTED
    text(surface, hint, (left + option_width + 6, cell.centery + 1), 10, hint_color, "mono",
         "midleft")


def picker_row(surface, hits: Hits, x: int, y: int, name: str, options: list[str],
               selected: int, pick: Callable[[int], None], key: str) -> int:
    text(surface, name, (x, y + 16), 12, MUTED, anchor="midleft")
    segmented(surface, hits, pygame.Rect(x + 72, y, INNER - 72 - 34, 32), options, selected, pick)
    keycap(surface, (x + INNER - 28, y + 7), key)
    return y + 32


def _chevron(surface, center, direction: int) -> None:
    x, y = center
    points = [(x + 2 * direction, y - 5), (x - 3 * direction, y), (x + 2 * direction, y + 5)]
    pygame.draw.lines(surface, TEXT, False, points, 2)


def stepper(surface, hits: Hits, rect: pygame.Rect, name: str, value: str,
            previous: Callable[[], None], following: Callable[[], None],
            value_size: int = 13) -> int:
    pygame.draw.rect(surface, CONTROL, rect, 1, border_radius=6)
    text(surface, name, (rect.left + 10, rect.centery), 12, MUTED, anchor="midleft")
    name_width = font(12).size(name)[0]
    text(surface, value, (rect.left + 18 + name_width, rect.centery), value_size, TEXT,
         "monobold", "midleft")
    buttons = (
        (60, previous, 1),
        (30, following, -1),
    )
    for offset_from_right, action, direction in buttons:
        button = pygame.Rect(rect.right - offset_from_right, rect.top + 4, 26, rect.height - 8)
        pygame.draw.rect(surface, KEY_BG, button, border_radius=4)
        _chevron(surface, button.center, direction)
        hits.add(button, action)
    return rect.bottom


def card(surface, rect: pygame.Rect, border=LINE) -> None:
    pygame.draw.rect(surface, CARD, rect, border_radius=8)
    pygame.draw.rect(surface, border, rect, 1, border_radius=8)


def bar(surface, rect: pygame.Rect, fraction: float, color=TEXT) -> None:
    pygame.draw.rect(surface, LINE, rect, border_radius=2)
    if fraction > 0:
        filled = rect.copy()
        filled.width = max(2, round(rect.width * min(fraction, 1.0)))
        pygame.draw.rect(surface, color, filled, border_radius=2)


def log_list(surface, x: int, y: int, entries: list, limit: int, empty: str,
             dim_first: bool = False) -> int:
    """Dziennik: numer tury, opis, zmiana HP. Najnowsze na gorze."""

    if not entries:
        return wrapped(surface, empty, x, y, INNER, 13, MUTED)
    for index, (turn, description, delta, color) in enumerate(entries[:limit]):
        dim = dim_first and index == 0
        text(surface, str(turn), (x + 24, y), 11, MUTED, "mono", "topright")
        text(surface, description, (x + 34, y - 1), 13, MUTED if dim else TEXT)
        if delta:
            text(surface, delta, (x + INNER, y), 12, MUTED if dim else color, "mono", "topright")
        y += LOG_ROW
    return y


def wrapped(surface, string: str, x: int, y: int, width: int, size: int, color,
            style: str = "sans") -> int:
    line = ""
    for word in string.split():
        candidate = f"{line} {word}".strip()
        if font(size, style).size(candidate)[0] > width and line:
            text(surface, line, (x, y), size, color, style)
            y += size + 6
            line = word
        else:
            line = candidate
    if line:
        text(surface, line, (x, y), size, color, style)
        y += size + 6
    return y


def _footer_item_width(key: str, name: str) -> int:
    keycap_width = font(11, "mono").size(key)[0] + 12
    return keycap_width + KEYCAP_GAP + font(12).size(name)[0]


def _footer_rows(keys: list[tuple[str, str]]) -> list[list[tuple[str, str, int]]]:
    """Klawisze rozlozone na wiersze nie szersze niz panel."""

    rows = []
    row = []
    width = 0
    for key, name in keys:
        item = _footer_item_width(key, name)
        if row and width + FOOTER_GAP + item > INNER:
            rows.append(row)
            row = []
            width = 0
        width += (FOOTER_GAP if row else 0) + item
        row.append((key, name, item))
    if row:
        rows.append(row)
    return rows


def footer(surface, x: int, bottom: int, keys: list[tuple[str, str]]) -> None:
    """Klawisze przyklejone do dolu panelu, zawijane do szerokosci."""

    rows = _footer_rows(keys)
    y = bottom - len(rows) * FOOTER_ROW
    for row in rows:
        left = x
        for key, name, item in row:
            width = keycap(surface, (left, y), key)
            text(surface, name, (left + width + KEYCAP_GAP, y + 9), 12, MUTED, anchor="midleft")
            left += item + FOOTER_GAP
        y += FOOTER_ROW


def message_card(surface, rect: pygame.Rect, title: str, body: str, border=LINE,
                 light: bool = False) -> None:
    """Stan pusty, wczytywanie albo blad - na srodku planszy, z nastepnym krokiem."""

    if light:
        pygame.draw.rect(surface, FLOOR, rect, border_radius=6)
        title_color = INK
        body_color = INK
    else:
        pygame.draw.rect(surface, BG, rect, border_radius=6)
        pygame.draw.rect(surface, border, rect, 1, border_radius=6)
        title_color = TEXT
        body_color = TEXT_SOFT
    title_rect = text(surface, title, (rect.left + 18, rect.top + 16), 15, title_color, "semibold")
    wrapped(surface, body, rect.left + 18, title_rect.bottom + 8, rect.width - 36, 13, body_color)
