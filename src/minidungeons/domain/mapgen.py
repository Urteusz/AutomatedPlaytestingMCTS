"""Generator map w stylu MD2 do treningu PPO i ewolucji GP bez map benchmarku.

Mapa `genN` (N = ziarno) to dla obu metod zwykla nazwa mapy: `engine.read_map` i port
C++ buduja ja z `generate(N)` tak samo jak mape z pliku.

Pokoje z rekurencyjnego podzialu (sciany z przejsciami, jak w map01), potem
pojedyncze sciany dosypywane do docelowej gestosci tylko wtedy, gdy teren zostaje
spojny. Wymiary, odsetek otwartych pol i liczby obiektow z zakresow 6 map
treningowych (1, 2, 3, 4, 7, 10) - nic z map testowych; wyjscie co najmniej w polowie
najdluzszego dystansu od wejscia; zaden potwor na 8 polach wokol wejscia (jak na wszystkich
11 mapach artykulu).
"""

from __future__ import annotations

import random
from collections import deque

Cell = tuple[int, int]
Grid = list[list[str]]
HEIGHT, WIDTH = 20, 10
OPEN_RATIO = (0.35, 0.58)
MONSTERS = set("Mgwbo")
# symbol: (min, max) liczby na mapie
COUNTS = {
    "g": (1, 7),
    "w": (1, 6),
    "b": (1, 3),
    "o": (0, 2),
    "p": (2, 8),
    "r": (2, 8),
    "^": (0, 3),
}


def generate(seed: int) -> tuple[list[str], list[tuple[Cell, Cell]]]:
    """Wiersze mapy i pary portali dla danego ziarna."""

    rng = random.Random(seed)
    height, width = HEIGHT, WIDTH
    grid = _walled_room(height, width)
    _divide(grid, rng, 1, 1, height - 2, width - 2)
    _fill(grid, rng, rng.uniform(*OPEN_RATIO))
    open_cells = [(r, c) for r in range(height) for c in range(width) if grid[r][c] == "."]
    entrance, exit_ = _place_entrance_and_exit(grid, rng, open_cells)
    free = [cell for cell in open_cells if cell not in (entrance, exit_)]
    rng.shuffle(free)
    symbols = ["M"]
    for symbol, (low, high) in COUNTS.items():
        symbols += [symbol] * rng.randint(low, high)
    pairs: list[tuple[Cell, Cell]] = []
    if rng.random() < 0.6 and len(free) > len(symbols) + 2:
        pairs = [(free.pop(), free.pop())]
        for row, column in pairs[0]:
            grid[row][column] = "P"
    monsters = [symbol for symbol in symbols if symbol in MONSTERS]
    items = [symbol for symbol in symbols if symbol not in MONSTERS]
    monster_cells = [cell for cell in free if _ring(cell, entrance) > 1][: len(monsters)]
    item_cells = [cell for cell in free if cell not in monster_cells]
    placed = [*zip(monsters, monster_cells, strict=False), *zip(items, item_cells, strict=False)]
    for symbol, (row, column) in placed:
        grid[row][column] = symbol
    return ["".join(line) for line in grid], pairs


def _ring(a: Cell, b: Cell) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def _walled_room(height: int, width: int) -> Grid:
    grid = [["#"] * width for _ in range(height)]
    for row in range(1, height - 1):
        for column in range(1, width - 1):
            grid[row][column] = "."
    return grid


def _place_entrance_and_exit(
    grid: Grid, rng: random.Random, open_cells: list[Cell]
) -> tuple[Cell, Cell]:
    entrance = rng.choice(open_cells)
    distance = _distances(grid, entrance)
    far_enough = max(max(distance.values()) // 2, 1)
    exit_ = rng.choice([cell for cell, steps in distance.items() if steps >= far_enough])
    grid[entrance[0]][entrance[1]] = "E"
    grid[exit_[0]][exit_[1]] = "X"
    return entrance, exit_


def _divide(grid: Grid, rng: random.Random, top: int, left: int, bottom: int, right: int) -> None:
    """Dzieli prostokat sciana z 1-2 przejsciami wzdluz dluzszego boku i schodzi rekurencyjnie."""

    height = bottom - top + 1
    width = right - left + 1
    if (height < 3 and width < 3) or (rng.random() < 0.15 and height * width < 30):
        return
    horizontal = height > width if height != width else rng.random() < 0.5
    if horizontal and height >= 3:
        row = rng.randint(top + 1, bottom - 1)
        doors = set(rng.sample(range(left, right + 1), min(width, rng.randint(1, 2))))
        for column in range(left, right + 1):
            if column not in doors and not _is_door(grid, row, column, vertical=False):
                grid[row][column] = "#"
        _divide(grid, rng, top, left, row - 1, right)
        _divide(grid, rng, row + 1, left, bottom, right)
    elif width >= 3:
        column = rng.randint(left + 1, right - 1)
        doors = set(rng.sample(range(top, bottom + 1), min(height, rng.randint(1, 2))))
        for row in range(top, bottom + 1):
            if row not in doors and not _is_door(grid, row, column, vertical=True):
                grid[row][column] = "#"
        _divide(grid, rng, top, left, bottom, column - 1)
        _divide(grid, rng, top, column + 1, bottom, right)


def _is_door(grid: Grid, row: int, column: int, *, vertical: bool) -> bool:
    """Nowa sciana nie zamyka przejscia w scianie prostopadlej."""

    if vertical:
        ends = ((row - 1, column), (row + 1, column))
    else:
        ends = ((row, column - 1), (row, column + 1))
    return any(grid[r][c] == "." and _between_walls(grid, r, c, vertical) for r, c in ends)


def _between_walls(grid: Grid, row: int, column: int, vertical: bool) -> bool:
    if vertical:
        return grid[row][column - 1] == "#" and grid[row][column + 1] == "#"
    return grid[row - 1][column] == "#" and grid[row + 1][column] == "#"


def _fill(grid: Grid, rng: random.Random, target: float) -> None:
    """Zamienia losowe otwarte pola w sciany, dopoki odsetek otwartych pol > `target`."""

    cells = [(r, c) for r in range(len(grid)) for c in range(len(grid[0]))]
    open_cells = [cell for cell in cells if grid[cell[0]][cell[1]] == "."]
    rng.shuffle(open_cells)
    total = len(cells)
    count = len(open_cells)
    for row, column in open_cells:
        if count / total <= target:
            break
        grid[row][column] = "#"
        if _connected(grid, count - 1):
            count -= 1
        else:
            grid[row][column] = "."


def _connected(grid: Grid, count: int) -> bool:
    start = next((r, c) for r in range(len(grid)) for c in range(len(grid[0]))
                 if grid[r][c] != "#")
    return len(_distances(grid, start)) == count


def _distances(grid: Grid, start: Cell) -> dict[Cell, int]:
    distance = {start: 0}
    queue = deque([start])
    while queue:
        row, column = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            cell = (row + dr, column + dc)
            if cell not in distance and grid[cell[0]][cell[1]] != "#":
                distance[cell] = distance[(row, column)] + 1
                queue.append(cell)
    return distance
