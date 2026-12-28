"""Deterministyczna gra MiniDungeons 2.

Teren, obiekty, potwory i bohater to osobne warstwy: teren sie nie zmienia, wiec
`clone()` kopiuje tylko obiekty, potwory i metryki - MCTS klonuje stan miliony razy.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, replace
from heapq import heappop, heappush
from pathlib import Path

from .mapgen import generate
from .rules import PROJECT_ROOT, GameRules, load_rules

Coord = tuple[int, int]
Event = dict[str, object]

WALL, EMPTY, ENTRANCE, EXIT = "#", ".", "E", "X"
TREASURE, POTION, PORTAL, TRAP = "r", "p", "P", "^"
GOBLIN, WIZARD, BLOB, OGRE, MINITAUR = "g", "w", "b", "o", "M"

OBJECT_BY_SYMBOL = {
    EXIT: "exit",
    TREASURE: "treasure",
    POTION: "potion",
    PORTAL: "portal",
    TRAP: "trap",
}
NPC_KIND_BY_SYMBOL = {
    GOBLIN: "goblin",
    WIZARD: "wizard",
    BLOB: "blob",
    OGRE: "ogre",
    MINITAUR: "minitaur",
}
SYMBOL_BY_OBJECT = {kind: symbol for symbol, kind in OBJECT_BY_SYMBOL.items()}
SYMBOL_BY_NPC_KIND = {kind: symbol for symbol, kind in NPC_KIND_BY_SYMBOL.items()}
ALLOWED_MAP_SYMBOLS = {WALL, EMPTY, ENTRANCE, *OBJECT_BY_SYMBOL, *NPC_KIND_BY_SYMBOL}

DIRECTION_DELTA = {"N": (-1, 0), "E": (0, 1), "S": (1, 0), "W": (0, -1)}

LOS_GEOMETRIES = frozenset({"axis4", "axis8", "raycast"})
LOS_DISTANCE_METRICS = frozenset({"chebyshev", "manhattan"})
MONSTER_PATHFINDING = frozenset({"bfs", "astar"})
# ile kafli bocznych musi byc wolnych, by wzrok przeszedl przez naroznik
LOS_CORNERS = {"transparent": 0, "two_walls": 1, "strict": 2}

UTILITY_PE_MODES = ("binary", "normalized", "manhattan")
IC_MODES = ("combined", "mean3")
PE_PORTAL_MODES = ("on", "off")


@dataclass(frozen=True)
class Conventions:
    """Jak `metric_values()` liczy PE i IC; domyslne wartosci to surowy silnik.

    utility_pe: binary (0 na wyjsciu, -1 gdzie indziej), normalized (BFS), manhattan.
    ic_mode: combined (laczny odsetek obiektow) albo mean3 (srednia MS, PD, TO).
    pe_portals: czy BFS do wyjscia przechodzi przez portale.
    """

    utility_pe: str = "binary"
    ic_mode: str = "combined"
    pe_portals: str = "on"

    def __post_init__(self) -> None:
        for value, allowed, name in (
            (self.utility_pe, UTILITY_PE_MODES, "utility_pe"),
            (self.ic_mode, IC_MODES, "ic_mode"),
            (self.pe_portals, PE_PORTAL_MODES, "pe_portals"),
        ):
            if value not in allowed:
                raise ValueError(f"{name} musi byc jednym z {allowed}, jest {value!r}")


DEFAULT_CONVENTIONS = Conventions()


@dataclass(frozen=True, order=True)
class Action:
    """Ruch w kierunku N/E/S/W albo rzut oszczepem w potwora o danym id."""

    kind: str
    direction: str | None = None
    target_id: int | None = None

    @classmethod
    def move(cls, direction: str) -> Action:
        token = direction.upper()
        if token not in DIRECTION_DELTA:
            raise ValueError(f"Unknown direction: {direction!r}")
        return cls(kind="move", direction=token)

    @classmethod
    def throw(cls, target_id: int) -> Action:
        return cls(kind="throw", target_id=int(target_id))

    def __str__(self) -> str:
        if self.kind == "move":
            return f"move:{self.direction}"
        return f"throw:{self.target_id}"


@dataclass
class NPC:
    npc_id: int
    kind: str
    position: Coord
    initial_order: int
    hp: int | None
    power: int = 1
    stunned_actions: int = 0
    fancy: bool = False


@dataclass
class Metrics:
    """Liczniki z Tabeli I i flagi konca gry."""

    steps_taken: int = 0
    potions_drunk: int = 0
    treasures_opened: int = 0
    minitaur_knockouts: int = 0
    monsters_slain: int = 0
    javelins_thrown: int = 0
    teleports_used: int = 0
    traps_sprung: int = 0
    turns_taken: int = 0
    reached_exit: bool = False
    died: bool = False

    def as_dict(self) -> dict[str, int | bool]:
        return {
            "steps": self.steps_taken,
            "potions": self.potions_drunk,
            "treasures": self.treasures_opened,
            "minitaur_knockouts": self.minitaur_knockouts,
            "monsters": self.monsters_slain,
            "javelins": self.javelins_thrown,
            "teleports": self.teleports_used,
            "traps": self.traps_sprung,
            "turns": self.turns_taken,
            "reached_exit": self.reached_exit,
            "died": self.died,
        }


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def manhattan(first: Coord, second: Coord) -> int:
    return abs(first[0] - second[0]) + abs(first[1] - second[1])


def offset(position: Coord, direction: str) -> Coord:
    delta_row, delta_column = DIRECTION_DELTA[direction]
    return position[0] + delta_row, position[1] + delta_column


PORTAL_PAIRS_PATH = PROJECT_ROOT / "data" / "maps" / "md2" / "benchmark" / "portal_pairs.json"
Portals = list[tuple[Coord, Coord]]


def generated_seed(map_path: str | Path) -> int | None:
    """Ziarno mapy `genN` z generatora; None dla mapy z pliku."""

    path = Path(map_path)
    stem = path.stem
    if path.is_file() or not stem.startswith("gen") or not stem[3:].isdigit():
        return None
    return int(stem[3:])


def read_map(map_path: str | Path, portal_pairs_path: str | Path | None = None) -> tuple[
    list[str], Portals
]:
    """Wiersze mapy i pary portali: plik `.txt` (portale z JSON po nazwie) albo `genN`.

    Jedyne zrodlo map dla silnika Pythona, portu C++, PPO i ewolucji GP.
    """

    seed = generated_seed(map_path)
    if seed is not None:
        return generate(seed)
    path = Path(map_path).resolve()
    try:
        with path.open(encoding="utf-8") as handle:
            rows = [line.rstrip("\r\n") for line in handle if line.strip()]
    except OSError as exc:
        raise ValueError(f"Cannot read map {path}: {exc}") from exc
    metadata_path = Path(portal_pairs_path).resolve() if portal_pairs_path else PORTAL_PAIRS_PATH
    if not metadata_path.exists():
        return rows, []
    try:
        with metadata_path.open(encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read portal metadata: {exc}") from exc
    raw_pairs = data.get("maps", {}).get(path.stem, [])
    return rows, [(tuple(pair[0]), tuple(pair[1])) for pair in raw_pairs if len(pair) == 2]


class MiniDungeon:
    """Jedna partia MiniDungeons 2; `clone()` daje niezalezna kopie stanu."""

    PLAYER_MAX_HP = 10

    def __init__(
        self,
        map_path: str | Path,
        *,
        rules_path: str | Path | None = None,
        portal_pairs_path: str | Path | None = None,
        portal_pairs: Iterable[tuple[Coord, Coord]] | None = None,
        conventions: Conventions = DEFAULT_CONVENTIONS,
    ) -> None:
        self.map_path = Path(map_path).resolve()
        self.conventions = conventions
        self.rules: GameRules = load_rules(rules_path)
        self.PLAYER_MAX_HP = int(self.rules.value("hero", "max_hp"))
        self._load_line_of_sight_rules()
        self.wizard_moves_without_los = bool(
            self.rules.value("monsters", "wizard", "moves_without_los")
        )
        self.minitaur_stunned_by_trap = bool(
            self.rules.value("monsters", "minitaur", "stunned_by_trap")
        )
        self.npcs_act_after_exit = bool(self.rules.value("turn", "npcs_act_after_exit"))
        # A* artykul podaje tylko dla minitaura; reszta potworow to decyzja rekonstrukcji
        self.monster_pathfinding = str(self.rules.value("pathfinding", "monsters"))
        if self.monster_pathfinding not in MONSTER_PATHFINDING:
            raise ValueError(
                f"Unknown pathfinding.monsters: {self.monster_pathfinding!r};"
                f" expected one of {sorted(MONSTER_PATHFINDING)}"
            )
        rows, map_pairs = read_map(map_path, portal_pairs_path)
        self._load_map(rows)
        self.portal_links = self._load_portal_links(
            map_pairs if portal_pairs is None else portal_pairs
        )

        through_portals = conventions.pe_portals == "on"
        self.exit_distances = self.distances_to_exit(through_portals=through_portals)
        self._exit_distance_span = max(self.exit_distances.values(), default=0)
        self._manhattan_span = max(
            (manhattan(cell, self.exit) for cell in self.passable_cells()),
            default=0,
        )
        self.reset()

    # --- wczytywanie mapy ---

    def _load_map(self, rows: list[str]) -> None:
        if not rows:
            raise ValueError("Map is empty")
        widths = {len(row) for row in rows}
        if len(widths) != 1:
            raise ValueError(f"Map is not rectangular; widths: {sorted(widths)}")
        unknown = sorted(set("".join(rows)) - ALLOWED_MAP_SYMBOLS)
        if unknown:
            raise ValueError(f"Map contains unknown symbols: {unknown}")

        self.height = len(rows)
        self.width = len(rows[0])
        objects: dict[Coord, str] = {}
        npc_specs: list[tuple[str, Coord, int]] = []
        entrances: list[Coord] = []
        for row, line in enumerate(rows):
            for column, symbol in enumerate(line):
                position = (row, column)
                if symbol == ENTRANCE:
                    entrances.append(position)
                elif symbol in OBJECT_BY_SYMBOL:
                    objects[position] = OBJECT_BY_SYMBOL[symbol]
                elif symbol in NPC_KIND_BY_SYMBOL:
                    npc_specs.append((NPC_KIND_BY_SYMBOL[symbol], position, len(npc_specs)))
        exits = [position for position, kind in objects.items() if kind == "exit"]
        if len(entrances) != 1 or len(exits) != 1:
            raise ValueError(f"Map needs one E and X; got E={len(entrances)}, X={len(exits)}")

        self.terrain = tuple(
            tuple(WALL if symbol == WALL else EMPTY for symbol in line) for line in rows
        )
        self.entrance = entrances[0]
        self.exit = exits[0]
        self.initial_objects = objects
        self._npc_specs = tuple(npc_specs)

        kinds = list(objects.values())
        self.initial_potions = kinds.count("potion")
        self.initial_treasures = kinds.count("treasure")
        self.initial_killable_monsters = sum(kind != "minitaur" for kind, _, _ in npc_specs)
        self.initial_completion_objects = (
            self.initial_potions + self.initial_treasures + self.initial_killable_monsters
        )

    def _load_portal_links(self, raw_pairs: Iterable[tuple[Coord, Coord]]) -> dict[Coord, Coord]:
        pairs = [(tuple(first), tuple(second)) for first, second in raw_pairs]

        map_portals = {
            position for position, kind in self.initial_objects.items() if kind == "portal"
        }
        paired_positions = {position for pair in pairs for position in pair}
        if paired_positions != map_portals:
            raise ValueError(
                f"Portal metadata {sorted(paired_positions)} != map {sorted(map_portals)}"
            )
        links: dict[Coord, Coord] = {}
        for first, second in pairs:
            if first == second or first in links or second in links:
                raise ValueError("Every portal endpoint must occur in exactly one pair")
            links[first] = second
            links[second] = first
        return links

    def _load_line_of_sight_rules(self) -> None:
        """Geometria LOS nie jest zdefiniowana w publikacjach (docs/rules/decisions.md)."""

        self.los_geometry = str(self.rules.value("line_of_sight", "geometry"))
        self.los_distance_metric = str(self.rules.value("line_of_sight", "distance_metric"))
        corners = str(self.rules.value("line_of_sight", "corners"))
        for value, allowed, name in (
            (self.los_geometry, LOS_GEOMETRIES, "geometry"),
            (self.los_distance_metric, LOS_DISTANCE_METRICS, "distance_metric"),
            (corners, LOS_CORNERS, "corners"),
        ):
            if value not in allowed:
                raise ValueError(
                    f"Unknown line_of_sight.{name}: {value!r}; expected one of {sorted(allowed)}"
                )
        self.los_corner_open_sides = LOS_CORNERS[corners]

    # --- stan ---

    def reset(self) -> dict[str, object]:
        self.objects = dict(self.initial_objects)
        self.npcs: dict[int, NPC] = {}
        for npc_id, (kind, position, initial_order) in enumerate(self._npc_specs):
            definition = self.rules.value("monsters", kind)
            if kind == "blob":
                power = int(definition["initial_power"])
                hp = power
            else:
                power = 1
                hp = definition["hp"]
            self.npcs[npc_id] = NPC(npc_id, kind, position, initial_order, hp, power)
        self.hero_position = self.entrance
        self.hero_hp = int(self.rules.value("hero", "start_hp"))
        self.javelin_held = bool(self.rules.value("hero", "starts_with_javelin"))
        self.javelin_position: Coord | None = None
        self.metrics = Metrics()
        self.done = False
        self.outcome: str | None = None
        self.last_events: list[Event] = []
        return self.state()

    def clone(self) -> MiniDungeon:
        other = object.__new__(MiniDungeon)
        other.__dict__.update(self.__dict__)
        other.objects = dict(self.objects)
        other.npcs = {npc_id: replace(npc) for npc_id, npc in self.npcs.items()}
        other.metrics = replace(self.metrics)
        other.last_events = list(self.last_events)
        return other

    def _npcs_in_turn_order(self) -> list[NPC]:
        return sorted(self.npcs.values(), key=lambda npc: npc.initial_order)

    def state(self) -> dict[str, object]:
        npc_state = [
            {
                "id": npc.npc_id,
                "kind": npc.kind,
                "position": npc.position,
                "hp": npc.hp,
                "power": npc.power,
                "stunned_actions": npc.stunned_actions,
                "initial_order": npc.initial_order,
            }
            for npc in self._npcs_in_turn_order()
        ]
        return {
            "hp": self.hero_hp,
            "hero_position": self.hero_position,
            "javelin_held": self.javelin_held,
            "javelin_position": self.javelin_position,
            "npcs": npc_state,
            "objects": tuple(sorted(self.objects.items())),
            "done": self.done,
            "outcome": self.outcome,
            "metrics": self.metric_values(),
        }

    def state_key(self) -> tuple[object, ...]:
        npc_key = tuple(
            (npc.npc_id, npc.kind, npc.position, npc.hp, npc.power, npc.stunned_actions, npc.fancy)
            for npc in sorted(self.npcs.values(), key=lambda npc: npc.npc_id)
        )
        return (
            self.hero_position,
            self.hero_hp,
            self.javelin_held,
            self.javelin_position,
            tuple(sorted(self.objects.items())),
            npc_key,
            tuple(asdict(self.metrics).values()),
            self.done,
            self.outcome,
        )

    @property
    def won(self) -> bool:
        return self.metrics.reached_exit

    # --- metryki ---

    def metric_values(self) -> dict[str, int | float | bool]:
        metrics = self.metrics
        values: dict[str, int | float | bool] = metrics.as_dict()
        values["health_left"] = self.hero_hp
        values["proximity_to_exit"] = self._utility_proximity()
        values["potion_ratio"] = _ratio(metrics.potions_drunk, self.initial_potions)
        values["treasure_ratio"] = _ratio(metrics.treasures_opened, self.initial_treasures)
        values["monster_ratio"] = _ratio(metrics.monsters_slain, self.initial_killable_monsters)
        if self.conventions.ic_mode == "mean3":
            values["interactive_ratio"] = (
                values["monster_ratio"] + values["potion_ratio"] + values["treasure_ratio"]
            ) / 3.0
        else:
            values["interactive_ratio"] = _ratio(
                metrics.potions_drunk + metrics.treasures_opened + metrics.monsters_slain,
                self.initial_completion_objects,
            )
        values["interactive_non_monster_ratio"] = _ratio(
            metrics.potions_drunk + metrics.treasures_opened,
            self.initial_potions + self.initial_treasures,
        )
        return values

    def _utility_proximity(self) -> float:
        if self.conventions.utility_pe == "normalized":
            return self.normalized_proximity_to_exit()
        if self.conventions.utility_pe == "manhattan":
            return self.manhattan_proximity_to_exit()
        return self.proximity_to_exit()

    def proximity_to_exit(self) -> float:
        """PE binarne: 0 na kaflu wyjscia, -1 wszedzie indziej."""

        return 0.0 if self.hero_position == self.exit else -1.0

    def normalized_proximity_to_exit(self) -> float:
        """PE w [0, 1] z dlugosci sciezki: 1 na wyjsciu, 0 na najdalszym kaflu.

        Konwencja z kodu autorow (`SimUtilityCalculator`).
        """

        distance = self.exit_distances.get(self.hero_position)
        if distance is None:
            return 0.0
        if not self._exit_distance_span:
            return 1.0
        return 1.0 - distance / self._exit_distance_span

    def manhattan_proximity_to_exit(self) -> float:
        """PE w [0, 1] z dystansu manhattan, bez wiedzy o scianach."""

        if not self._manhattan_span:
            return 1.0
        return 1.0 - manhattan(self.hero_position, self.exit) / self._manhattan_span

    def graded_proximity_to_exit(self) -> float:
        """PE w [-1, 0]; wariant kontrolny, na tym przedziale eq. 6 jest niemonotoniczne."""

        distance = self.exit_distances.get(self.hero_position)
        if distance is None:
            return -1.0
        if not self._exit_distance_span:
            return 0.0
        return -distance / self._exit_distance_span

    def distances_to_exit(self, *, through_portals: bool) -> dict[Coord, int]:
        """BFS od wyjscia; portal to krawedz o koszcie 0 (teleport w tej samej turze)."""

        distances: dict[Coord, int] = {self.exit: 0}
        queue: deque[Coord] = deque([self.exit])
        while queue:
            position = queue.popleft()
            linked = self.portal_links.get(position) if through_portals else None
            if linked is not None and linked not in distances:
                distances[linked] = distances[position]
                queue.appendleft(linked)
            for direction in DIRECTION_DELTA:
                neighbour = offset(position, direction)
                if neighbour in distances or not self.is_passable(neighbour):
                    continue
                distances[neighbour] = distances[position] + 1
                queue.append(neighbour)
        return distances

    # --- tura bohatera ---

    def legal_actions(self) -> tuple[Action, ...]:
        if self.done:
            return ()
        actions = [
            Action.move(direction)
            for direction in self.rules.value("movement", "directions")
            if self.is_passable(offset(self.hero_position, direction))
        ]
        if self.javelin_held:
            for npc in sorted(self.npcs.values(), key=lambda npc: npc.npc_id):
                if self.has_line_of_sight(self.hero_position, npc.position):
                    actions.append(Action.throw(npc.npc_id))
        return tuple(actions)

    def step(self, action: Action | str) -> tuple[dict[str, object], dict[str, object]]:
        """Ruch bohatera, a po nim tura wszystkich potworow."""

        if self.done:
            return self.state(), {"event": "already_done", "events": []}
        if not isinstance(action, Action):
            action = Action.move(action)
        if action not in self.legal_actions():
            raise ValueError(f"Illegal action in current state: {action}")

        self.metrics.turns_taken += 1
        if action.kind == "move":
            self.metrics.steps_taken += 1
            events = self._move_hero(action.direction or "")
        else:
            events = self._throw_javelin(action.target_id)
        hero_event = events[0]["type"] if events else action.kind
        if not self.done:
            events.extend(self._run_npc_turn())
        elif self.outcome == "exit" and self.npcs_act_after_exit:
            events.extend(self._npc_turn_after_exit())
        self.last_events = events
        return self.state(), {"event": hero_event, "action": str(action), "events": events}

    def _move_hero(self, direction: str) -> list[Event]:
        origin = self.hero_position
        target = offset(origin, direction)
        occupant = self._npc_at(target)
        events: list[Event] = []
        if occupant is None:
            self.hero_position = target
            events.append({"type": "move", "actor": "hero", "from": origin, "to": target})
        elif _is_stunned_minitaur(occupant):
            self.hero_position = target
            events.append({
                "type": "pass_stunned_minitaur",
                "actor": "hero",
                "target_id": occupant.npc_id,
                "from": origin,
                "to": target,
            })
        else:
            events.extend(self._collide_with_hero(occupant, {
                "type": "collision",
                "mover": "hero",
                "target_id": occupant.npc_id,
                "target_kind": occupant.kind,
            }))
            survivor = self.npcs.get(occupant.npc_id)
            if not self.done and (survivor is None or _is_stunned_minitaur(survivor)):
                self.hero_position = target

        if self.hero_position != origin and not self.done:
            self._pickup_javelin(events)
            events.extend(self._apply_object_to_hero())
        return events

    def _throw_javelin(self, target_id: int | None) -> list[Event]:
        if target_id is None or target_id not in self.npcs:
            raise ValueError("Javelin action requires a living target")
        target = self.npcs[target_id]
        self.javelin_held = False
        self.javelin_position = target.position
        self.metrics.javelins_thrown += 1
        events: list[Event] = [{
            "type": "javelin_throw",
            "actor": "hero",
            "target_id": target_id,
            "to": target.position,
        }]
        damage = int(self.rules.value("javelin", "damage"))
        events.extend(self._damage_npc(target_id, damage, source="javelin", hero_credit=True))
        return events

    def _pickup_javelin(self, events: list[Event]) -> None:
        if not self.javelin_held and self.javelin_position == self.hero_position:
            self.javelin_held = True
            self.javelin_position = None
            events.append({"type": "javelin_pickup", "actor": "hero"})

    def _apply_object_to_hero(self) -> list[Event]:
        position = self.hero_position
        kind = self.objects.get(position)
        if kind == "potion":
            old_hp = self.hero_hp
            heal = int(self.rules.value("objects", "potion", "heal"))
            self.hero_hp = min(self.PLAYER_MAX_HP, self.hero_hp + heal)
            del self.objects[position]
            self.metrics.potions_drunk += 1
            return [{"type": "potion", "healed": self.hero_hp - old_hp, "hp": self.hero_hp}]
        if kind == "treasure":
            del self.objects[position]
            self.metrics.treasures_opened += 1
            return [{"type": "treasure"}]
        if kind == "trap":
            self.metrics.traps_sprung += 1
            damage = int(self.rules.value("objects", "trap", "damage"))
            return [{"type": "trap", "actor": "hero"}, *self._damage_hero(damage, source="trap")]
        if kind == "portal":
            return self._teleport_hero()
        if kind == "exit":
            self.metrics.reached_exit = True
            self.done = True
            self.outcome = "exit"
            return [{"type": "exit", "actor": "hero"}]
        return []

    def _teleport_hero(self) -> list[Event]:
        origin = self.hero_position
        destination = self.portal_links.get(origin)
        if destination is None:
            raise RuntimeError(f"Unpaired portal at {origin}")
        if self._npc_at(destination) is not None:
            return [{"type": "portal_blocked", "actor": "hero", "from": origin, "to": destination}]
        self.hero_position = destination
        self.metrics.teleports_used += 1
        events: list[Event] = [
            {"type": "teleport", "actor": "hero", "from": origin, "to": destination}
        ]
        self._pickup_javelin(events)
        return events

    # --- obrazenia ---

    def _collide_with_hero(self, npc: NPC, collision_event: Event) -> list[Event]:
        """Zderzenie bohatera z potworem - niewazne, kto wszedl na kogo."""

        hero_damage = self._collision_damage(npc)
        events = [collision_event]
        events.extend(self._damage_npc(
            npc.npc_id,
            int(self.rules.value("hero", "collision_damage")),
            source="hero_collision",
            hero_credit=True,
        ))
        events.extend(self._damage_hero(hero_damage, source=f"collision:{npc.kind}"))
        return events

    def _collision_damage(self, npc: NPC) -> int:
        if npc.kind == "blob":
            return npc.power
        return int(self.rules.value("monsters", npc.kind, "collision_damage"))

    def _damage_hero(self, amount: int, *, source: str) -> list[Event]:
        if amount <= 0 or self.done:
            return []
        self.hero_hp -= amount
        events: list[Event] = [
            {"type": "hero_damaged", "amount": amount, "source": source, "hp": self.hero_hp}
        ]
        if self.hero_hp <= 0:
            self.hero_hp = 0
            self.metrics.died = True
            self.done = True
            self.outcome = "death"
            events.append({"type": "death", "actor": "hero", "source": source})
        return events

    def _damage_npc(
        self, npc_id: int, amount: int, *, source: str, hero_credit: bool,
    ) -> list[Event]:
        npc = self.npcs.get(npc_id)
        if npc is None or amount <= 0:
            return []

        if npc.kind == "minitaur":
            # minitaura nie da sie zabic, tylko ogluszyc
            was_active = npc.stunned_actions == 0
            npc.stunned_actions = int(self.rules.value("monsters", "minitaur", "stun_actions"))
            if was_active:
                self.metrics.minitaur_knockouts += 1
            return [{
                "type": "minitaur_knockout",
                "target_id": npc_id,
                "stunned_actions": npc.stunned_actions,
                "source": source,
            }]

        events: list[Event] = []
        if npc.kind == "blob":
            # blob traci jeden poziom mocy niezaleznie od sily ciosu
            if npc.power <= 1:
                npc.hp = 0
            else:
                npc.power -= 1
                npc.hp = npc.power
                events.append({
                    "type": "blob_power_lost",
                    "target_id": npc_id,
                    "power": npc.power,
                    "source": source,
                })
        else:
            assert npc.hp is not None
            npc.hp -= amount

        if npc.hp is not None and npc.hp <= 0:
            del self.npcs[npc_id]
            if hero_credit:
                self.metrics.monsters_slain += 1
            events.append({
                "type": "monster_slain",
                "target_id": npc_id,
                "target_kind": npc.kind,
                "source": source,
                "hero_credit": hero_credit,
            })
        else:
            events.append({
                "type": "npc_damaged",
                "target_id": npc_id,
                "amount": amount,
                "source": source,
                "hp": npc.hp,
            })
        return events

    # --- tura potworow ---

    def _npc_turn_after_exit(self) -> list[Event]:
        # wariant `turn.npcs_act_after_exit`: przeciwnicy koncza runde, smierc odbiera wygrana
        self.done, self.outcome = False, None
        events = self._run_npc_turn()
        if self.outcome == "death":
            self.metrics.reached_exit = False
        else:
            self.done, self.outcome = True, "exit"
        return events

    def _run_npc_turn(self) -> list[Event]:
        events: list[Event] = []
        for npc_id in [npc.npc_id for npc in self._npcs_in_turn_order()]:
            if self.done:
                break
            npc = self.npcs.get(npc_id)
            if npc is None:
                continue
            if npc.stunned_actions > 0:
                npc.stunned_actions -= 1
                events.append({
                    "type": "stunned_skip",
                    "actor_id": npc_id,
                    "remaining": npc.stunned_actions,
                })
                continue
            events.extend(self._act_npc(npc))
        return events

    def _act_npc(self, npc: NPC) -> list[Event]:
        if npc.kind == "goblin":
            return self._act_goblin(npc)
        if npc.kind == "wizard":
            return self._act_wizard(npc)
        if npc.kind == "blob":
            return self._act_target_seeker(npc, preferred_object="potion")
        if npc.kind == "ogre":
            return self._act_target_seeker(npc, preferred_object="treasure")
        if npc.kind == "minitaur":
            return self._act_minitaur(npc)
        raise RuntimeError(f"Unsupported NPC kind: {npc.kind}")

    def _act_goblin(self, npc: NPC) -> list[Event]:
        if not self.has_line_of_sight(npc.position, self.hero_position):
            return [_stay(npc, "no_los")]
        return self._move_npc_or_stay(npc, self._next_step_toward(npc, self.hero_position))

    def _act_wizard(self, npc: NPC) -> list[Event]:
        # Sekcja IV artykulu MCTS: czar w LOS do 5 kafli, dalej w LOS podejscie,
        # bez LOS stoi (opis MD2 tego warunku nie ma - patrz `moves_without_los`).
        if self.has_line_of_sight(npc.position, self.hero_position):
            attack_range = int(self.rules.value("monsters", "wizard", "ranged_range"))
            if self.sight_distance(npc.position, self.hero_position) <= attack_range:
                damage = int(self.rules.value("monsters", "wizard", "ranged_damage"))
                events: list[Event] = [
                    {"type": "wizard_spell", "actor_id": npc.npc_id, "damage": damage}
                ]
                events.extend(self._damage_hero(damage, source="wizard_spell"))
                return events
        elif not self.wizard_moves_without_los:
            return [_stay(npc, "no_los")]
        return self._move_npc_or_stay(npc, self._next_step_toward(npc, self.hero_position))

    def _act_target_seeker(self, npc: NPC, *, preferred_object: str) -> list[Event]:
        """Blob i ogr ida do najblizszego widocznego celu: bohatera albo ulubionego obiektu.

        Remis dystansu wygrywa obiekt, potem nizszy wiersz i kolumna.
        """

        candidates: list[tuple[int, int, int, int, Coord]] = []
        if self.has_line_of_sight(npc.position, self.hero_position):
            distance = self.sight_distance(npc.position, self.hero_position)
            row, column = self.hero_position
            candidates.append((distance, 1, row, column, self.hero_position))
        for position, kind in self.objects.items():
            if kind == preferred_object and self.has_line_of_sight(npc.position, position):
                distance = self.sight_distance(npc.position, position)
                candidates.append((distance, 0, position[0], position[1], position))
        if not candidates:
            return [_stay(npc, "no_target")]
        target = min(candidates)[-1]
        return self._move_npc_or_stay(npc, self._next_step_toward(npc, target))

    def _act_minitaur(self, npc: NPC) -> list[Event]:
        if npc.position == self.hero_position:
            return self._collide_with_hero(npc, _npc_hits_hero_event(npc))
        return self._move_npc_or_stay(npc, self._next_step_astar(npc.position, self.hero_position))

    def _move_npc_or_stay(self, npc: NPC, next_position: Coord | None) -> list[Event]:
        if next_position is None or next_position == npc.position:
            return [_stay(npc, "no_path")]
        if next_position == self.hero_position:
            return self._collide_with_hero(npc, _npc_hits_hero_event(npc))
        occupant = self._npc_at(next_position, exclude_id=npc.npc_id)
        if occupant is not None:
            if npc.kind == occupant.kind == "blob":
                return self._merge_blobs(npc, occupant)
            return self._collide_npcs(npc, occupant)
        origin = npc.position
        npc.position = next_position
        events: list[Event] = [{
            "type": "npc_move",
            "actor_id": npc.npc_id,
            "actor_kind": npc.kind,
            "from": origin,
            "to": next_position,
        }]
        events.extend(self._apply_object_to_npc(npc.npc_id))
        return events

    def _collide_npcs(self, mover: NPC, occupant: NPC) -> list[Event]:
        destination = occupant.position
        mover_damage = self._collision_damage(mover)
        occupant_damage = self._collision_damage(occupant)
        events: list[Event] = [{
            "type": "npc_collision",
            "mover_id": mover.npc_id,
            "occupant_id": occupant.npc_id,
        }]
        events.extend(self._damage_npc(
            occupant.npc_id, mover_damage, source=f"collision:{mover.kind}", hero_credit=False,
        ))
        events.extend(self._damage_npc(
            mover.npc_id, occupant_damage, source=f"collision:{occupant.kind}", hero_credit=False,
        ))
        mover_alive = mover.npc_id in self.npcs
        if mover_alive and occupant.npc_id not in self.npcs:
            mover.position = destination
            events.extend(self._apply_object_to_npc(mover.npc_id))
        return events

    def _merge_blobs(self, first: NPC, second: NPC) -> list[Event]:
        destination = second.position
        # zostaje blob, ktory byl wczesniej na mapie
        if first.initial_order <= second.initial_order:
            survivor, removed = first, second
        else:
            survivor, removed = second, first
        max_power = int(self.rules.value("monsters", "blob", "max_power"))
        survivor.power = min(max_power, first.power + second.power)
        survivor.hp = survivor.power
        survivor.position = destination
        self.npcs.pop(removed.npc_id, None)
        return [{
            "type": "blob_merge",
            "survivor_id": survivor.npc_id,
            "removed_id": removed.npc_id,
            "power": survivor.power,
            "position": destination,
        }]

    def _apply_object_to_npc(self, npc_id: int) -> list[Event]:
        npc = self.npcs.get(npc_id)
        if npc is None:
            return []
        kind = self.objects.get(npc.position)
        if kind == "potion" and npc.kind == "blob":
            del self.objects[npc.position]
            return [{"type": "potion_consumed_by_blob", "actor_id": npc_id}]
        if kind == "treasure" and npc.kind == "ogre":
            del self.objects[npc.position]
            npc.fancy = True
            return [{"type": "treasure_consumed_by_ogre", "actor_id": npc_id}]
        if kind == "trap":
            if npc.kind == "minitaur" and not self.minitaur_stunned_by_trap:
                return []
            damage = int(self.rules.value("objects", "trap", "damage"))
            return [
                {"type": "trap", "actor_id": npc_id, "actor_kind": npc.kind},
                *self._damage_npc(npc_id, damage, source="trap", hero_credit=False),
            ]
        if kind == "portal":
            return self._teleport_npc(npc)
        return []

    def _teleport_npc(self, npc: NPC) -> list[Event]:
        origin = npc.position
        destination = self.portal_links.get(origin)
        if destination is None:
            raise RuntimeError(f"Unpaired portal at {origin}")
        if destination == self.hero_position or self._npc_at(destination) is not None:
            return [{
                "type": "portal_blocked",
                "actor_id": npc.npc_id,
                "from": origin,
                "to": destination,
            }]
        npc.position = destination
        return [{"type": "teleport", "actor_id": npc.npc_id, "from": origin, "to": destination}]

    # --- pole widzenia ---

    def has_line_of_sight(
        self, start: Coord, end: Coord, *, max_distance: int | None = None,
    ) -> bool:
        if start == end or not self.is_passable(end):
            return False
        delta_row = end[0] - start[0]
        delta_column = end[1] - start[1]
        if delta_row and delta_column:
            if self.los_geometry == "axis4":
                return False
            if self.los_geometry == "axis8" and abs(delta_row) != abs(delta_column):
                return False
        if max_distance is not None and self.sight_distance(start, end) > max_distance:
            return False
        return self._sight_is_clear(start, end)

    def sight_distance(self, start: Coord, end: Coord) -> int:
        """Dystans dla zasiegu czaru i wyboru celu; metryki roznia sie tylko na skosach."""

        if self.los_distance_metric == "manhattan":
            return manhattan(start, end)
        return max(abs(start[0] - end[0]), abs(start[1] - end[1]))

    def _sight_is_clear(self, start: Coord, end: Coord) -> bool:
        """Czy zadna sciana nie przecina odcinka srodek-srodek (calkowitoliczbowa DDA).

        Gdy odcinek przechodzi dokladnie przez naroznik, blokuja go dopiero sciany
        po obu stronach naroznika (docs/rules/decisions.md).
        """

        delta_row = end[0] - start[0]
        delta_column = end[1] - start[1]
        step_row = (delta_row > 0) - (delta_row < 0)
        step_column = (delta_column > 0) - (delta_column < 0)
        span_row = abs(delta_row)
        span_column = abs(delta_column)
        row, column = start
        crossed_rows = 1
        crossed_columns = 1
        while crossed_rows <= span_row or crossed_columns <= span_column:
            if crossed_rows > span_row:
                next_crossing = "column"
            elif crossed_columns > span_column:
                next_crossing = "row"
            else:
                # porownanie odleglosci do kolejnej granicy wiersza i kolumny bez dzielenia
                row_boundary = (2 * crossed_rows - 1) * span_column
                column_boundary = (2 * crossed_columns - 1) * span_row
                if row_boundary < column_boundary:
                    next_crossing = "row"
                elif column_boundary < row_boundary:
                    next_crossing = "column"
                else:
                    next_crossing = "corner"

            if next_crossing == "corner":
                sides = ((row + step_row, column), (row, column + step_column))
                if sum(map(self.is_passable, sides)) < self.los_corner_open_sides:
                    return False
            if next_crossing in ("row", "corner"):
                row += step_row
                crossed_rows += 1
            if next_crossing in ("column", "corner"):
                column += step_column
                crossed_columns += 1
            if (row, column) != end and not self.is_passable((row, column)):
                return False
        return True

    # --- szukanie drogi ---

    def _next_step_toward(self, npc: NPC, goal: Coord) -> Coord | None:
        # Gobliny i czarodzieje omijaja tylko siebie nawzajem; w bloba, ogra
        # i minitaura moga wejsc (kolizja). Blob i ogr nie omijaja nikogo.
        blocked: set[Coord] = set()
        if npc.kind in {"goblin", "wizard"}:
            blocked = {
                other.position
                for other in self.npcs.values()
                if other.npc_id != npc.npc_id
                and other.kind in {"goblin", "wizard"}
                and other.position != goal
            }
        if self.hero_position != goal:
            blocked.add(self.hero_position)
        if self.monster_pathfinding == "astar":
            return self._next_step_astar(npc.position, goal, blocked)
        return self._next_step_bfs(npc.position, goal, blocked)

    def _next_step_bfs(self, start: Coord, goal: Coord, blocked: set[Coord]) -> Coord | None:
        parents: dict[Coord, Coord | None] = {start: None}
        queue = deque([start])
        while queue:
            current = queue.popleft()
            if current == goal:
                break
            for neighbor in self._neighbors(current):
                if neighbor in parents or neighbor in blocked or not self.is_passable(neighbor):
                    continue
                parents[neighbor] = current
                queue.append(neighbor)
        if goal not in parents:
            return None
        return _first_step(parents, start, goal)

    def _next_step_astar(
        self, start: Coord, goal: Coord, blocked: set[Coord] = frozenset(),
    ) -> Coord | None:
        # licznik wstawien rozstrzyga remisy w kopcu - kolejnosc jest czescia regul
        inserted = 0
        frontier: list[tuple[int, int, Coord]] = [(manhattan(start, goal), inserted, start)]
        parents: dict[Coord, Coord | None] = {start: None}
        costs = {start: 0}
        while frontier:
            _, _, current = heappop(frontier)
            if current == goal:
                break
            for neighbor in self._neighbors(current):
                if neighbor in blocked or not self.is_passable(neighbor):
                    continue
                cost = costs[current] + 1
                if neighbor in costs and cost >= costs[neighbor]:
                    continue
                costs[neighbor] = cost
                parents[neighbor] = current
                inserted += 1
                heappush(frontier, (cost + manhattan(neighbor, goal), inserted, neighbor))
        if goal not in parents:
            return None
        return _first_step(parents, start, goal)

    def _neighbors(self, position: Coord) -> Iterator[Coord]:
        for direction in self.rules.value("pathfinding", "neighbor_order"):
            yield offset(position, direction)

    # --- mapa ---

    def is_inside(self, position: Coord) -> bool:
        return 0 <= position[0] < self.height and 0 <= position[1] < self.width

    def is_passable(self, position: Coord) -> bool:
        return self.is_inside(position) and self.terrain[position[0]][position[1]] != WALL

    def passable_cells(self) -> list[Coord]:
        return [
            (row, column)
            for row in range(self.height)
            for column in range(self.width)
            if self.terrain[row][column] != WALL
        ]

    def _npc_at(self, position: Coord, exclude_id: int | None = None) -> NPC | None:
        matches = [
            npc for npc in self.npcs.values()
            if npc.position == position and npc.npc_id != exclude_id
        ]
        return min(matches, key=lambda npc: npc.initial_order) if matches else None

    # --- wyswietlanie ---

    def _render_cells(self) -> list[list[str]]:
        """Siatka symboli: teren pod obiektami, obiekty pod potworami, bohater na wierzchu."""

        cells = [list(row) for row in self.terrain]
        for (row, column), kind in self.objects.items():
            cells[row][column] = SYMBOL_BY_OBJECT[kind]
        if self.javelin_position is not None:
            row, column = self.javelin_position
            cells[row][column] = "j"
        for npc in self.npcs.values():
            row, column = npc.position
            cells[row][column] = SYMBOL_BY_NPC_KIND[npc.kind]
        row, column = self.hero_position
        cells[row][column] = "@"
        return cells

    def render(self) -> str:
        column_header = "     " + " ".join(str(column % 10) for column in range(self.width))
        separator = "    +" + "-" * (2 * self.width + 1) + "+"
        rows = [
            f" {row:>2} | " + " ".join(line) + " |"
            for row, line in enumerate(self._render_cells())
        ]
        javelin = "held" if self.javelin_held else self.javelin_position
        header = (
            f"HP: {self.hero_hp}/{self.PLAYER_MAX_HP}  pos:{self.hero_position}  "
            f"javelin:{javelin}  done:{self.done}"
        )
        return "\n".join([header, column_header, separator, *rows, separator])


def _is_stunned_minitaur(npc: NPC) -> bool:
    return npc.kind == "minitaur" and npc.stunned_actions > 0


def _stay(npc: NPC, reason: str) -> Event:
    return {"type": "npc_stay", "actor_id": npc.npc_id, "reason": reason}


def _npc_hits_hero_event(npc: NPC) -> Event:
    return {"type": "collision", "mover": npc.npc_id, "target": "hero", "target_kind": "hero"}


def _first_step(parents: dict[Coord, Coord | None], start: Coord, goal: Coord) -> Coord:
    current = goal
    while parents[current] is not None and parents[current] != start:
        current = parents[current]  # type: ignore[assignment]
    return current
