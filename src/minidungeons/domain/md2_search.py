"""MCTS podpiety pod MiniDungeons 2: mapa z pliku, persony, terminale Tabeli I, slad bohatera."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from pathlib import Path
from types import MappingProxyType

from .engine import DEFAULT_CONVENTIONS, Action, Conventions, Coord, MiniDungeon
from .expression import terminal_values
from .mcts import MonteCarloTreeSearch
from .personas import utility
from .selection_policy import SelectionPolicy, UCB1Policy, load_tree_policies

# Konwencje obowiazujacych wynikow (ucb1_bfs, ours_bfs_fix): domyslne we wszystkich
# narzedziach. Ewolucja, ocena i PPO bez flag licza wlasnie w nich.
STANDARD = MappingProxyType({
    "pe_mode": "normalized",
    "utility_pe": "normalized",
    "ic_mode": "mean3",
    "fallback": "visits",
    "pe_portals": "off",
})
STANDARD_CONVENTIONS = Conventions(
    utility_pe=STANDARD["utility_pe"], ic_mode=STANDARD["ic_mode"],
    pe_portals=STANDARD["pe_portals"],
)


def conventions_of(settings: Mapping[str, str]) -> Conventions:
    return Conventions(utility_pe=settings["utility_pe"], ic_mode=settings["ic_mode"],
                       pe_portals=settings["pe_portals"])


def conventions_label(settings: Mapping[str, str]) -> str:
    """Konwencje w kolumnie `search_policy` CSV."""

    return (f"pe={settings['pe_mode']};pe_portals={settings['pe_portals']}"
            f";ic={settings['ic_mode']};fallback={settings['fallback']}"
            f";upe={settings['utility_pe']}")


def policy_file_settings(path: str | Path | None = None) -> dict[str, str]:
    """Konwencje, w ktorych gra plik formul: zapisane w pliku, reszta obowiazujace."""

    data = load_tree_policies(path)
    return {key: str(data.get(key, value)) for key, value in STANDARD.items()}


class MiniDungeonSearch(MonteCarloTreeSearch):
    def __init__(
        self,
        map_path: str | Path,
        policy: SelectionPolicy | None = None,
        conventions: Conventions = DEFAULT_CONVENTIONS,
        rules_path: str | Path | None = None,
    ) -> None:
        policy = policy if policy is not None else UCB1Policy()
        super().__init__(
            MiniDungeon(map_path, conventions=conventions, rules_path=rules_path),
            utility,
            policy,
            terminals=partial(terminal_values, pe_mode=policy.pe_mode),
        )
        self.path: list[Coord] = [self.env.hero_position]

    def step(self, action: Action | str) -> dict[str, object]:
        if not isinstance(action, Action):
            action = Action.move(action)
        _, info = super().step(action)
        # kafel portalu tez jest odwiedzony - bez niego slad przeskakuje przez mape
        for event in info["events"]:
            if event["type"] == "teleport" and event.get("actor") == "hero":
                self.path.append(event["from"])  # type: ignore[arg-type]
        self.path.append(self.env.hero_position)
        return info
