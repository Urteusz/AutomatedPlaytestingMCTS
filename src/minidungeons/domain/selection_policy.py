"""Tree policy, czyli kryterium wyboru dziecka w fazie selekcji MCTS."""

import json
import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from .expression import Expr, compile_expression, parse, to_infix
from .rules import PROJECT_ROOT

if TYPE_CHECKING:  # import w runtime tworzylby cykl mcts <-> selection_policy
    from .mcts import Node

DEFAULT_TREE_POLICIES_PATH = PROJECT_ROOT / "data" / "rules" / "tree_policies.json"


class SelectionPolicy(ABC):
    """Wybor dziecka w selekcji plus to, czego polityka potrzebuje od wezlow.

    `needs_terminals`: czy wezly zbieraja zmienne Tabeli I.
    `pe_mode`: wariant PE w tych zmiennych (`expression.PE_MODES`).
    """

    needs_terminals: bool = False
    pe_mode: str = "binary"

    @abstractmethod
    def select(self, parent: "Node") -> "Node": ...


def _best_child(parent: "Node", score: Callable[["Node"], float]) -> "Node":
    # pierwszy z remisujacych wygrywa - kolejnosc dzieci jest czescia odtwarzalnosci
    best_node = None
    best_score = float("-inf")
    for child in parent.viable_children():
        value = score(child)
        if value > best_score:
            best_score = value
            best_node = child
    if best_node is None:
        raise ValueError("Nie mozna wybrac dziecka: wezel nie ma dzieci")
    return best_node


class UCB1Policy(SelectionPolicy):
    def __init__(self, c: float = math.sqrt(2)):
        self.c = c

    def select(self, parent: "Node") -> "Node":
        log_parent_visits = math.log(parent.visits)

        def ucb1(child: "Node") -> float:
            exploration = self.c * math.sqrt(log_parent_visits / child.visits)
            return child.mean_utility() + exploration

        return _best_child(parent, ucb1)


class EvolvedPolicy(SelectionPolicy):
    """Formula z GP zamiast UCB1 (arXiv:1802.06881), bez czlonu eksploracji."""

    needs_terminals = True

    def __init__(self, expression: Expr | str, *, pe_mode: str = "binary", label: str = "") -> None:
        self.expression: Expr = parse(expression) if isinstance(expression, str) else expression
        self.pe_mode = pe_mode
        self.label = label
        self._formula = compile_expression(self.expression)

    def __repr__(self) -> str:
        return f"EvolvedPolicy({self.label or to_infix(self.expression)!r})"

    def select(self, parent: "Node") -> "Node":
        formula = self._formula

        def score(child: "Node") -> float:
            return formula(child.mean_terminals(), child.mean_utility())

        return _best_child(parent, score)


def load_tree_policies(path: str | Path | None = None) -> dict[str, object]:
    with open(path or DEFAULT_TREE_POLICIES_PATH, encoding="utf-8") as handle:
        return json.load(handle)


def evolved_policy_for(
    persona: str,
    *,
    path: str | Path | None = None,
    pe_mode: str | None = None,
) -> EvolvedPolicy:
    """Polityka persony z pliku formul (domyslnie eq. 6-9 z artykulu)."""

    data = load_tree_policies(path)
    formulas = data["policies"]
    if persona not in formulas:
        raise ValueError(f"Brak formuly dla persony {persona!r}; mam: {sorted(formulas)}")
    mode = pe_mode or str(data.get("pe_mode", "binary"))
    return EvolvedPolicy(formulas[persona], pe_mode=mode, label=persona)
