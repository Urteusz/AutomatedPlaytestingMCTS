"""Wczytywanie regul MiniDungeons 2 z JSON (data/rules/md2_rules.json)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RULES_PATH = PROJECT_ROOT / "data" / "rules" / "md2_rules.json"


class RulesError(ValueError):
    """Brak pliku regul, zly JSON albo brak wymaganej wartosci."""


@dataclass(frozen=True)
class GameRules:
    """Reguly tylko do odczytu; `value("hero", "max_hp")` siega w glab JSON."""

    data: dict[str, Any]
    source_path: Path

    @classmethod
    def load(cls, path: str | Path | None = None) -> GameRules:
        source_path = Path(path) if path is not None else DEFAULT_RULES_PATH
        source_path = source_path.resolve()
        try:
            with source_path.open(encoding="utf-8") as handle:
                data = json.load(handle)
        except OSError as exc:
            raise RulesError(f"Cannot read rules file {source_path}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise RulesError(f"Invalid JSON in {source_path}: {exc}") from exc

        return cls(data=data, source_path=source_path)

    def value(self, *keys: str) -> Any:
        current: Any = self.data
        for key in keys:
            if not isinstance(current, dict) or key not in current:
                joined = ".".join(keys)
                raise RulesError(f"Missing rules value: {joined}")
            current = current[key]
        return current


def load_rules(path: str | Path | None = None) -> GameRules:
    """Domyslne reguly albo zgodny plik podany przez wywolujacego."""

    return GameRules.load(path)
