"""Odtwarzacz partii agentow (UCB1, GP, PPO) ze sladow `*_paths.jsonl`.

Silnik jest deterministyczny, wiec zapisane akcje odtwarzaja partie co do tury.
Kilka `--results` naraz pozwala przelaczac agentow na tej samej mapie i probie;
bez `--results` brane sa UCB1, GP i PPO z data/results.

    python -m src.minidungeons.frontend.replay --map map08
"""

from __future__ import annotations

import argparse
from pathlib import Path

from minidungeons.domain import Action, MiniDungeon
from minidungeons.domain.personas import PERSONA_NAMES
from minidungeons.frontend.game_loop import describe_event
from minidungeons.frontend.heatmap import Dataset
from minidungeons.infrastructure.paths import MD2_BENCHMARK_DIR

TICK_OF_EVENT = {"monster_slain": "kill", "treasure": "treasure", "potion": "potion"}


def parse_action(token: str) -> Action:
    kind, _, value = token.partition(":")
    return Action.move(value) if kind == "move" else Action.throw(int(value))


class Agent:
    """Slady jednego pliku wynikow; bez pliku (`dataset=None`) agent nie ma partii."""

    def __init__(self, name: str, dataset: Dataset | None) -> None:
        self.name = name
        self.dataset = dataset
        records = dataset.records if dataset else []
        self.traces = {(t["persona"], t["map"], int(t["trial"])): t for t in records}

    def trials(self, persona: str, map_name: str) -> list[int]:
        return sorted(trial for p, m, trial in self.traces if p == persona and m == map_name)


class Replay:
    """Jedna partia: akcje, stan po `cursor` akcjach, a do tego cala partia odegrana raz
    przy wczytaniu - slad bohatera, znaczniki zdarzen na osi czasu i dziennik."""

    def __init__(self, agents: list[Agent], persona: str, map_name: str, trial: int) -> None:
        self.agents, self.agent = agents, 0
        self.persona, self.map_name, self.trial = persona, map_name, trial
        self.env: MiniDungeon | None = None
        self.actions: list[Action] = []
        self.cursor = 0
        self.load()

    @property
    def key(self) -> tuple[str, str, int]:
        return self.persona, self.map_name, self.trial

    def load(self) -> None:
        trace = self.agents[self.agent].traces.get(self.key)
        if self.env is None or self.env.map_path.stem != self.map_name:
            self.env = MiniDungeon(MD2_BENCHMARK_DIR / f"{self.map_name}.txt")
        self.actions = [parse_action(a) for a in trace["actions"]] if trace else []
        self.env.reset()
        self.path = [self.env.hero_position]
        self.ticks: list[tuple[int, str]] = []
        self.entries: list[tuple[int, str, str, tuple | None]] = []
        for turn, action in enumerate(self.actions, start=1):
            _, info = self.env.step(action)
            self.path.append(self.env.hero_position)
            for event in info["events"]:
                tick = TICK_OF_EVENT.get(event.get("type"))
                if event.get("type") == "teleport" and event.get("actor") == "hero":
                    tick = "portal"
                if tick:
                    self.ticks.append((turn, tick))
                described = describe_event(event)
                if described and (not self.entries or self.entries[-1][:2] != (turn, described[0])):
                    self.entries.append((turn, *described))
        self.outcome = ("win" if self.env.outcome == "exit" else
                        "death" if self.env.metrics.died else "limit")
        self.seek(0)

    def seek(self, cursor: int) -> None:
        self.env.reset()
        self.cursor = max(0, min(cursor, len(self.actions)))
        for action in self.actions[:self.cursor]:
            self.env.step(action)

    def advance(self) -> None:
        if self.cursor < len(self.actions) and not self.env.done:
            self.env.step(self.actions[self.cursor])
            self.cursor += 1

    def cycle(self, attribute: str, options: list, step: int = 1) -> None:
        current = getattr(self, attribute)
        index = options.index(current) if current in options else -1
        setattr(self, attribute, options[(index + step) % len(options)])
        self.load()

    def pick(self, attribute: str, value) -> None:
        setattr(self, attribute, value)
        self.load()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", nargs="+", type=Path, default=None)
    parser.add_argument("--persona", choices=PERSONA_NAMES, default="runner")
    parser.add_argument("--map", default="map08")
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("--speed", type=float, default=6.0, help="ruchy na sekunde")
    parser.add_argument("--tile-size", type=int, default=None)
    args = parser.parse_args(argv)
    from minidungeons.frontend import game_loop as board
    from minidungeons.frontend.app import run_app

    if args.tile_size:
        board.set_block_size(args.tile_size)
    run_app("replay", results=args.results, map_name=args.map, persona=args.persona,
            trial=args.trial, speed=args.speed)


if __name__ == "__main__":
    main()
