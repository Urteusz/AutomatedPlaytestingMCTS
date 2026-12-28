"""Srodowisko wektorowe PPO na silniku C++ (`native/src/rl_env.hpp`), w jednym procesie.

Dla tego samego ziarna i akcji daje te same mapy, obserwacje, maski i nagrody co
`MiniDungeonsEnv` w `LightSubprocVecEnv` - pilnuje tego `tests/rl/test_native_vec.py`.
Nie obsluguje kompasu ani wariantow regul; te graja w silniku Pythona.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import gymnasium as gym
import mdnative
import numpy as np
from gymnasium.utils import seeding
from stable_baselines3.common.vec_env import VecEnv

from minidungeons.domain.gp_fitness import TRAINING_MAP_NAMES
from minidungeons.domain.md2_search import STANDARD
from minidungeons.rl.env import (
    CHANNELS,
    EGO,
    MOVE_ACTIONS,
    PERSONA_METRIC,
    TOP,
    draw_map_name,
    map_layout,
)


@lru_cache(maxsize=256)
def _level(name: str, pe_portals: str):
    return mdnative.make_level(*map_layout(name), pe_portals)


class NativeVecEnv(VecEnv):
    def __init__(
        self,
        count: int,
        persona: str,
        maps: tuple[str, ...] = TRAINING_MAP_NAMES,
        *,
        max_steps: int = 500,
        pe_portals: str = STANDARD["pe_portals"],
        ic_mode: str = STANDARD["ic_mode"],
        win_bonus: float = 0.0,
        bonus: str = "flat",
        augment: bool = False,
        max_wait: int | None = None,
        shield: int = 0,
        compass: bool = False,
        generated: float = 0.0,
    ) -> None:
        if compass:
            raise ValueError("silnik C++ nie ma kanalow kompasu; uzyj silnika Pythona")
        actions = MOVE_ACTIONS + EGO * EGO
        shape = (len(CHANNELS), EGO, EGO)
        super().__init__(count, gym.spaces.Box(0, TOP, shape=shape, dtype=np.uint8),
                         gym.spaces.Discrete(actions))
        weights, death_penalty, _ = mdnative.persona_spec(persona)
        metric = PERSONA_METRIC.get(persona) if bonus == "persona" else None
        self.batch = mdnative.md2native.RlBatch(
            count, weights, death_penalty,
            utility_pe=mdnative.UTILITY_PE["normalized"], ic_mode=mdnative.IC_MODES[ic_mode],
            bonus_metric=mdnative.METRIC_IDS[metric] if metric else -1,
            win_bonus=win_bonus, max_steps=max_steps,
            max_wait=-1 if max_wait is None else max_wait, shield=shield,
        )
        self.map_names = tuple(maps)
        self.pe_portals = pe_portals
        self.generated = generated
        self.augment = augment
        self.names = [""] * count
        self.rngs = [seeding.np_random(None)[0] for _ in range(count)]
        self.masks = np.zeros((count, actions), dtype=bool)

    def _reset_one(self, index: int, observations: np.ndarray, masks: np.ndarray) -> None:
        name = draw_map_name(self.rngs[index], self.map_names, generated=self.generated,
                             augment=self.augment)
        self.names[index] = name
        self.batch.reset(index, _level(name, self.pe_portals), observations, masks)

    def reset(self) -> np.ndarray:
        observations = np.empty((self.num_envs, *self.observation_space.shape), dtype=np.uint8)
        masks = np.empty_like(self.masks)
        for index, seed in enumerate(self._seeds):
            if seed is not None:
                self.rngs[index] = seeding.np_random(seed)[0]
            self._reset_one(index, observations, masks)
        self.masks = masks
        self._reset_seeds()
        self._reset_options()
        return observations

    def step_async(self, actions: np.ndarray) -> None:
        self.actions = actions

    def step_wait(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        observations, masks, rewards, terminated, truncated = self.batch.step(
            [int(action) for action in self.actions])
        dones = terminated | truncated
        infos: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]
        for index in map(int, np.flatnonzero(dones)):
            infos[index] = {
                "map": self.names[index],
                **self.batch.info(index),
                "TimeLimit.truncated": bool(truncated[index]),
                "terminal_observation": observations[index].copy(),
            }
            self._reset_one(index, observations, masks)
        self.masks = masks
        return observations, rewards, dones, infos

    def env_method(self, method_name: str, *args, indices=None, **kwargs) -> Sequence[Any]:
        if method_name != "action_masks":
            raise AttributeError(f"NativeVecEnv nie ma metody {method_name!r}")
        return [self.masks[index] for index in self._get_indices(indices)]

    def has_attr(self, attr_name: str) -> bool:
        return attr_name == "action_masks"

    def get_attr(self, attr_name: str, indices=None) -> list[Any]:
        if attr_name == "action_masks":  # MaskablePPO sprawdza tylko, czy maski sa
            return [self.env_method] * len(list(self._get_indices(indices)))
        if attr_name == "render_mode":
            return [None] * len(list(self._get_indices(indices)))
        raise AttributeError(attr_name)

    def set_attr(self, attr_name: str, value: Any, indices=None) -> None:
        raise AttributeError(attr_name)

    def env_is_wrapped(self, wrapper_class, indices=None) -> list[bool]:
        return [False] * len(list(self._get_indices(indices)))

    def close(self) -> None:
        pass
