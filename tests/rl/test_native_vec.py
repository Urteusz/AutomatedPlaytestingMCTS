from __future__ import annotations

import unittest
from functools import partial

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv

from minidungeons.domain.personas import PERSONA_NAMES
from minidungeons.rl.env import MiniDungeonsEnv

try:
    from minidungeons.rl.native_vec import NativeVecEnv
except ImportError:  # port C++ niezbudowany (`run.py natywny-build`)
    NativeVecEnv = None

BENCHMARK = tuple(f"map{index:02d}" for index in range(1, 12))
TRAINING = {"win_bonus": 1.0, "max_wait": 4, "shield": 2, "augment": True, "generated": 0.5}


@unittest.skipIf(NativeVecEnv is None, "brak portu C++")
class NativeVecEnvTests(unittest.TestCase):
    """Ta sama gra krok po kroku w obu silnikach, na losowych akcjach z maski."""

    def assert_same_game(self, persona: str, steps: int = 400, count: int = 3, seed: int = 0,
                         **options) -> int:
        make = partial(MiniDungeonsEnv, persona, BENCHMARK, **options)
        python, native = DummyVecEnv([make] * count), NativeVecEnv(count, persona, BENCHMARK,
                                                                   **options)
        python.seed(seed)
        native.seed(seed)
        np.testing.assert_array_equal(python.reset(), native.reset())
        rng = np.random.default_rng(seed)
        finished = 0
        for _ in range(steps):
            masks = np.stack(python.env_method("action_masks"))
            np.testing.assert_array_equal(masks, np.stack(native.env_method("action_masks")))
            actions = np.array([rng.choice(np.flatnonzero(mask)) for mask in masks])
            expected, rewards, dones, infos = python.step(actions)
            observations, native_rewards, native_dones, native_infos = native.step(actions)
            np.testing.assert_array_equal(expected, observations)
            np.testing.assert_array_equal(rewards, native_rewards.astype(np.float32))
            np.testing.assert_array_equal(dones, native_dones)
            for index in np.flatnonzero(dones):
                finished += 1
                left, right = infos[index], native_infos[index]
                for key in ("map", "utility", "win", "died", "turns", "TimeLimit.truncated",
                            "model_steps"):
                    self.assertEqual(left[key], right[key], key)
                np.testing.assert_array_equal(left["terminal_observation"],
                                              right["terminal_observation"])
        return finished

    def test_training_options_for_every_persona(self) -> None:
        for seed, persona in enumerate(PERSONA_NAMES):
            with self.subTest(persona=persona):
                self.assertGreater(self.assert_same_game(persona, seed=seed, **TRAINING), 0)

    def test_persona_bonus(self) -> None:
        self.assert_same_game("completionist", seed=7, bonus="persona", **TRAINING)

    def test_without_masks_and_with_portals_in_pe(self) -> None:
        self.assert_same_game("runner", seed=8, pe_portals="on", ic_mode="combined")

    def test_truncation(self) -> None:
        self.assertGreater(self.assert_same_game("runner", steps=60, seed=9, max_steps=12,
                                                 max_wait=0), 0)

    def test_compass_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            NativeVecEnv(1, "runner", compass=True)


if __name__ == "__main__":
    unittest.main()
