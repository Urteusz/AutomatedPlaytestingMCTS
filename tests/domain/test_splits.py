import random
import unittest

from src.minidungeons.domain.engine import generated_seed
from src.minidungeons.domain.splits import (
    RESERVED,
    TEST_MAPS,
    TRAIN_MAPS,
    test_generated_maps,
    training_seed,
    validation_maps,
)


class SplitTests(unittest.TestCase):
    def test_benchmark_maps_are_split_without_overlap(self) -> None:
        self.assertFalse(set(TRAIN_MAPS) & set(TEST_MAPS))
        self.assertEqual(len(TRAIN_MAPS) + len(TEST_MAPS), 11)

    def test_generated_sets_are_disjoint_and_reserved(self) -> None:
        validation = set(validation_maps(1000))
        test = set(test_generated_maps(1000))
        self.assertFalse(validation & test)
        rng = random.Random(0)
        drawn = {training_seed(rng) for _ in range(10_000)}
        self.assertGreaterEqual(min(drawn), RESERVED)
        reserved = {generated_seed(name) for name in validation | test}
        self.assertTrue(all(seed < RESERVED for seed in reserved))


if __name__ == "__main__":
    unittest.main()
