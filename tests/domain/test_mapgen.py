import json
import unittest

from src.minidungeons.domain.engine import (
    PORTAL_PAIRS_PATH,
    MiniDungeon,
    generated_seed,
    read_map,
)
from src.minidungeons.domain.mapgen import generate
from src.minidungeons.infrastructure.paths import MD2_BENCHMARK_DIR


class ReadMapTests(unittest.TestCase):
    def test_gen_name_is_the_generator_map(self) -> None:
        self.assertEqual(read_map("gen7"), generate(7))
        self.assertEqual(generated_seed("gen7"), 7)

    def test_benchmark_file_with_its_portals(self) -> None:
        path = MD2_BENCHMARK_DIR / "map01.txt"
        rows, pairs = read_map(path)
        lines = path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(rows, [line for line in lines if line.strip()])
        portals = json.loads(PORTAL_PAIRS_PATH.read_text(encoding="utf-8"))["maps"]["map01"]
        self.assertEqual(pairs, [(tuple(a), tuple(b)) for a, b in portals])
        self.assertIsNone(generated_seed(path))
        self.assertIsNone(generated_seed("map01"))

    def test_no_monster_next_to_the_entrance(self) -> None:
        for seed in range(300):
            rows = generate(seed)[0]
            r, c = next(
                (r, c) for r, line in enumerate(rows) for c, ch in enumerate(line) if ch == "E"
            )
            near = {rows[r + dr][c + dc] for dr in (-1, 0, 1) for dc in (-1, 0, 1)}
            self.assertFalse(near & set("Mgwbo"), seed)

    def test_engine_plays_a_generated_map_with_its_portals(self) -> None:
        seed = next(seed for seed in range(50) if generate(seed)[1])
        rows, pairs = generate(seed)
        game = MiniDungeon(f"gen{seed}")
        self.assertEqual(game.map_path.stem, f"gen{seed}")
        self.assertEqual((game.height, game.width), (len(rows), len(rows[0])))
        first, second = pairs[0]
        self.assertEqual(game.portal_links[first], second)
        self.assertTrue(game.legal_actions())


if __name__ == "__main__":
    unittest.main()
