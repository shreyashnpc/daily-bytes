"""Tests for demos/skip_list.py: does the lane structure hold up?"""

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "demos"))

from skip_list import SkipList  # noqa: E402


class TestSkipListAgainstDict(unittest.TestCase):
    def test_random_operations_match_a_dict(self):
        rng = random.Random(3)
        skip = SkipList(p=0.5, seed=3)
        model = {}
        for step in range(3000):
            key = rng.randrange(400)
            if rng.random() < 0.65:
                value = step
                self.assertEqual(skip.put(key, value), key not in model)
                model[key] = value
            else:
                self.assertEqual(skip.delete(key), key in model)
                model.pop(key, None)
            if step % 250 == 0:
                self.assertEqual(list(skip), sorted(model))
                for probe in (rng.randrange(400) for _ in range(50)):
                    self.assertEqual(skip.get(probe), model.get(probe))
        self.assertEqual(list(skip), sorted(model))
        self.assertEqual(dict(skip.items()), model)
        self.assertEqual(len(skip), len(model))

    def test_duplicate_put_updates_instead_of_duplicating(self):
        skip = SkipList(seed=1)
        self.assertTrue(skip.put("a", 1))
        self.assertFalse(skip.put("a", 2))
        self.assertEqual(skip.get("a"), 2)
        self.assertEqual(len(skip), 1)

    def test_missing_keys(self):
        skip = SkipList(seed=2)
        for key in range(100):
            skip.put(key)
        for key in (100, 1000, -1):
            self.assertFalse(skip.probe(key)[0])
            self.assertIsNone(skip.get(key))
            self.assertFalse(skip.delete(key))
        self.assertEqual(len(skip), 100)

    def test_empty_list(self):
        skip = SkipList()
        self.assertEqual(len(skip), 0)
        self.assertEqual(list(skip), [])
        self.assertFalse(skip.probe(1)[0])
        self.assertFalse(skip.delete(1))


class TestSkipListStructure(unittest.TestCase):
    def test_levels_are_geometric(self):
        n = 4096
        skip = SkipList(p=0.5, seed=5)
        for key in range(n):
            skip.put(key)
        counts = skip.level_counts()
        self.assertEqual(counts[0], n)
        # With p=0.5 roughly half the nodes should reach level 2; a wide band
        # keeps the test honest without pinning one lucky run.
        self.assertGreater(counts[1], n * 0.40)
        self.assertLess(counts[1], n * 0.60)
        for level in range(1, len(counts)):
            self.assertLessEqual(counts[level], counts[level - 1])
        for key in range(n):
            self.assertTrue(skip.probe(key)[0])

    def test_no_node_exceeds_max_level(self):
        skip = SkipList(p=0.99, max_level=3, seed=6)
        for key in range(200):
            skip.put(key)
        self.assertLessEqual(len(skip.level_counts()), 3)

    def test_search_is_sublinear(self):
        n = 4096
        skip = SkipList(p=0.5, seed=8)
        for key in range(n):
            skip.put(key)
        hops = [skip.probe(key)[1] for key in range(0, n, 37)]
        average = sum(hops) / len(hops)
        # A linear scan averages n/2; keep a generous ceiling so the test
        # fails only if the lanes stop working.
        self.assertLess(average, n / 16)

    def test_lowest_lane_holds_every_key_in_order(self):
        skip = SkipList(p=0.7, seed=9)
        keys = list(range(200))
        random.Random(9).shuffle(keys)
        for key in keys:
            skip.put(key)
        self.assertEqual(list(skip), list(range(200)))


if __name__ == "__main__":
    unittest.main()
