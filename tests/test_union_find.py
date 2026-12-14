"""Unit tests for demos/union_find.py: invariants, sizes, cycles, MST basics."""

import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "demos"))

from union_find import DisjointSet, mst_weight, redundant_edges  # noqa: E402


class InitTests(unittest.TestCase):
    def test_empty(self):
        dsu = DisjointSet(0)
        self.assertEqual(len(dsu), 0)
        self.assertEqual(dsu.components, 0)
        self.assertEqual(dsu.component_sizes(), [])

    def test_singletons(self):
        dsu = DisjointSet(5)
        self.assertEqual(dsu.components, 5)
        self.assertEqual([dsu.find(i) for i in range(5)], list(range(5)))
        self.assertEqual(dsu.component_sizes(), [1, 1, 1, 1, 1])

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            DisjointSet(-1)

    def test_out_of_range(self):
        dsu = DisjointSet(3)
        for bad in (-1, 3, 99):
            with self.assertRaises(IndexError):
                dsu.find(bad)
            with self.assertRaises(IndexError):
                dsu.union(0, bad)
        with self.assertRaises(TypeError):
            dsu.find("0")


class UnionTests(unittest.TestCase):
    def test_union_merges(self):
        dsu = DisjointSet(4)
        self.assertTrue(dsu.union(0, 1))
        self.assertEqual(dsu.components, 3)
        self.assertTrue(dsu.connected(0, 1))
        self.assertFalse(dsu.connected(0, 2))

    def test_repeat_union_is_noop(self):
        dsu = DisjointSet(4)
        dsu.union(0, 1)
        self.assertFalse(dsu.union(1, 0))
        self.assertEqual(dsu.components, 3)

    def test_transitivity(self):
        dsu = DisjointSet(4)
        dsu.union(0, 1)
        dsu.union(1, 2)
        self.assertTrue(dsu.connected(0, 2))
        self.assertEqual(dsu.find(0), dsu.find(2))

    def test_sizes_sorted_and_groups(self):
        dsu = DisjointSet(6)
        dsu.union(0, 1)
        dsu.union(1, 2)
        dsu.union(4, 5)
        self.assertEqual(dsu.component_sizes(), [3, 2, 1])
        groups = dsu.groups()
        self.assertEqual(len(groups), 3)
        members = sorted(sorted(g) for g in groups.values())
        self.assertEqual(members, [[0, 1, 2], [3], [4, 5]])

    def test_bigger_set_stays_root(self):
        dsu = DisjointSet(5)
        dsu.union(0, 1)
        dsu.union(0, 2)
        dsu.union(3, 4)
        self.assertTrue(dsu.connected(0, 2))
        self.assertEqual(dsu.find(2), 0)  # 3-node set absorbs the 2-node set
        dsu.union(1, 3)
        self.assertEqual(dsu.find(4), 0)


class FlatteningTests(unittest.TestCase):
    def test_chain_collapses_to_single_root(self):
        n = 1024
        dsu = DisjointSet(n)
        for i in range(n - 1):
            dsu.union(i, i + 1)
        self.assertEqual(dsu.components, 1)
        roots = {dsu.find(i) for i in range(n)}
        self.assertEqual(len(roots), 1)

    def test_depth_bounded_by_log2(self):
        rng = random.Random(7)
        n = 2000
        dsu = DisjointSet(n)
        for _ in range(n - 1):
            dsu.union(rng.randrange(n), rng.randrange(n))
        deepest = max(dsu.depth(i) for i in range(n))
        self.assertLessEqual(deepest, math.ceil(math.log2(n)) + 1)

    def test_find_flattens_path(self):
        dsu = DisjointSet(8)
        for i in range(7):
            dsu.union(i, i + 1)
        self.assertGreaterEqual(max(dsu.depth(i) for i in range(8)), 1)
        for i in range(8):
            dsu.find(i)
        self.assertLessEqual(max(dsu.depth(i) for i in range(8)), 1)


class RedundantEdgeTests(unittest.TestCase):
    def test_cycle_detected_in_order(self):
        edges = [(0, 1), (1, 2), (0, 2), (2, 3)]
        self.assertEqual(redundant_edges(4, edges), [(0, 2)])

    def test_tree_has_none(self):
        self.assertEqual(redundant_edges(4, [(0, 1), (1, 2), (2, 3)]), [])

    def test_parallel_edges(self):
        self.assertEqual(redundant_edges(2, [(0, 1), (0, 1)]), [(0, 1)])


class MSTTests(unittest.TestCase):
    GRAPH = [
        (0, 1, 4), (0, 2, 1), (2, 1, 2), (1, 3, 5),
        (2, 3, 8), (3, 4, 3), (2, 4, 7),
    ]

    def test_known_weight(self):
        total, chosen = mst_weight(5, self.GRAPH)
        self.assertEqual(total, 11)
        self.assertEqual(len(chosen), 4)

    def test_forest_when_disconnected(self):
        graph = [(0, 1, 1), (2, 3, 2), (3, 4, 3)]
        total, chosen = mst_weight(5, graph)
        self.assertEqual(total, 6)
        self.assertEqual(len(chosen), 3)

    def test_no_edges(self):
        self.assertEqual(mst_weight(3, []), (0, []))

    def test_empty_graph(self):
        self.assertEqual(mst_weight(0, []), (0, []))


if __name__ == "__main__":
    unittest.main()
