"""Tests for demos/percolation.py: edge probabilities, determinism, threshold."""

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "demos"))

from percolation import Lattice, estimate_threshold  # noqa: E402
from union_find import DisjointSet  # noqa: E402


class LatticeTests(unittest.TestCase):
    def test_full_lattice_percolates(self):
        for n in (1, 2, 5, 12):
            self.assertTrue(Lattice(n, 1.0, random.Random(n)).percolates())

    def test_empty_lattice_never_percolates(self):
        self.assertFalse(Lattice(8, 0.0, random.Random(1)).percolates())

    def test_sparse_lattice_below_threshold(self):
        for seed in range(5):
            self.assertFalse(Lattice(20, 0.2, random.Random(seed)).percolates())

    def test_dense_lattice_above_threshold(self):
        for seed in range(5):
            self.assertTrue(Lattice(20, 0.85, random.Random(seed)).percolates())

    def test_deterministic_for_seed(self):
        a = Lattice(15, 0.55, random.Random(42))
        b = Lattice(15, 0.55, random.Random(42))
        self.assertEqual(a.percolates(), b.percolates())
        self.assertEqual(a.open_site, b.open_site)

    def test_open_fraction_tracks_p(self):
        n = 40
        p = 0.6
        open_count = sum(sum(row) for row in Lattice(n, p, random.Random(7)).open_site)
        self.assertAlmostEqual(open_count / (n * n), p, delta=0.06)

    def test_largest_cluster_bounds(self):
        n = 10
        self.assertEqual(Lattice(n, 1.0, random.Random(1)).largest_cluster(), n * n)
        sparse = Lattice(n, 0.3, random.Random(2)).largest_cluster()
        self.assertGreater(sparse, 0)
        self.assertLessEqual(sparse, n * n)

    def test_largest_cluster_is_a_real_component(self):
        n = 9
        lat = Lattice(n, 0.6, random.Random(11))
        biggest = lat.largest_cluster()
        counts = {}
        for site in range(n * n):
            root = lat.dsu.find(site)
            counts[root] = counts.get(root, 0) + 1
        self.assertEqual(max(counts.values()), biggest)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            Lattice(0, 0.5, random.Random(0))
        with self.assertRaises(ValueError):
            Lattice(5, -0.1, random.Random(0))
        with self.assertRaises(ValueError):
            Lattice(5, 1.5, random.Random(0))


class ThresholdTests(unittest.TestCase):
    def test_estimate_near_known_threshold(self):
        est, trace = estimate_threshold(28, 40, random.Random(2026), rounds=10)
        self.assertGreaterEqual(est, 0.50)
        self.assertLessEqual(est, 0.68)
        self.assertEqual(len(trace), 10)
        for p, rate in trace:
            self.assertGreaterEqual(p, 0.3)
            self.assertLessEqual(p, 0.8)
            self.assertGreaterEqual(rate, 0.0)
            self.assertLessEqual(rate, 1.0)

    def test_used_the_shared_dsu(self):
        lat = Lattice(4, 1.0, random.Random(0))
        self.assertIsInstance(lat.dsu, DisjointSet)
        self.assertTrue(lat.percolates())


if __name__ == "__main__":
    unittest.main()
