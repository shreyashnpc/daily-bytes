"""Tests for demos/hyperloglog.py: rank bounds, accuracy, merge, corrections."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "demos"))

from hyperloglog import HASH_BITS, HyperLogLog, hash64  # noqa: E402


def keys(count, prefix="user"):
    return [f"{prefix}-{i}" for i in range(count)]


def relative_error(estimate, actual):
    return abs(estimate - actual) / actual


class RankTests(unittest.TestCase):
    def test_rank_never_leaves_the_window(self):
        # p bits pick the register, so the longest possible zero run is 64 - p
        # and the largest legal rank is 64 - p + 1.
        for p in (4, 8, 14, 18):
            sketch = HyperLogLog(precision=p)
            for i in range(500):
                index, rank = sketch._index_and_rank(f"k-{i}")
                self.assertLess(index, sketch.size)
                self.assertGreaterEqual(rank, 1)
                self.assertLessEqual(rank, HASH_BITS - p + 1)

    def test_index_is_spread_over_the_register_array(self):
        sketch = HyperLogLog(precision=6)
        sketch.update(keys(2000))
        # 2,000 keys into 64 registers: every register should see traffic.
        self.assertEqual(sketch.registers.count(0), 0)

    def test_hash_separates_types(self):
        self.assertNotEqual(hash64(1), hash64("1"))
        self.assertEqual(hash64("abc"), hash64("abc"))


class CountingTests(unittest.TestCase):
    def test_empty_sketch_counts_nothing(self):
        self.assertEqual(HyperLogLog(precision=12).estimate(), 0)
        self.assertEqual(len(HyperLogLog(precision=12)), 0)

    def test_duplicates_are_no_ops(self):
        sketch = HyperLogLog(precision=12)
        sketch.update(keys(5000))
        first = sketch.estimate()
        registers = bytes(sketch.registers)
        sketch.update(keys(5000))
        self.assertEqual(sketch.estimate(), first)
        self.assertEqual(bytes(sketch.registers), registers)

    def test_linear_counting_wins_below_the_crossover(self):
        # 80 keys into 256 registers: the raw harmonic mean says ~224, linear
        # counting says ~80. The corrected estimate has to be the close one.
        sketch = HyperLogLog(precision=8)
        sketch.update(keys(80))
        self.assertGreater(sketch.raw_estimate(), 150)
        self.assertLess(relative_error(sketch.estimate(), 80), 0.05)

    def test_accuracy_at_the_documented_precisions(self):
        cases = ((10, 10_000, 0.05), (12, 10_000, 0.03), (14, 100_000, 0.02))
        for p, n, tolerance in cases:
            with self.subTest(precision=p, n=n):
                sketch = HyperLogLog(precision=p)
                sketch.update(keys(n))
                self.assertLess(relative_error(sketch.estimate(), n), tolerance)

    def test_measurement_is_deterministic(self):
        a = HyperLogLog(precision=10)
        b = HyperLogLog(precision=10)
        a.update(keys(3000))
        for key in reversed(keys(3000)):
            b.add(key)
        self.assertEqual(a.registers, b.registers)

    def test_packed_memory_matches_the_documented_budget(self):
        self.assertEqual(HyperLogLog(precision=12).memory_bytes, 3072)
        self.assertEqual(HyperLogLog(precision=14).memory_bytes, 12288)


class MergeTests(unittest.TestCase):
    def test_merge_is_exact_for_overlapping_sets(self):
        left = HyperLogLog(precision=12)
        right = HyperLogLog(precision=12)
        left.update(keys(40_000))
        right.update(keys(50_000)[30_000:])  # 10,000 shared + 20,000 new
        merged = HyperLogLog(precision=12).merge(left).merge(right)

        whole = HyperLogLog(precision=12)
        whole.update(keys(50_000))
        self.assertEqual(merged.registers, whole.registers)
        self.assertLess(relative_error(merged.estimate(), 50_000), 0.02)

    def test_merge_does_not_touch_the_source(self):
        left = HyperLogLog(precision=10)
        right = HyperLogLog(precision=10)
        left.update(keys(1000, prefix="a"))
        right.update(keys(1000, prefix="b"))
        before = bytes(left.registers)
        merged = HyperLogLog(precision=10).merge(left)
        merged.merge(right)
        self.assertEqual(bytes(left.registers), before)
        self.assertLess(relative_error(merged.estimate(), 2000), 0.05)

    def test_merging_disjoint_halves_doubles_the_count(self):
        merged = HyperLogLog(precision=12)
        for prefix in ("a", "b"):
            part = HyperLogLog(precision=12)
            part.update(keys(25_000, prefix=prefix))
            merged.merge(part)
        self.assertLess(relative_error(merged.estimate(), 50_000), 0.02)

    def test_precision_mismatch_is_refused(self):
        with self.assertRaises(ValueError):
            HyperLogLog(precision=10).merge(HyperLogLog(precision=12))

    def test_precision_is_validated(self):
        for p in (3, 19):
            with self.assertRaises(ValueError):
                HyperLogLog(precision=p)


if __name__ == "__main__":
    unittest.main()
