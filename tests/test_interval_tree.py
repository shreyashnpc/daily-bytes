"""Tests for demos/interval_tree.py: agreement with brute force, pruning, balance."""

import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "demos"))

from interval_tree import (  # noqa: E402
    IntervalTree,
    brute,
    make_meetings,
    make_short,
    make_wide,
    sweep_max_overlap,
)


def build(items, seed=0):
    tree = IntervalTree(seed=seed)
    for lo, hi, tag in items:
        tree.insert(lo, hi, tag)
    return tree


class TestAgreementWithBruteForce(unittest.TestCase):
    def test_random_windows_match_brute_force(self):
        rng = random.Random(5)
        items = make_short(rng, 400)
        tree = build(items)
        for _ in range(300):
            lo = rng.randrange(0, 99_000)
            hi = lo + rng.randrange(0, 60)
            got, _ = tree.overlaps(lo, hi)
            self.assertEqual(sorted(got), sorted(brute(items, lo, hi)))

    def test_wide_intervals_match_brute_force(self):
        rng = random.Random(6)
        items = make_wide(rng, 200)
        tree = build(items)
        for _ in range(200):
            lo = rng.randrange(0, 900)
            hi = lo + rng.randrange(0, 100)
            got, _ = tree.overlaps(lo, hi)
            self.assertEqual(sorted(got), sorted(brute(items, lo, hi)))

    def test_no_false_positives_only_real_overlaps(self):
        rng = random.Random(7)
        items = make_meetings(rng, 300)
        tree = build(items)
        pos = {tag: (lo, hi) for lo, hi, tag in items}
        for _ in range(200):
            lo = rng.randrange(0, 1400)
            hi = lo + rng.randrange(0, 30)
            got, _ = tree.overlaps(lo, hi)
            for tag in got:
                a, b = pos[tag]
                self.assertTrue(a <= hi and lo <= b, (tag, lo, hi))

    def test_stabbing_matches_brute_force(self):
        rng = random.Random(8)
        items = make_meetings(rng, 200)
        tree = build(items)
        for _ in range(300):
            p = rng.randrange(-10, 1500)
            got, _ = tree.stab(p)
            self.assertEqual(sorted(got), sorted(brute(items, p, p)))


class TestBoundaries(unittest.TestCase):
    def setUp(self):
        self.tree = IntervalTree(seed=1)
        for lo, hi in [(0, 5), (5, 9), (10, 10), (20, 30)]:
            self.tree.insert(lo, hi)

    def test_touching_intervals_share_the_endpoint(self):
        self.assertEqual(sorted(self.tree.stab(5)[0]), [(0, 5), (5, 9)])

    def test_point_interval_is_found_at_its_own_point(self):
        self.assertEqual(self.tree.stab(10)[0], [(10, 10)])

    def test_gap_finds_nothing(self):
        self.assertEqual(self.tree.stab(15)[0], [])

    def test_zero_width_query_is_allowed(self):
        self.assertEqual(sorted(self.tree.overlaps(7, 7)[0]), [(5, 9)])

    def test_inverted_insert_is_rejected(self):
        with self.assertRaises(ValueError):
            self.tree.insert(9, 4)

    def test_duplicate_intervals_are_kept_separately(self):
        tree = IntervalTree(seed=2)
        tree.insert(1, 4, "a")
        tree.insert(1, 4, "b")
        self.assertEqual(sorted(tree.overlaps(2, 2)[0]), ["a", "b"])
        self.assertEqual(len(tree), 2)

    def test_items_are_sorted_by_start(self):
        self.assertEqual([lo for lo, _, _ in self.tree.items()], [0, 5, 10, 20])


class TestAugmentationAndBalance(unittest.TestCase):
    def test_max_hi_invariant_random_order(self):
        rng = random.Random(11)
        tree = build(make_short(rng, 500))
        self.assertTrue(tree.check_augmentation())

    def test_max_hi_invariant_sorted_inserts(self):
        tree = IntervalTree(seed=3)
        for i in range(1000):
            tree.insert(i, i + 5, i)
        self.assertTrue(tree.check_augmentation())

    def test_sorted_inserts_stay_balanced(self):
        tree = IntervalTree(seed=4)
        for i in range(2000):
            tree.insert(i, i + 1, i)
        bound = 6 * math.log2(2000) + 10
        self.assertLess(tree.height(), bound)

    def test_reverse_sorted_inserts_stay_balanced(self):
        tree = IntervalTree(seed=5)
        for i in range(2000, 0, -1):
            tree.insert(i, i + 1, i)
        self.assertLess(tree.height(), 6 * math.log2(2000) + 10)

    def test_tree_shape_does_not_change_answers(self):
        rng = random.Random(12)
        items = make_short(rng, 300)
        a = build(items, seed=1)
        b = build(items, seed=2)
        for _ in range(100):
            lo = rng.randrange(0, 99_000)
            got_a, _ = a.overlaps(lo, lo + 25)
            got_b, _ = b.overlaps(lo, lo + 25)
            self.assertEqual(sorted(got_a), sorted(got_b))


class TestPruning(unittest.TestCase):
    def test_short_intervals_skip_most_of_the_tree(self):
        rng = random.Random(21)
        items = make_short(rng, 800)
        tree = build(items)
        qrng = random.Random(22)
        visited = 0
        trials = 200
        for _ in range(trials):
            lo = qrng.randrange(0, 99_000)
            visited += tree.overlaps(lo, lo + 40)[1]
        self.assertLess(visited / trials, len(items) * 0.1)

    def test_wide_intervals_visit_more_than_short_ones(self):
        rng = random.Random(23)
        short = build(make_short(rng, 500))
        wide = build(make_wide(rng, 500))

        def walk(tree, span):
            qrng = random.Random(24)
            total = 0
            for _ in range(100):
                lo = qrng.randrange(0, span - 50)
                total += tree.overlaps(lo, lo + 40)[1]
            return total / 100

        self.assertGreater(walk(wide, 1000), walk(short, 100_000))

    def test_every_visited_node_was_allowed_by_a_bound(self):
        # A query that cannot overlap anything still walks the spine of the
        # tree, never the whole thing: [huge, huge+1] must stay shallow.
        tree = IntervalTree(seed=6)
        for i in range(500):
            tree.insert(i, i + 1, i)
        got, visited = tree.overlaps(10_000, 10_001)
        self.assertEqual(got, [])
        self.assertLess(visited, tree.height() + 1)


class TestSweepLine(unittest.TestCase):
    def test_tree_stabbing_agrees_with_sweep_line(self):
        rng = random.Random(31)
        for maker in (make_short, make_meetings):
            items = maker(rng, 200)
            tree = build(items)
            peak = 0
            for lo, _, _ in items:
                peak = max(peak, len(tree.stab(lo)[0]))
            self.assertEqual(peak, sweep_max_overlap(items))

    def test_nested_intervals_count_together(self):
        items = [(0, 100, "a"), (10, 90, "b"), (20, 30, "c")]
        tree = build(items)
        self.assertEqual(len(tree.stab(25)[0]), 3)
        self.assertEqual(sweep_max_overlap(items), 3)


if __name__ == "__main__":
    unittest.main()
