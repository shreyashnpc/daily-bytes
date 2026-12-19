"""Tests for demos/heavy_hitters.py: error bounds, budgets and both failure modes."""

import random
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "demos"))

from heavy_hitters import MisraGries, SpaceSaving, zipfian_stream  # noqa: E402


class MisraGriesBudgetTests(unittest.TestCase):
    def test_counter_budget_holds_at_every_step(self):
        sketch = MisraGries(k=8)
        rng = random.Random(11)
        for _ in range(500):
            sketch.add(f"key-{rng.randrange(40)}")
            self.assertLessEqual(len(sketch), sketch.capacity)

    def test_exact_when_alphabet_fits(self):
        sketch = MisraGries(k=10)
        stream = ["a", "b", "c", "a", "a", "b", "c", "c", "c", "c"]
        for item in stream:
            sketch.add(item)
        self.assertEqual(dict(sketch.top()), dict(Counter(stream)))

    def test_empty_sketch_reports_zero(self):
        sketch = MisraGries(k=4)
        self.assertEqual(sketch.estimate("anything"), 0)
        self.assertEqual(sketch.top(), [])
        self.assertEqual(sketch.seen, 0)
        self.assertEqual(sketch.error_bound, 0)


class MisraGriesBoundTests(unittest.TestCase):
    def test_never_overestimates(self):
        sketch = MisraGries(k=51)
        stream = zipfian_stream(5_000, 400, 1.1, seed=3)
        for item in stream:
            sketch.add(item)
        exact = Counter(stream)
        self.assertTrue(all(sketch.estimate(key) <= exact[key] for key in exact))

    def test_shortfall_never_exceeds_n_over_k(self):
        sketch = MisraGries(k=23)
        stream = zipfian_stream(3_000, 250, 0.9, seed=5)
        for item in stream:
            sketch.add(item)
        exact = Counter(stream)
        bound = sketch.error_bound
        for key in exact:
            shortfall = exact[key] - sketch.estimate(key)
            self.assertGreaterEqual(shortfall, 0, key)
            self.assertLessEqual(shortfall, bound, key)

    def test_every_key_above_threshold_is_held(self):
        sketch = MisraGries(k=10)
        stream = zipfian_stream(2_000, 200, 1.0, seed=9)
        for item in stream:
            sketch.add(item)
        threshold = sketch.seen // sketch.k
        heavy = [key for key, count in Counter(stream).items() if count > threshold]
        self.assertTrue(heavy)
        for key in heavy:
            self.assertGreater(sketch.estimate(key), 0, key)

    def test_counters_sum_to_at_most_events_seen(self):
        sketch = MisraGries(k=5)
        for item in zipfian_stream(400, 50, 0.8, seed=2):
            sketch.add(item)
        self.assertLessEqual(sum(sketch.counts.values()), sketch.seen)


class MisraGriesBehaviourTests(unittest.TestCase):
    def test_rare_key_can_be_dropped_entirely(self):
        # The documented failure mode: a lower bound of zero is still a bound.
        sketch = MisraGries(k=3)
        for item in ["rare"] + [f"noise-{i}" for i in range(40)]:
            sketch.add(item)
        self.assertEqual(sketch.estimate("rare"), 0)

    def test_heavy_key_survives_when_the_tail_is_short(self):
        sketch = MisraGries(k=51)
        for item in ["hot"] * 50 + [f"cold-{i}" for i in range(20)]:
            sketch.add(item)
        self.assertEqual(sketch.estimate("hot"), 50)

    def test_long_tail_drops_even_a_fifty_hit_key(self):
        # k=3 over 250 events puts the bound at 83, so 50 hits may read as zero:
        # Misra-Gries promises the bound, not the leaderboard.
        sketch = MisraGries(k=3)
        for item in ["hot"] * 50 + [f"cold-{i}" for i in range(200)]:
            sketch.add(item)
        self.assertEqual(sketch.estimate("hot"), 0)
        self.assertLessEqual(50, sketch.error_bound)

    def test_weighted_batches_match_hand_trace(self):
        sketch = MisraGries(k=3)
        for item, weight in (("a", 5), ("b", 3), ("c", 1), ("d", 4), ("d", 4)):
            sketch.add(item, weight)
        self.assertEqual(sketch.counts, {"d": 4})
        self.assertEqual(sketch.seen, 17)
        self.assertEqual(sketch.error_bound, 5)

    def test_top_is_sorted_and_limited(self):
        sketch = MisraGries(k=10)
        for item in ["x", "x", "y", "z", "z", "z"]:
            sketch.add(item)
        self.assertEqual([key for key, _ in sketch.top()], ["z", "x", "y"])
        self.assertEqual([key for key, _ in sketch.top(2)], ["z", "x"])

    def test_rejects_silly_arguments(self):
        with self.assertRaises(ValueError):
            MisraGries(k=1)
        with self.assertRaises(ValueError):
            MisraGries(k=4).add("x", 0)


class SpaceSavingTests(unittest.TestCase):
    def test_exact_when_alphabet_fits(self):
        sketch = SpaceSaving(k=10)
        stream = ["a", "b", "c", "a", "a", "b", "c", "c", "c", "c"]
        for item in stream:
            sketch.add(item)
        self.assertEqual(dict(sketch.top()), dict(Counter(stream)))

    def test_counter_budget_is_exactly_k(self):
        sketch = SpaceSaving(k=16)
        for item in zipfian_stream(2_000, 300, 1.0, seed=4):
            sketch.add(item)
            self.assertLessEqual(len(sketch), 16)
        self.assertEqual(len(sketch), 16)

    def test_newcomer_inherits_the_floor_plus_one(self):
        sketch = SpaceSaving(k=2)
        for item in ("a", "a", "b"):
            sketch.add(item)
        self.assertEqual(sketch.counts, {"a": 2, "b": 1})
        sketch.add("c")  # evicts b, the minimum
        self.assertEqual(sketch.counts, {"a": 2, "c": 2})
        self.assertEqual(sketch.evictions, 1)

    def test_counters_conserve_every_event(self):
        sketch = SpaceSaving(k=50)
        stream = zipfian_stream(4_000, 600, 1.1, seed=8)
        for item in stream:
            sketch.add(item)
        self.assertEqual(sum(sketch.counts.values()), sketch.seen)

    def test_held_key_is_never_underestimated(self):
        stream = zipfian_stream(8_000, 900, 1.1, seed=7)
        exact = Counter(stream)
        sketch = SpaceSaving(k=40)
        for item in stream:
            sketch.add(item)
        self.assertTrue(sketch.counts)
        for key, estimate in sketch.counts.items():
            self.assertGreaterEqual(estimate, exact[key], key)

    def test_returning_key_is_counted_from_the_floor(self):
        sketch = SpaceSaving(k=2)
        for item in ("a", "a", "a", "a", "a", "b", "b", "c", "b", "b"):
            sketch.add(item)
        self.assertEqual(sketch.counts, {"a": 5, "b": 5})
        # b appeared 4 times and is reported as 5: an overestimate, never a miss.
        self.assertGreaterEqual(sketch.estimate("b"), 4)

    def test_space_saving_keeps_more_of_the_head(self):
        stream = zipfian_stream(3_000, 500, 1.1, seed=6)
        exact = Counter(stream)
        truth = [key for key, _ in exact.most_common(10)]
        mg = MisraGries(k=51)
        ss = SpaceSaving(k=50)
        for item in stream:
            mg.add(item)
            ss.add(item)
        mg_kept = sum(1 for key in truth if mg.estimate(key) > 0)
        ss_kept = sum(1 for key in truth if ss.estimate(key) > 0)
        self.assertGreaterEqual(ss_kept, mg_kept)


if __name__ == "__main__":
    unittest.main()
