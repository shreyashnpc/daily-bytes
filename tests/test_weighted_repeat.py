"""Tests for demos/weighted_repeat.py: the duplication shortcut's arithmetic."""

import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "demos"))

from reservoir import exact_marginals, reservoir_sample  # noqa: E402
from weighted_repeat import dupe_marginal, expand  # noqa: E402


class ExpandTests(unittest.TestCase):
    def test_integer_weights_become_slots(self):
        self.assertEqual(expand([("a", 1), ("b", 3)]), ["a", "b", "b", "b"])

    def test_fractional_weight_is_rejected_not_rounded(self):
        with self.assertRaises(ValueError):
            expand([("a", 1.5)])

    def test_zero_weight_is_rejected(self):
        with self.assertRaises(ValueError):
            expand([("a", 0)])


class MarginalTests(unittest.TestCase):
    def test_marginals_sum_below_k_when_an_item_fills_two_slots(self):
        weights = [1, 2, 3, 4, 10]
        marginals = dupe_marginal(weights, 2)
        self.assertLess(sum(marginals), 2)
        self.assertAlmostEqual(sum(marginals), 1.7105, places=4)

    def test_duplication_is_not_plackett_luce(self):
        weights = [1, 2, 3, 4, 10]
        dupe = dupe_marginal(weights, 2)
        pl = exact_marginals(weights, 2)
        self.assertGreater(abs(dupe[4] - pl[4]), 0.02)

    def test_slot_count_short_of_k_makes_every_item_certain(self):
        # W - w_i < k means the k-slot sample cannot avoid item i: with two
        # items of weight 5 and k=6, avoiding one needs 6 of the other's 5.
        self.assertEqual(dupe_marginal([5, 5], 6), [1.0, 1.0])
        # One step down the formula still applies and is just short of 1.
        self.assertAlmostEqual(dupe_marginal([5, 5], 5)[0], 1 - 1 / 252, places=12)

    def test_marginal_equals_hypergeometric_tail(self):
        weights = [3, 7]
        total, k = sum(weights), 2
        expected = 1 - math.comb(total - weights[0], k) / math.comb(total, k)
        self.assertAlmostEqual(dupe_marginal(weights, k)[0], expected, places=12)

    def test_measured_presence_matches_the_closed_form(self):
        # Counting distinct items per trial, not slots: a duplicated slot does
        # not make the item appear twice.
        weights = [1, 2, 3, 4, 10]
        slots = expand(list(enumerate(weights)))
        rng = random.Random(17)
        trials = 3000
        counts = [0] * len(weights)
        for _ in range(trials):
            for item in set(reservoir_sample(slots, 2, rng)):
                counts[item] += 1
        exact = dupe_marginal(weights, 2)
        for item, p in enumerate(exact):
            sd = math.sqrt(trials * p * (1 - p))
            self.assertLessEqual(abs(counts[item] - trials * p), 4 * sd, f"item {item}")


if __name__ == "__main__":
    unittest.main()
