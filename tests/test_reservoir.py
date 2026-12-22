"""Tests for demos/reservoir.py: size, uniqueness, uniformity, one-pass use."""

import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "demos"))

from reservoir import reservoir_sample, reservoir_sample_biased  # noqa: E402


def success_band(trials, p, sigmas=4.0):
    """Binomial acceptance band for a measured inclusion frequency."""
    sd = math.sqrt(trials * p * (1.0 - p))
    return trials * p - sigmas * sd, trials * p + sigmas * sd


def inclusion_counts(sampler, n, k, trials, seed):
    rng = random.Random(seed)
    counts = [0] * n
    for _ in range(trials):
        for item in sampler(iter(range(n)), k, rng):
            counts[item] += 1
    return counts


class SizeTests(unittest.TestCase):
    def test_short_stream_is_returned_whole(self):
        self.assertEqual(sorted(reservoir_sample(range(3), 5)), [0, 1, 2])

    def test_empty_stream(self):
        self.assertEqual(reservoir_sample(iter(()), 4), [])

    def test_non_positive_k_is_empty(self):
        for k in (0, -1):
            self.assertEqual(reservoir_sample(range(10), k), [])

    def test_exact_size_and_no_duplicates(self):
        sample = reservoir_sample(range(500), 16, random.Random(1))
        self.assertEqual(len(sample), 16)
        self.assertEqual(len(set(sample)), 16)
        self.assertTrue(all(0 <= item < 500 for item in sample))


class UniformityTests(unittest.TestCase):
    def test_every_item_is_included_with_probability_k_over_n(self):
        n, k, trials = 100, 5, 3000
        counts = inclusion_counts(reservoir_sample, n, k, trials, seed=42)
        low, high = success_band(trials, k / n)
        self.assertTrue(
            all(low <= c <= high for c in counts),
            f"observed range {min(counts)}..{max(counts)} outside {low:.0f}..{high:.0f}",
        )

    def test_position_does_not_change_the_odds(self):
        # The first k items are admitted outright; the last k have to win a
        # replacement. Both groups must still land at k/n.
        n, k, trials = 200, 10, 2000
        counts = inclusion_counts(reservoir_sample, n, k, trials, seed=9)
        p = k / n
        front = sum(counts[:k]) / (k * trials)
        back = sum(counts[-k:]) / (k * trials)
        low, high = success_band(trials, p)
        self.assertGreaterEqual(front * trials, low)
        self.assertLessEqual(front * trials, high)
        self.assertGreaterEqual(back * trials, low)
        self.assertLessEqual(back * trials, high)
        self.assertLess(abs(front - back), 0.02)

    def test_same_seed_same_sample(self):
        a = reservoir_sample(range(1000), 8, random.Random(3))
        b = reservoir_sample(range(1000), 8, random.Random(3))
        self.assertEqual(a, b)

    def test_always_replace_variant_is_visibly_biased(self):
        # Guards the lesson, not the bug: dropping the k/i factor must push the
        # late items far above k/n and the early ones far below it.
        n, k, trials = 100, 10, 1000
        good = inclusion_counts(reservoir_sample, n, k, trials, seed=5)
        bad = inclusion_counts(reservoir_sample_biased, n, k, trials, seed=5)
        p = k / n
        self.assertAlmostEqual(good[0] / trials, p, delta=0.03)
        self.assertLess(bad[0] / trials, p / 3)
        self.assertGreater(bad[-1] / trials, 2 * p)


if __name__ == "__main__":
    unittest.main()
