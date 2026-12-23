"""Tests for demos/reservoir.py: size, uniqueness, uniformity, one-pass use."""

import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "demos"))

from reservoir import (  # noqa: E402
    exact_marginals,
    exponential_key,
    reservoir_sample,
    reservoir_sample_biased,
    weighted_reservoir,
)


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


class WeightedTests(unittest.TestCase):
    def test_inclusion_probabilities_match_exact_permutation_marginals(self):
        # k*w_i/W is only an approximation: at k=2, W=20 the heavy item's naive
        # probability is 2*10/20 = 1.00, while a weighted permutation can only
        # give it about 0.795, and the light items collect the difference (their
        # exact marginals sit above k*w_i/W, not below). So measure against the
        # enumeration — the naive number is the estimate, not the truth.
        weights = [1, 2, 3, 4, 10]
        k, trials = 2, 3000
        exact = exact_marginals(weights, k)
        self.assertAlmostEqual(sum(exact), k, places=9)
        rng = random.Random(21)
        counts = [0] * len(weights)
        for _ in range(trials):
            for item in weighted_reservoir(list(enumerate(weights)), k, rng):
                counts[item] += 1
        for item in range(len(weights)):
            low, high = success_band(trials, exact[item])
            self.assertGreaterEqual(counts[item], low, f"item {item} under-sampled")
            self.assertLessEqual(counts[item], high, f"item {item} over-sampled")

    def test_naive_marginal_overshoots_the_heavy_item_and_undershoots_the_light(self):
        weights = [1, 2, 3, 4, 10]
        k, total = 2, sum(weights)
        exact = exact_marginals(weights, k)
        self.assertLess(exact[4], k * weights[4] / total)
        self.assertGreater(exact[0], k * weights[0] / total)

    def test_heavy_item_is_not_certain_even_when_naive_says_certain(self):
        weights = [1, 2, 3, 4, 10]
        exact = exact_marginals(weights, 2)
        self.assertLess(exact[4], 0.95)
        self.assertGreater(exact[4], 0.75)

    def test_zero_and_negative_weights_never_appear(self):
        stream = [("never-a", 0), ("never-b", -3), ("yes", 1)]
        rng = random.Random(2)
        for _ in range(200):
            self.assertEqual(weighted_reservoir(stream, 2, rng), ["yes"])

    def test_large_weight_dominates(self):
        stream = [("light", 1), ("heavy", 1_000_000)]
        rng = random.Random(8)
        sample = weighted_reservoir(stream, 1, rng)
        self.assertEqual(sample, ["heavy"])

    def test_too_few_positive_weights_returns_all_of_them(self):
        stream = [("a", 1), ("b", 2), ("c", 0)]
        self.assertEqual(sorted(weighted_reservoir(stream, 5, random.Random(4))), ["a", "b"])

    def test_same_seed_same_sample(self):
        stream = [(i, i + 1) for i in range(50)]
        a = weighted_reservoir(stream, 5, random.Random(6))
        b = weighted_reservoir(stream, 5, random.Random(6))
        self.assertEqual(a, b)
        self.assertEqual(len(set(a)), 5)

    def test_exponential_key_mean_is_one_over_weight(self):
        rng = random.Random(13)
        draws = 20_000
        for weight in (1, 2, 5, 10):
            mean = sum(exponential_key(weight, rng) for _ in range(draws)) / draws
            self.assertAlmostEqual(mean, 1.0 / weight, delta=0.05 / weight)

    def test_key_survives_the_edges_of_the_uniform_draw(self):
        class FixedRandom:
            def __init__(self, value):
                self.value = value

            def random(self):
                return self.value

        self.assertTrue(math.isfinite(exponential_key(3, FixedRandom(0.0))))
        self.assertEqual(exponential_key(3, FixedRandom(0.0)), 0.0)
        self.assertTrue(math.isfinite(exponential_key(3, FixedRandom(1.0 - 1e-15))))
        self.assertTrue(exponential_key(3, FixedRandom(0.5)) > 0)

    def test_non_positive_weight_raises_in_the_key(self):
        with self.assertRaises(ValueError):
            exponential_key(0, random.Random(1))


class OnePassTests(unittest.TestCase):
    """The point of a reservoir is that n is unknown and memory is O(k)."""

    def test_weighted_sampler_accepts_a_one_shot_generator(self):
        pulled = []

        def stream():
            for i in range(1000):
                pulled.append(i)
                yield (i, 1 + i % 4)

        sample = weighted_reservoir(stream(), 5, random.Random(3))
        self.assertEqual(len(set(sample)), 5)
        # Exactly one pull per item: no peek, no second pass, no len().
        self.assertEqual(pulled, list(range(1000)))

    def test_weighted_sampler_retains_about_k_keys_not_n(self):
        import tracemalloc

        def stream(n):
            for i in range(n):
                yield (i, 1 + i % 5)

        tracemalloc.start()
        sample = weighted_reservoir(stream(200_000), 8, random.Random(9))
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.assertEqual(len(sample), 8)
        # A heap of 8 tuples plus loop bookkeeping, far under the ~16 MB the
        # 200k keys would take if the sampler kept them.
        self.assertLess(peak, 200_000)

    def test_uniform_sampler_never_indexes_the_stream(self):
        class NoLenIterable:
            def __iter__(self):
                for i in range(50):
                    yield i

            def __len__(self):
                raise AssertionError("reservoir sampling must not need len()")

        self.assertEqual(len(reservoir_sample(NoLenIterable(), 5)), 5)


if __name__ == "__main__":
    unittest.main()
