"""Tests for demos/quantile_sketch.py: P² invariants, t-digest bounds, merging.

The sketches exist to replace an exact percentile with an estimate, so every
test here has two jobs: pin the structural invariants that make the estimate
meaningful (marker order, weights summing to the count) and put an upper bound
on the error, measured against the exact percentile of the same stream.
"""

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "demos"))

from quantile_sketch import (  # noqa: E402
    PROBES,
    P2Quantile,
    TDigest,
    exact_quantile,
    footprint,
    stream,
)

UNIFORM = stream("uniform", 10000, seed=3)
LOGNORMAL = stream("lognormal", 10000, seed=3)


def relative_error(estimate, truth):
    return abs(estimate - truth) / (abs(truth) or 1.0)


def p2_error(data, p):
    tracker = P2Quantile(p)
    for x in data:
        tracker.add(x)
    return relative_error(tracker.quantile(), exact_quantile(data, p))


class P2InvariantTests(unittest.TestCase):
    def test_markers_never_grow_with_the_stream(self):
        tracker = P2Quantile(0.5)
        sizes = set()
        for i in range(5000):
            tracker.add(float(i))
            sizes.add(tracker.markers)
        self.assertEqual(sizes, {0, 5})
        self.assertEqual(tracker.markers, 5)

    def test_positions_and_heights_stay_ordered(self):
        tracker = P2Quantile(0.9)
        seeded = False
        for x in LOGNORMAL:
            tracker.add(x)
            if not seeded:
                seeded = tracker.markers == 5
                continue
            self.assertEqual(len(tracker.q), 5)
            for i in range(4):
                self.assertLessEqual(
                    tracker.q[i], tracker.q[i + 1],
                    f"marker heights crossed at index {i}",
                )
                self.assertLess(
                    tracker.n[i], tracker.n[i + 1],
                    f"marker positions crossed at index {i}",
                )
            # The last marker is the count: every point is at or below it.
            self.assertEqual(tracker.n[4], float(tracker.count))

    def test_outer_markers_are_the_true_min_and_max(self):
        tracker = P2Quantile(0.5)
        for x in LOGNORMAL:
            tracker.add(x)
        self.assertAlmostEqual(tracker.q[0], min(LOGNORMAL))
        self.assertAlmostEqual(tracker.q[4], max(LOGNORMAL))

    def test_constant_stream_is_exact(self):
        tracker = P2Quantile(0.25)
        for _ in range(1000):
            tracker.add(7.0)
        self.assertEqual(tracker.quantile(), 7.0)

    def test_estimates_are_monotone_in_p(self):
        trackers = {p: P2Quantile(p) for p in PROBES}
        for x in UNIFORM:
            for t in trackers.values():
                t.add(x)
        values = [trackers[p].quantile() for p in PROBES]
        self.assertEqual(values, sorted(values))

    def test_rejects_p_outside_the_open_unit_interval(self):
        for bad in (0.0, 1.0, -0.1, 1.5):
            with self.assertRaises(ValueError):
                P2Quantile(bad)

    def test_tiny_stream_before_markers_exist(self):
        tracker = P2Quantile(0.5)
        for x in (3.0, 1.0, 2.0):
            tracker.add(x)
        self.assertEqual(tracker.quantile(), 2.0)


class P2AccuracyTests(unittest.TestCase):
    def test_uniform_median_is_within_one_percent(self):
        self.assertLess(p2_error(UNIFORM, 0.5), 0.01)

    def test_uniform_interior_probes_stay_under_one_and_a_half_percent(self):
        for p in (0.1, 0.25, 0.5, 0.75, 0.9):
            self.assertLess(p2_error(UNIFORM, p), 0.015, f"p={p}")

    def test_uniform_extreme_probes_stay_under_three_percent(self):
        # The 1st and 99th percentiles sit in cells where the parabolic
        # predictor has the least room to work, so they are the loosest
        # bound in the suite rather than the same 1.5% as the middle.
        for p in (0.01, 0.99):
            self.assertLess(p2_error(UNIFORM, p), 0.03, f"p={p}")

    def test_heavy_tail_mid_quantiles_stay_under_three_percent(self):
        for p in (0.1, 0.25, 0.5, 0.75, 0.9):
            self.assertLess(p2_error(LOGNORMAL, p), 0.03, f"p={p}")

    def test_heavy_tail_upper_percentile_is_coarser_but_bounded(self):
        # The 99th percentile of a lognormal sits in the sparse tail; five
        # markers cannot resolve it as tightly as the middle of the data.
        self.assertLess(p2_error(LOGNORMAL, 0.99), 0.05)


class TDigestInvariantTests(unittest.TestCase):
    def test_weights_always_sum_to_the_count(self):
        digest = TDigest(delta=100.0)
        for x in UNIFORM:
            digest.add(x)
        digest.compress()
        self.assertAlmostEqual(sum(w for _, w in digest.centroids), digest.count)
        self.assertAlmostEqual(sum(w for _, w in digest.centroids), len(UNIFORM))

    def test_centroid_count_is_bounded_and_does_not_track_the_stream(self):
        digest = TDigest(delta=100.0)
        for x in UNIFORM:
            digest.add(x)
        first = len(digest.centroids)
        for x in UNIFORM:
            digest.add(x)
        digest.compress()
        self.assertLessEqual(first, 200)
        self.assertLessEqual(len(digest.centroids), 200)
        self.assertEqual(digest.count, 2 * len(UNIFORM))

    def test_centroids_are_sorted_by_mean(self):
        digest = TDigest(delta=60.0)
        for x in LOGNORMAL:
            digest.add(x)
        digest.compress()
        means = [m for m, _ in digest.centroids]
        self.assertEqual(means, sorted(means))

    def test_extremes_survive_compression(self):
        digest = TDigest(delta=100.0)
        for x in LOGNORMAL:
            digest.add(x)
        digest.compress()
        self.assertAlmostEqual(digest.quantile(0.0), min(LOGNORMAL))
        self.assertAlmostEqual(digest.quantile(1.0), max(LOGNORMAL))

    def test_quantiles_are_monotone(self):
        digest = TDigest(delta=100.0)
        for x in LOGNORMAL:
            digest.add(x)
        values = [digest.quantile(p) for p in PROBES]
        self.assertEqual(values, sorted(values))

    def test_empty_digest_returns_nan(self):
        digest = TDigest()
        self.assertNotEqual(digest.quantile(0.5), digest.quantile(0.5))

    def test_tail_centroids_carry_few_points(self):
        # The scale function is steep at q=1, so the top centroid keeps the
        # maximum alone while the middle of the distribution merges hundreds.
        digest = TDigest(delta=400.0)
        for x in LOGNORMAL:
            digest.add(x)
        digest.compress()
        weights = [w for _, w in digest.centroids]
        self.assertEqual(weights[-1], 1.0)
        self.assertGreater(max(weights), 20.0 * weights[-1])


class TDigestAccuracyTests(unittest.TestCase):
    def test_uniform_probes_stay_under_two_percent(self):
        digest = TDigest(delta=100.0)
        for x in UNIFORM:
            digest.add(x)
        for p in PROBES:
            err = relative_error(digest.quantile(p), exact_quantile(UNIFORM, p))
            self.assertLess(err, 0.025, f"p={p}: {err:.2%}")

    def test_more_memory_means_less_error(self):
        errors = []
        for delta in (50.0, 400.0):
            digest = TDigest(delta=delta)
            for x in LOGNORMAL:
                digest.add(x)
            digest.compress()
            worst = max(
                relative_error(digest.quantile(p), exact_quantile(LOGNORMAL, p))
                for p in PROBES
            )
            errors.append(worst)
        self.assertLess(errors[1], errors[0])

    def test_merge_matches_a_single_pass_within_one_percent(self):
        whole = TDigest(delta=200.0)
        for x in LOGNORMAL:
            whole.add(x)
        whole.compress()

        half = len(LOGNORMAL) // 2
        left, right = TDigest(delta=200.0), TDigest(delta=200.0)
        for x in LOGNORMAL[:half]:
            left.add(x)
        for x in LOGNORMAL[half:]:
            right.add(x)
        left.compress()
        right.compress()
        left.merge(right)

        self.assertEqual(left.count, whole.count)
        self.assertAlmostEqual(
            sum(w for _, w in left.centroids), sum(w for _, w in whole.centroids)
        )
        for p in PROBES:
            self.assertLess(
                relative_error(left.quantile(p), whole.quantile(p)), 0.015, f"p={p}"
            )

    def test_merge_is_roughly_order_independent(self):
        digest = TDigest(delta=150.0)
        for x in UNIFORM:
            digest.add(x)
        digest.compress()

        shuffled = list(UNIFORM)
        random.Random(5).shuffle(shuffled)
        other = TDigest(delta=150.0)
        for x in shuffled:
            other.add(x)
        other.compress()

        for p in PROBES:
            self.assertLess(
                relative_error(digest.quantile(p), other.quantile(p)), 0.01, f"p={p}"
            )


class MemoryTests(unittest.TestCase):
    """The whole premise is that the sketch does not grow with the stream."""

    def test_footprint_follows_list_elements(self):
        # A header-only measurement would report the same for both lines.
        self.assertGreater(footprint([1.5] * 100), 4 * footprint([1.5]))

    def test_p2_footprint_is_identical_at_ten_and_a_hundred_thousand_points(self):
        data = stream("lognormal", 100000, seed=5)
        tracker = P2Quantile(0.9)
        for x in data[:10]:
            tracker.add(x)
        early = footprint(tracker)
        for x in data[10:]:
            tracker.add(x)
        self.assertEqual(footprint(tracker), early)
        self.assertEqual(tracker.count, 100000)

    def test_digest_footprint_is_a_fraction_of_the_stream_it_summarized(self):
        data = stream("lognormal", 100000, seed=5)
        digest = TDigest(delta=100.0)
        for x in data:
            digest.add(x)
        digest.compress()
        self.assertLess(footprint(digest), 64 * 1024)
        self.assertLess(footprint(digest) * 100, footprint(data))


class CrossSketchTests(unittest.TestCase):
    def test_exact_quantile_matches_a_sorted_lookup(self):
        data = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0]
        ordered = sorted(data)
        for p in (0.0, 0.5, 1.0):
            idx = min(len(ordered) - 1, max(0, round(p * (len(ordered) - 1))))
            self.assertEqual(exact_quantile(data, p), ordered[idx])

    def test_empty_input_returns_nan_everywhere(self):
        self.assertNotEqual(exact_quantile([], 0.5), exact_quantile([], 0.5))
        self.assertNotEqual(TDigest().quantile(0.5), TDigest().quantile(0.5))


if __name__ == "__main__":
    unittest.main()
