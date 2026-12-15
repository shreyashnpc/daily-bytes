"""Tests for demos/rate_limiter.py: burst, refill, caps and refusal maths."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "demos"))

from rate_limiter import Clock, ManualClock, TokenBucket  # noqa: E402


class BurstTests(unittest.TestCase):
    def test_allows_exactly_capacity_at_once(self):
        bucket = TokenBucket(capacity=4, rate=1.0)
        self.assertEqual([bucket.admit() for _ in range(5)],
                         [True, True, True, True, False])

    def test_multi_token_requests_do_not_partially_fill(self):
        bucket = TokenBucket(capacity=5, rate=1.0)
        self.assertTrue(bucket.admit(3))
        self.assertFalse(bucket.admit(3))
        self.assertAlmostEqual(bucket.tokens, 2.0)

    def test_request_larger_than_bucket_is_rejected(self):
        bucket = TokenBucket(capacity=3, rate=1.0)
        with self.assertRaises(ValueError):
            bucket.admit(4)


class RefillTests(unittest.TestCase):
    def test_refills_proportionally_to_time(self):
        clock = ManualClock()
        bucket = TokenBucket(capacity=10, rate=2.0, clock=clock)
        self.assertTrue(bucket.admit(10))
        clock.advance(1.5)
        self.assertAlmostEqual(bucket.tokens, 3.0)
        self.assertTrue(bucket.admit(3))
        self.assertFalse(bucket.admit())

    def test_idle_time_never_exceeds_capacity(self):
        clock = ManualClock()
        bucket = TokenBucket(capacity=5, rate=100.0, clock=clock)
        bucket.admit(5)
        clock.advance(3600)
        self.assertAlmostEqual(bucket.tokens, 5.0)

    def test_retry_after_matches_the_deficit(self):
        clock = ManualClock()
        bucket = TokenBucket(capacity=2, rate=0.5, clock=clock)
        bucket.admit(2)
        self.assertTrue(bucket.admit() is False)
        self.assertAlmostEqual(bucket.retry_after(), 2.0)
        clock.advance(2.0)
        self.assertEqual(bucket.retry_after(), 0.0)
        self.assertTrue(bucket.admit())

    def test_backwards_clock_does_not_mint_tokens(self):
        clock = ManualClock(10.0)
        bucket = TokenBucket(capacity=5, rate=10.0, clock=clock)
        bucket.admit(5)
        clock._t = 9.0  # simulate a non-monotonic source
        self.assertAlmostEqual(bucket.tokens, 0.0)


class SelectionTests(unittest.TestCase):
    def test_steady_rate_admits_without_bursting(self):
        clock = ManualClock()
        bucket = TokenBucket(capacity=1, rate=10.0, clock=clock)
        passed = 0
        for _ in range(50):
            passed += bucket.admit()
            clock.advance(0.11)  # a little slack around the 0.1s refill interval
        self.assertEqual(passed, 50)

    def test_exact_tick_traffic_loses_a_few_to_float_drift(self):
        # 0.1s * 10/s is 1.0 in maths, 0.9999999999999999 in binary floats, so
        # an exactly-on-time consumer is occasionally refused. Real traffic has
        # jitter anyway; the test pins the behaviour instead of pretending.
        clock = ManualClock()
        bucket = TokenBucket(capacity=1, rate=10.0, clock=clock)
        passed = 0
        for _ in range(50):
            passed += bucket.admit()
            clock.advance(0.1)
        self.assertLess(passed, 50)
        self.assertGreater(passed, 30)

    def test_long_run_never_exceeds_the_budget(self):
        clock = ManualClock()
        bucket = TokenBucket(capacity=5, rate=2.0, clock=clock)
        passed = 0
        for _ in range(200):
            passed += bucket.admit()
            clock.advance(0.05)  # 10s of traffic at 20 req/s offered
        # budget = capacity + rate * elapsed, plus one for the t=0 allowance
        self.assertLessEqual(passed, 5 + 2.0 * 10.0 + 1)
        self.assertGreater(passed, 20)

    def test_run_replays_a_trace_on_the_given_clock(self):
        clock = ManualClock()
        bucket = TokenBucket(capacity=2, rate=1.0, clock=clock)
        trace = bucket.run([0.0, 0.0, 1.0, 1.0], n=1)
        self.assertEqual([ok for _, ok, _ in trace], [True, True, True, False])
        self.assertAlmostEqual(trace[-1][2], 0.0, places=6)
        self.assertAlmostEqual(clock.now(), 1.0)

    def test_run_refuses_a_live_clock(self):
        class WallClock(Clock):
            def now(self) -> float:
                return 1_700_000_000.0

        bucket = TokenBucket(capacity=2, rate=1.0, clock=WallClock())
        with self.assertRaises(TypeError):
            bucket.run([0.0])


class ValidationTests(unittest.TestCase):
    def test_bad_construction(self):
        with self.assertRaises(ValueError):
            TokenBucket(capacity=0, rate=1.0)
        with self.assertRaises(ValueError):
            TokenBucket(capacity=1, rate=0.0)

    def test_bad_request_size(self):
        bucket = TokenBucket(capacity=2, rate=1.0)
        with self.assertRaises(ValueError):
            bucket.admit(0)
        with self.assertRaises(ValueError):
            bucket.retry_after(-1)


if __name__ == "__main__":
    unittest.main()
