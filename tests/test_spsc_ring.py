import collections
import random
import unittest

from demos.spsc_ring import MISSING, SpscRing


class CapacityTest(unittest.TestCase):
    def test_rejects_non_power_of_two(self):
        for bad in (0, 1, 3, 5, 100, 1000):
            with self.assertRaises(ValueError):
                SpscRing(bad)

    def test_accepts_powers_of_two(self):
        for good in (2, 4, 8, 1024):
            self.assertEqual(SpscRing(good).capacity, good)


class FifoTest(unittest.TestCase):
    def test_pop_is_fifo(self):
        ring = SpscRing(8)
        for i in range(5):
            self.assertTrue(ring.push(i))
        self.assertEqual([ring.pop() for _ in range(5)], [0, 1, 2, 3, 4])

    def test_fifo_across_many_wraps(self):
        ring = SpscRing(4)
        sent, got = [], []
        for i in range(50):
            self.assertTrue(ring.push(i))
            sent.append(i)
            if i % 3 == 2:
                while len(ring):
                    got.append(ring.pop())
        while len(ring):
            got.append(ring.pop())
        self.assertEqual(got, sent)

    def test_counters_pass_the_slot_count(self):
        ring = SpscRing(4)
        for i in range(20):
            ring.push(i)
            ring.pop()
        self.assertEqual(ring._head, 20)
        self.assertEqual(ring._tail, 20)


class BoundaryTest(unittest.TestCase):
    def test_full_after_exactly_capacity(self):
        ring = SpscRing(4)
        self.assertEqual(ring.push_batch([1, 2, 3, 4]), 4)
        self.assertFalse(ring.push(5))
        self.assertEqual(len(ring), 4)
        self.assertEqual(ring.pop(), 1)
        self.assertTrue(ring.push(5))
        self.assertEqual(ring.pop_batch(10), [2, 3, 4, 5])

    def test_empty_pop_returns_missing(self):
        ring = SpscRing(2)
        self.assertIs(ring.pop(), MISSING)
        ring.push("x")
        self.assertEqual(ring.pop(), "x")
        self.assertIs(ring.pop(), MISSING)

    def test_batch_accepts_partial_fill(self):
        ring = SpscRing(4)
        ring.push(0)
        self.assertEqual(ring.push_batch(range(10)), 3)
        self.assertEqual(len(ring), 4)


class ModelTest(unittest.TestCase):
    def test_random_ops_match_a_deque(self):
        """5000 random push/pop pairs against collections.deque as the oracle."""
        ring = SpscRing(8)
        model = collections.deque()
        rng = random.Random(20261230)
        for step in range(5000):
            full = len(model) == 8
            if not model or (not full and rng.random() < 0.6):
                item = rng.randrange(10 ** 6)
                self.assertTrue(ring.push(item))
                model.append(item)
            else:
                self.assertEqual(ring.pop(), model.popleft())
            self.assertEqual(len(ring), len(model), f"step {step}")
        while model:
            self.assertEqual(ring.pop(), model.popleft())
        self.assertIs(ring.pop(), MISSING)


if __name__ == "__main__":
    unittest.main()
