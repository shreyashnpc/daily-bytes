"""Tests for demos/consistent_hash.py: routing, balance, churn, reversibility."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "demos"))

from consistent_hash import HashRing, hash64  # noqa: E402

NODES = [f"node-{i}" for i in range(5)]
KEYS = [f"key:{i}" for i in range(10_000)]


class HashTests(unittest.TestCase):
    def test_hash64_is_stable(self):
        self.assertEqual(hash64(b"a"), hash64(b"a"))
        self.assertNotEqual(hash64(b"a"), hash64(b"b"))

    def test_hash64_fits_the_ring(self):
        for probe in (b"", b"\x00", b"node-0#0", b"x" * 1000):
            self.assertGreaterEqual(hash64(probe), 0)
            self.assertLess(hash64(probe), 1 << 64)


class RoutingTests(unittest.TestCase):
    def test_every_key_lands_on_a_member(self):
        ring = HashRing(NODES, vnodes=8)
        for key in KEYS[:500]:
            self.assertIn(ring.get(key), NODES)

    def test_empty_ring_refuses_to_route(self):
        with self.assertRaises(LookupError):
            HashRing().get("key")

    def test_insertion_order_does_not_change_routing(self):
        forward = HashRing(NODES, vnodes=32)
        backward = HashRing(list(reversed(NODES)), vnodes=32)
        self.assertEqual([forward.get(k) for k in KEYS],
                         [backward.get(k) for k in KEYS])

    def test_bytes_and_string_keys_are_distinct_inputs(self):
        ring = HashRing(NODES)
        self.assertIn(ring.get(b"key:1"), NODES)
        self.assertEqual(ring.get(b"key:1"), ring.get(b"key:1"))

    def test_membership_rejects_nonsense(self):
        ring = HashRing(["a"])
        with self.assertRaises(ValueError):
            ring.add("a")
        with self.assertRaises(KeyError):
            ring.remove("missing")

    def test_vnodes_must_be_positive(self):
        with self.assertRaises(ValueError):
            HashRing([], vnodes=0)


class BalanceTests(unittest.TestCase):
    def test_load_spreads_within_five_points_of_target(self):
        ring = HashRing(NODES, vnodes=64)
        counts = ring.counts(KEYS)
        self.assertEqual(sum(counts.values()), len(KEYS))
        self.assertEqual(set(counts), set(NODES))
        target = 1 / len(NODES)
        for node, owned in counts.items():
            self.assertAlmostEqual(owned / len(KEYS), target, delta=0.05,
                                   msg=f"{node} owns {owned} keys")

    def test_unused_node_still_reported(self):
        ring = HashRing(NODES, vnodes=64)
        counts = ring.counts(KEYS[:1])
        self.assertEqual(len(counts), len(NODES))
        self.assertEqual(sum(counts.values()), 1)


class ChurnTests(unittest.TestCase):
    def test_adding_a_node_moves_about_its_share(self):
        ring = HashRing(NODES, vnodes=64)
        before = {key: ring.get(key) for key in KEYS}
        ring.add("node-5")
        moved = sum(1 for key in KEYS if ring.get(key) != before[key])
        self.assertLess(abs(moved - len(KEYS) / 6), 0.04 * len(KEYS),
                        msg=f"{moved} keys moved, ideal {len(KEYS) / 6:.0f}")

    def test_removing_the_new_node_restores_the_old_mapping(self):
        ring = HashRing(NODES, vnodes=64)
        before = {key: ring.get(key) for key in KEYS}
        ring.add("scratch")
        ring.remove("scratch")
        self.assertEqual(len(ring), len(NODES))
        self.assertEqual({key: ring.get(key) for key in KEYS}, before)

    def test_removing_a_founding_node_only_moves_its_keys(self):
        ring = HashRing(NODES, vnodes=64)
        before = {key: ring.get(key) for key in KEYS}
        ring.remove("node-2")
        survivors = {key for key, node in before.items() if node != "node-2"}
        self.assertEqual({key for key in survivors if ring.get(key) != before[key]},
                         set())


if __name__ == "__main__":
    unittest.main()
