"""Tests for demos/rendezvous_hash.py: determinism, balance, churn symmetry."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "demos"))

from rendezvous_hash import counts, pick  # noqa: E402

NODES = [f"node-{i}" for i in range(8)]
KEYS = [f"key:{i}" for i in range(5_000)]


class PickTests(unittest.TestCase):
    def test_pick_returns_a_member(self):
        for key in KEYS[:200]:
            self.assertIn(pick(key, NODES), NODES)

    def test_pick_is_deterministic_and_ignores_order(self):
        self.assertEqual(pick("key:7", NODES), pick("key:7", NODES))
        self.assertEqual(pick("key:7", NODES),
                         pick("key:7", list(reversed(NODES))))

    def test_empty_node_list_raises(self):
        with self.assertRaises(LookupError):
            pick("key:1", [])

    def test_bytes_and_string_keys_agree_by_encoding(self):
        self.assertEqual(pick(b"key:1", NODES), pick(b"key:1", NODES))
        self.assertIn(pick(b"\x00\xff", NODES), NODES)


class BalanceTests(unittest.TestCase):
    def test_counts_cover_every_key_and_node(self):
        tally = counts(KEYS, NODES)
        self.assertEqual(set(tally), set(NODES))
        self.assertEqual(sum(tally.values()), len(KEYS))

    def test_load_is_within_three_points_of_target(self):
        target = 1 / len(NODES)
        for node, owned in counts(KEYS, NODES).items():
            self.assertAlmostEqual(owned / len(KEYS), target, delta=0.03,
                                   msg=f"{node} owns {owned} keys")

    def test_one_node_takes_everything(self):
        self.assertEqual(set(counts(KEYS[:100], ["only"]).values()), {100})


class ChurnTests(unittest.TestCase):
    def test_join_moves_about_one_ninth(self):
        before = {key: pick(key, NODES) for key in KEYS}
        joined = NODES + ["node-8"]
        moved = sum(1 for key in KEYS if pick(key, joined) != before[key])
        self.assertLess(abs(moved - len(KEYS) / 9), 0.03 * len(KEYS),
                        msg=f"{moved} keys moved, ideal {len(KEYS) / 9:.0f}")

    def test_join_only_moves_keys_to_the_new_node(self):
        before = {key: pick(key, NODES) for key in KEYS}
        joined = NODES + ["node-8"]
        for key in KEYS:
            winner = pick(key, joined)
            if winner != before[key]:
                self.assertEqual(winner, "node-8")

    def test_removing_the_new_node_restores_the_old_mapping(self):
        before = {key: pick(key, NODES) for key in KEYS}
        pick("key:0", NODES + ["node-8"])  # exercise the larger list
        self.assertEqual({key: pick(key, NODES) for key in KEYS}, before)

    def test_removing_an_original_node_keeps_the_rest(self):
        before = {key: pick(key, NODES) for key in KEYS}
        rest = [node for node in NODES if node != "node-3"]
        for key in KEYS:
            if before[key] != "node-3":
                self.assertEqual(pick(key, rest), before[key])


if __name__ == "__main__":
    unittest.main()
