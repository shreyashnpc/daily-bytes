"""Tests for demos/cuckoo_filter.py: no false negatives, clean deletes, bounds."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "demos"))

from cuckoo_filter import CuckooFilter  # noqa: E402


def fill(filter_, count):
    """Insert keys until the filter refuses; return the accepted keys."""
    accepted = []
    for i in range(count):
        key = f"key-{i}".encode()
        if not filter_.insert(key):
            break
        accepted.append(key)
    return accepted


class MembershipTests(unittest.TestCase):
    def test_never_reports_false_negatives_under_relocation(self):
        filter_ = CuckooFilter(capacity=512, bucket_size=4, seed=5)
        accepted = fill(filter_, 1024)
        self.assertGreater(len(accepted), 400)
        self.assertTrue(all(key in filter_ for key in accepted))

    def test_lookup_uses_both_candidate_buckets(self):
        filter_ = CuckooFilter(capacity=64, bucket_size=2, seed=0)
        accepted = fill(filter_, 64)
        key = accepted[0]
        fp = filter_._fingerprint(key)
        i1 = filter_._index(key)
        alt = i1 ^ filter_._offset(fp)
        # The XOR is its own inverse, so the entry can be found from either side.
        self.assertEqual(alt ^ filter_._offset(fp), i1)
        self.assertTrue(fp in filter_._buckets[i1] or fp in filter_._buckets[alt])

    def test_same_key_inserted_twice_still_reads_as_present(self):
        filter_ = CuckooFilter(capacity=16, seed=0)
        self.assertTrue(filter_.insert(b"twice"))
        self.assertTrue(filter_.insert(b"twice"))
        self.assertIn(b"twice", filter_)


class FailedInsertTests(unittest.TestCase):
    def test_refused_insert_restores_every_evicted_fingerprint(self):
        filter_ = CuckooFilter(capacity=64, bucket_size=2, seed=11, max_kicks=200)
        accepted = fill(filter_, 200)
        before = [list(b) for b in filter_._buckets]
        size_before = filter_.size

        self.assertFalse(filter_.insert(b"one-too-many"))

        self.assertEqual([list(b) for b in filter_._buckets], before)
        self.assertEqual(filter_.size, size_before)
        self.assertTrue(all(key in filter_ for key in accepted))

    def test_refused_insert_leaves_no_trace_in_size(self):
        filter_ = CuckooFilter(capacity=8, bucket_size=1, seed=3)
        accepted = fill(filter_, 32)
        self.assertEqual(filter_.size, len(accepted))
        self.assertEqual(sum(filter_.slots()), filter_.size)


class DeleteTests(unittest.TestCase):
    def test_delete_makes_key_absent_and_keeps_others(self):
        filter_ = CuckooFilter(capacity=256, bucket_size=2, seed=2)
        accepted = fill(filter_, 512)
        victim = accepted[len(accepted) // 2]
        self.assertTrue(filter_.delete(victim))
        survivors = [k for k in accepted if k != victim]
        self.assertTrue(all(key in filter_ for key in survivors))
        self.assertEqual(filter_.size, len(survivors))

    def test_delete_absent_key_is_false(self):
        filter_ = CuckooFilter(capacity=16, seed=0)
        filter_.insert(b"present")
        self.assertFalse(filter_.delete(b"missing"))
        self.assertIn(b"present", filter_)

    def test_deleting_one_holder_keeps_a_twin_fingerprint(self):
        # 8-bit fingerprints collide often; two keys can share one.
        filter_ = CuckooFilter(capacity=64, bucket_size=4, seed=0)
        keys = [f"k{i}".encode() for i in range(64)]
        for key in keys:
            filter_.insert(key)
        by_fp = {}
        for key in keys:
            by_fp.setdefault(filter_._fingerprint(key), []).append(key)
        twins = next(group for group in by_fp.values() if len(group) > 1)

        filter_.delete(twins[0])
        self.assertIn(twins[1], filter_)

    def test_freed_slot_accepts_a_new_key(self):
        filter_ = CuckooFilter(capacity=8, bucket_size=1, seed=0)
        accepted = fill(filter_, 8)
        self.assertTrue(filter_.delete(accepted[0]))
        self.assertTrue(filter_.insert(b"replacement"))
        self.assertIn(b"replacement", filter_)


class HashingTests(unittest.TestCase):
    def test_alternate_index_always_inside_the_table(self):
        filter_ = CuckooFilter(capacity=32, bucket_size=2, seed=0)
        for fingerprint in range(1, 256):
            index = filter_._index(b"probe") ^ filter_._offset(fingerprint)
            self.assertGreaterEqual(index, 0)
            self.assertLess(index, len(filter_._buckets))

    def test_fingerprints_are_never_zero(self):
        filter_ = CuckooFilter(capacity=64, seed=0)
        for i in range(200):
            self.assertNotEqual(filter_._fingerprint(f"k{i}".encode()), 0)

    def test_same_seed_is_deterministic(self):
        one = CuckooFilter(capacity=64, bucket_size=2, seed=9)
        two = CuckooFilter(capacity=64, bucket_size=2, seed=9)
        for i in range(60):
            self.assertEqual(one.insert(f"x{i}".encode()), two.insert(f"x{i}".encode()))
        self.assertEqual(one.slots(), two.slots())

    def test_false_positive_rate_stays_under_five_percent(self):
        filter_ = CuckooFilter(capacity=1024, fingerprint_bits=8, seed=1)
        fill(filter_, 2048)
        probes = 5000
        hits = sum(1 for i in range(probes) if f"ghost-{i}".encode() in filter_)
        self.assertLess(hits / probes, 0.05)


class ParameterTests(unittest.TestCase):
    def test_rejects_zero_capacity(self):
        with self.assertRaises(ValueError):
            CuckooFilter(capacity=0)

    def test_rejects_useless_fingerprint_width(self):
        for bits in (0, 1, 17):
            with self.assertRaises(ValueError):
                CuckooFilter(fingerprint_bits=bits)

    def test_rejects_zero_bucket_size(self):
        with self.assertRaises(ValueError):
            CuckooFilter(bucket_size=0)

    def test_slot_count_rounds_up_to_a_power_of_two(self):
        filter_ = CuckooFilter(capacity=100, bucket_size=4)
        self.assertEqual(filter_.slot_count % 4, 0)
        buckets = filter_.slot_count // 4
        self.assertEqual(buckets & (buckets - 1), 0)
        self.assertGreaterEqual(filter_.slot_count, 100)

    def test_load_tracks_size_over_slots(self):
        filter_ = CuckooFilter(capacity=32, bucket_size=2, seed=0)
        filter_.insert(b"a")
        filter_.insert(b"b")
        self.assertAlmostEqual(filter_.load, 2 / filter_.slot_count)


if __name__ == "__main__":
    unittest.main()
