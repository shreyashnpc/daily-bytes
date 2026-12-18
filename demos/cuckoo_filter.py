"""A cuckoo filter: set membership that supports deletion.

A Bloom filter answers "maybe present" in a handful of bits per item, but it
cannot forget. Delete a key from a Bloom filter and the bits it shared with
neighbours go with it, so the usual answer is "rebuild from scratch". A cuckoo
filter keeps the cheap "maybe" but adds an exact-enough delete: each item is
reduced to a small fingerprint, and every fingerprint lives in one of two
buckets chosen by partial-key cuckoo hashing.

    i1 = hash(item) mod n
    i2 = i1 XOR hash(fingerprint)

The XOR is what makes deletion cheap: an entry does not remember which of its
two buckets it landed in, because from whichever bucket it occupies you can
recompute the other one with the same formula. Lookups therefore touch two
buckets, and a delete is just "remove one matching fingerprint from either".

Insert places a fingerprint in a free slot; if both buckets are full it kicks a
random resident to *its* alternate bucket and repeats, like cuckoo chicks. The
walk is bounded (default 500 kicks) and rolls back if it cannot finish, so a
full filter fails cleanly instead of silently dropping somebody else's key.

Run: python3 demos/cuckoo_filter.py
"""

from __future__ import annotations

import hashlib
import random
from typing import Dict, List, Optional


class CuckooFilter:
    """Fingerprint set with two buckets per item and bounded relocation."""

    def __init__(
        self,
        capacity: int = 1024,
        fingerprint_bits: int = 8,
        bucket_size: int = 4,
        seed: int = 0,
        max_kicks: int = 500,
    ) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        if not 2 <= fingerprint_bits <= 16:
            raise ValueError("fingerprint_bits outside 2..16 is not useful")
        if bucket_size < 1:
            raise ValueError("bucket_size must be positive")
        if max_kicks < 1:
            raise ValueError("max_kicks must be positive")

        # Power-of-two bucket count is required: the alternate index is a XOR,
        # which only stays inside the table if the table size is a power of 2.
        wanted = max(1, capacity // bucket_size)
        buckets = 1
        while buckets < wanted:
            buckets <<= 1

        self.bucket_size = bucket_size
        self.fp_bits = fingerprint_bits
        self.max_kicks = max_kicks
        self._mask = buckets - 1
        self._buckets: List[List[int]] = [[] for _ in range(buckets)]
        self._fp_mask = (1 << fingerprint_bits) - 1
        self._rng = random.Random(seed)
        self._size = 0

    # ---- hashing ---------------------------------------------------------
    def _digest(self, data: bytes) -> int:
        return int.from_bytes(hashlib.blake2b(data, digest_size=16).digest(), "big")

    def _index(self, item: bytes) -> int:
        return (self._digest(item) >> 64) & self._mask

    def _fingerprint(self, item: bytes) -> int:
        # Zero is reserved as "empty" in spirit; fingerprints are never 0.
        return (self._digest(item) & self._fp_mask) or 1

    def _offset(self, fingerprint: int) -> int:
        # Distinct hash domain from item hashing: same 8-bit fingerprint always
        # maps to the same step, which is what lets a bucket find its twin.
        return self._digest(b"fp:" + fingerprint.to_bytes(2, "big")) & self._mask

    # ---- core operations -------------------------------------------------
    def insert(self, item: bytes) -> bool:
        """Add `item`; returns False (leaving the filter untouched) if full."""
        fp = self._fingerprint(item)
        i1 = self._index(item)
        i2 = i1 ^ self._offset(fp)

        for index in (i1, i2):
            if len(self._buckets[index]) < self.bucket_size:
                self._buckets[index].append(fp)
                self._size += 1
                return True

        # Both buckets full: kick a resident and chase its alternate slot.
        index = i1 if self._rng.random() < 0.5 else i2
        current = fp
        history: List[tuple] = []
        for _ in range(self.max_kicks):
            bucket = self._buckets[index]
            movable = [slot for slot, f in enumerate(bucket) if self._offset(f)]
            if not movable:
                break
            slot = self._rng.choice(movable)
            victim = bucket[slot]
            bucket[slot] = current
            # Remember what we evicted, not what we put there: the rollback has
            # to restore the original occupant or a failed insert loses a key.
            history.append((index, slot, victim))
            current = victim
            index ^= self._offset(current)
            if len(self._buckets[index]) < self.bucket_size:
                self._buckets[index].append(current)
                self._size += 1
                return True

        # Undo in reverse: every resident is in its original slot again.
        for index_, slot_, fp_ in reversed(history):
            self._buckets[index_][slot_] = fp_
        return False

    def __contains__(self, item: bytes) -> bool:
        fp = self._fingerprint(item)
        i1 = self._index(item)
        return fp in self._buckets[i1] or fp in self._buckets[i1 ^ self._offset(fp)]

    def delete(self, item: bytes) -> bool:
        """Remove one instance of `item`; False if it was not there."""
        fp = self._fingerprint(item)
        i1 = self._index(item)
        for index in (i1, i1 ^ self._offset(fp)):
            bucket = self._buckets[index]
            if fp in bucket:
                bucket.remove(fp)
                self._size -= 1
                return True
        return False

    # ---- introspection --------------------------------------------------
    @property
    def size(self) -> int:
        return self._size

    @property
    def slot_count(self) -> int:
        return len(self._buckets) * self.bucket_size

    @property
    def load(self) -> float:
        return self._size / self.slot_count

    def slots(self) -> List[int]:
        """Per-bucket occupancy, for eyeballing how unevenly it fills."""
        return [len(b) for b in self._buckets]

    def stats(self) -> Dict[str, float]:
        return {
            "buckets": len(self._buckets),
            "slots": self.slot_count,
            "size": self._size,
            "load": self.load,
        }


def demo() -> None:
    capacity = 4096
    filter_ = CuckooFilter(capacity=capacity, fingerprint_bits=8, bucket_size=4, seed=7)
    members = [f"user-{i}".encode() for i in range(capacity * 2)]

    inserted = 0
    for key in members:
        if not filter_.insert(key):
            break
        inserted += 1

    print(f"inserted {inserted} keys into {filter_.slot_count} slots "
          f"(load {filter_.load:.1%})")
    misses = sum(1 for key in members[:inserted] if key not in filter_)
    print(f"false negatives among inserted keys: {misses}")

    probes = 20000
    strangers = [f"stranger-{i}".encode() for i in range(probes)]
    false_positives = sum(1 for key in strangers if key in filter_)
    print(f"false positives: {false_positives}/{probes} "
          f"({false_positives / probes:.2%}) at load {filter_.load:.1%}")

    # Delete half the members and check the survivors are still all found.
    deleted = 0
    for key in members[: inserted // 2]:
        deleted += filter_.delete(key)
    gone = sum(1 for key in members[: inserted // 2] if key in filter_)
    survivors = sum(1 for key in members[inserted // 2 : inserted] if key in filter_)
    remaining = inserted - inserted // 2
    print(f"deleted {deleted} keys; still reported present: {gone}")
    print(f"survivors found: {survivors}/{remaining}")
    print(f"same key deleted twice: {filter_.delete(members[0])}")

    # Freed slots take new keys again — the point of a deletable filter.
    reclaimed = sum(1 for key in ("new-a", "new-b", "new-c") if filter_.insert(key.encode()))
    print(f"after deletes, new keys accepted: {reclaimed}/3")

    occupancy = filter_.slots()
    print(f"bucket occupancy: min={min(occupancy)} max={max(occupancy)} "
          f"mean={sum(occupancy) / len(occupancy):.2f} (cap {filter_.bucket_size})")

    tiny = CuckooFilter(capacity=16, bucket_size=2, seed=1)
    packed = sum(1 for i in range(64) if tiny.insert(f"k{i}".encode()))
    print(f"small filter: {packed} keys into {tiny.slot_count} slots, "
          f"lookups of stored keys all hit: "
          f"{all(f'k{i}'.encode() in tiny for i in range(packed))}")


if __name__ == "__main__":
    demo()
