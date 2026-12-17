"""Consistent hashing with virtual nodes.

A key belongs to the first ring point at or after ``hash(key)``, wrapping at
the top.  Each node gets ``vnodes`` points so its share of the ring tracks
its share of the keys: one point per node puts wildly uneven load on a
handful of machines, and the imbalance shrinks like 1/sqrt(vnodes).

The useful property is that adding or removing a node only re-routes the keys
that pass through that node's arc -- about 1/(n+1) of the keyspace -- instead
of the hash-mod-N free-for-all where every key moves.
"""

from __future__ import annotations

import bisect
import hashlib
from collections import Counter

__all__ = ["HashRing", "hash64"]

RING_BITS = 64


def hash64(data: bytes) -> int:
    """Map bytes onto a ring point: BLAKE2b truncated to 8 bytes."""
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "big")


def _key_hash(key: object) -> int:
    if isinstance(key, bytes):
        return hash64(key)
    return hash64(("k:" + str(key)).encode())


class HashRing:
    """A ring of named nodes with ``vnodes`` points each.

    Insertion order never matters: lookups only see the sorted point list, so
    two rings holding the same nodes route identically.
    """

    def __init__(self, nodes=(), vnodes: int = 64):
        if vnodes < 1:
            raise ValueError("vnodes must be at least 1")
        self.vnodes = int(vnodes)
        self._points: list[int] = []
        self._owners: list[str] = []
        for node in nodes:
            self.add(node)

    def _point(self, node: str, replica: int) -> int:
        return hash64(f"{node}#{replica}".encode())

    def add(self, node: str) -> None:
        if node in self._owners:
            raise ValueError(f"node {node!r} is already on the ring")
        pairs = list(zip(self._points, self._owners))
        pairs.extend((self._point(node, i), node) for i in range(self.vnodes))
        pairs.sort()
        self._points = [point for point, _ in pairs]
        self._owners = [owner for _, owner in pairs]

    def remove(self, node: str) -> None:
        if node not in self._owners:
            raise KeyError(f"node {node!r} is not on the ring")
        pairs = [(p, o) for p, o in zip(self._points, self._owners) if o != node]
        self._points = [point for point, _ in pairs]
        self._owners = [owner for _, owner in pairs]

    def get(self, key: object) -> str:
        if not self._points:
            raise LookupError("cannot route on an empty ring")
        index = bisect.bisect_left(self._points, _key_hash(key))
        if index == len(self._points):  # past the last point: wrap to zero
            index = 0
        return self._owners[index]

    __call__ = get

    def nodes(self) -> tuple[str, ...]:
        return tuple(sorted(set(self._owners)))

    def __len__(self) -> int:
        return len(self.nodes())

    def __contains__(self, node: object) -> bool:
        return node in self._owners

    def counts(self, keys) -> dict[str, int]:
        """Number of keys each node owns, including nodes owning none."""
        tally = Counter(self.get(key) for key in keys)
        for node in self.nodes():
            tally.setdefault(node, 0)
        return dict(tally)


def main() -> None:
    nodes = [f"cache-{i}" for i in range(5)]
    keys = [f"user:{i}" for i in range(20_000)]
    total = len(keys)

    ring = HashRing(nodes, vnodes=64)
    print(f"{len(nodes)} nodes x 64 vnodes, {total:,} keys")
    for node, owned in sorted(ring.counts(keys).items()):
        print(f"  {node:>8}  {owned:>6}  {owned / total:7.2%}")

    before = {key: ring.get(key) for key in keys}
    ring.add("cache-5")
    moved = sum(1 for key in keys if ring.get(key) != before[key])
    print(f"\nadd cache-5: {moved:,} keys moved "
          f"({moved / total:.2%}, ideal {1 / 6:.2%})")
    ring.remove("cache-5")
    assert all(ring.get(key) == before[key] for key in keys)
    print("remove cache-5: every key is back on its old node")

    print("\nmean worst-case node share over 15 rings (5 nodes, target 20.00%)")
    sample = keys[:5_000]
    for vnodes in (1, 4, 16, 64, 256):
        worst = []
        for trial in range(15):
            trial_nodes = [f"r{trial}-cache-{i}" for i in range(5)]
            counts = HashRing(trial_nodes, vnodes=vnodes).counts(sample)
            worst.append(max(counts.values()) / len(sample))
        print(f"  {vnodes:>3} vnodes: {sum(worst) / len(worst):7.2%}")


if __name__ == "__main__":
    main()
