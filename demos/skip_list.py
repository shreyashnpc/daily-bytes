"""Skip list: a sorted map that searches a linked list in expected O(log n).

A plain linked list makes you walk every node to find a key. A skip list keeps
the same keys in sorted order but stacks extra forward pointers on a random
minority of nodes, so a search starts at the top lane, skips ahead while the
next key is still below the target, then drops a lane and repeats. The coin
flips that decide a node's height are what make the shortcut count logarithmic
instead of linear, and they are why the structure needs no rotations or
rebalancing on insert.

Run: python3 demos/skip_list.py
"""

import math
import random


class _Node:
    __slots__ = ("key", "value", "forward")

    def __init__(self, key, value, level):
        self.key = key
        self.value = value
        self.forward = [None] * level


class SkipList:
    """Sorted map. Keys must be mutually comparable; values are arbitrary."""

    def __init__(self, p=0.5, max_level=24, seed=None):
        if not 0.0 < p < 1.0:
            raise ValueError("p must be in (0, 1)")
        self.p = p
        self.max_level = max_level
        self._rng = random.Random(seed)
        self._head = _Node(None, None, 1)
        self._level = 1
        self._size = 0

    # -- internals ---------------------------------------------------------

    def _random_level(self):
        level = 1
        while level < self.max_level and self._rng.random() < self.p:
            level += 1
        return level

    def _find(self, key):
        """Walk the lanes down to `key`.

        Returns (update, candidate, hops): `update[i]` is the last node at
        level i whose key is below the target, `candidate` is the level-0
        successor of update[0], and hops counts forward-pointer steps.
        """
        update = [None] * self._level
        node = self._head
        hops = 0
        for level in range(self._level - 1, -1, -1):
            while True:
                nxt = node.forward[level]
                if nxt is not None and nxt.key < key:
                    node = nxt
                    hops += 1
                    continue
                break
            update[level] = node
        candidate = node.forward[0]
        if candidate is not None:
            hops += 1
        return update, candidate, hops

    # -- public API --------------------------------------------------------

    def put(self, key, value=None):
        """Insert or update. Returns True if the key was new."""
        update, candidate, _ = self._find(key)
        if candidate is not None and candidate.key == key:
            candidate.value = value
            return False
        level = self._random_level()
        if level > self._level:
            update.extend([self._head] * (level - self._level))
            self._head.forward.extend([None] * (level - self._level))
            self._level = level
        node = _Node(key, value, level)
        for i in range(level):
            node.forward[i] = update[i].forward[i]
            update[i].forward[i] = node
        self._size += 1
        return True

    def get(self, key, default=None):
        _, candidate, _ = self._find(key)
        if candidate is not None and candidate.key == key:
            return candidate.value
        return default

    def probe(self, key):
        """Return (found, hops) so callers can measure the search cost."""
        _, candidate, hops = self._find(key)
        return (candidate is not None and candidate.key == key), hops

    def delete(self, key):
        update, candidate, _ = self._find(key)
        if candidate is None or candidate.key != key:
            return False
        for i in range(self._level):
            if update[i].forward[i] is candidate:
                update[i].forward[i] = candidate.forward[i]
        self._size -= 1
        while self._level > 1 and self._head.forward[self._level - 1] is None:
            self._level -= 1
        return True

    def level_counts(self):
        """Number of nodes of at least each height, index 0 = all nodes."""
        counts = [0] * self._level
        node = self._head.forward[0]
        while node is not None:
            for i in range(len(node.forward)):
                counts[i] += 1
            node = node.forward[0]
        return counts

    def __contains__(self, key):
        return self.probe(key)[0]

    def __len__(self):
        return self._size

    def __iter__(self):
        node = self._head.forward[0]
        while node is not None:
            yield node.key
            node = node.forward[0]

    def items(self):
        node = self._head.forward[0]
        while node is not None:
            yield node.key, node.value
            node = node.forward[0]


def measure(p, n=2048, lookups=2000, seed=7):
    """Build one list and report level census plus search hops."""
    rng = random.Random(seed)
    keys = list(range(n))
    rng.shuffle(keys)
    skip = SkipList(p=p, seed=seed)
    for key in keys:
        skip.put(key, key * key)

    counts = skip.level_counts()
    hits = [skip.probe(rng.randrange(n))[1] for _ in range(lookups)]
    misses = [skip.probe(n + rng.randrange(n))[1] for _ in range(lookups)]
    return {
        "p": p,
        "n": n,
        "levels": len(counts),
        "counts": counts,
        "hit_hops": sum(hits) / len(hits),
        "miss_hops": sum(misses) / len(misses),
        "ordered": all(skip.get(k) == k * k for k in range(n)),
        "log2n": math.log2(n),
    }


def main():
    print("skip list: measured, not assumed")
    print(f"{'p':>5} {'levels':>6} {'hit hops':>9} {'miss hops':>10} "
          f"{'log2(n)':>8}")
    for p in (0.5, 0.25):
        r = measure(p)
        print(f"{r['p']:>5.2f} {r['levels']:>6} {r['hit_hops']:>9.2f} "
              f"{r['miss_hops']:>10.2f} {r['log2n']:>8.2f}")
        print("      nodes per level:", " ".join(str(c) for c in r["counts"]))
        ratios = [f"{r['counts'][i + 1] / r['counts'][i]:.2f}"
                  for i in range(len(r["counts"]) - 1)]
        print(f"      child/parent ratio: {' '.join(ratios)}")
        print(f"      every key found with the right value: {r['ordered']}")

    # A linked-list scan is the thing the lanes are meant to beat.
    r = measure(0.5)
    n = r["n"]
    print()
    print(f"linear scan of a {n}-key linked list would visit {n // 2} nodes "
          f"per lookup on average")
    print(f"skip list at p=0.5 averaged {r['hit_hops']:.2f} hops: "
          f"{n / 2 / r['hit_hops']:.0f}x fewer pointer steps")

    # Deletion on a random half, then prove the other half survived.
    skip = SkipList(p=0.5, seed=11)
    for key in range(500):
        skip.put(key)
    removed = sum(1 for key in range(0, 500, 2) if skip.delete(key))
    survivors = [k for k in range(1, 500, 2) if k in skip]
    ghosts = [k for k in range(0, 500, 2) if k in skip]
    print(f"deleted {removed} of 250 even keys: survivors {len(survivors)}/250, "
          f"ghosts {len(ghosts)}, size {len(skip)}")
    print(f"iteration stays sorted: {all(a < b for a, b in zip(skip, list(skip)[1:]))}")


if __name__ == "__main__":
    main()
