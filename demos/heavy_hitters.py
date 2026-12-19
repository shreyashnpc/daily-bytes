"""Heavy hitters from one pass: Misra-Gries and Space-Saving.

Both sketches keep a fixed number of counters and answer "how often did this
key appear?" from a stream too large to store. They fail in opposite
directions: Misra-Gries never overestimates but can drop a key entirely,
Space-Saving keeps the head visible at the cost of overestimating it. Run this
file to see the two side by side on a skewed stream.
"""

from __future__ import annotations

import random
from collections import Counter


class MisraGries:
    """Keep k-1 counters; on overflow, pay for the newcomer by decrementing all.

    With m = k-1 counters and n items seen, a key's true count f(x) satisfies
    f(x) - n/k <= estimate(x) <= f(x). A lower bound, so a rare key can report
    0 even after appearing hundreds of times — but an estimate is never a
    fabrication.
    """

    def __init__(self, k: int) -> None:
        if k < 2:
            raise ValueError("k must be at least 2")
        self.k = k
        self.counts: dict[str, int] = {}
        self.seen = 0
        self.wipes = 0

    @property
    def capacity(self) -> int:
        return self.k - 1

    @property
    def error_bound(self) -> int:
        """Largest possible gap between the true count and an estimate."""
        return self.seen // self.k

    def add(self, item: str, weight: int = 1) -> None:
        if weight < 1:
            raise ValueError("weight must be positive")
        self.seen += weight
        current = self.counts.get(item)
        if current is not None:
            self.counts[item] = current + weight
            return
        if len(self.counts) < self.capacity:
            self.counts[item] = weight
            return
        # No room: this arrival buys one decrement of every tracked key and is
        # consumed by doing so. Counters that reach zero release their slot.
        self.wipes += 1
        for key in list(self.counts):
            left = self.counts[key] - weight
            if left <= 0:
                del self.counts[key]
            else:
                self.counts[key] = left

    def estimate(self, item: str) -> int:
        return self.counts.get(item, 0)

    def top(self, limit: int | None = None) -> list[tuple[str, int]]:
        ranked = sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked if limit is None else ranked[:limit]

    def __len__(self) -> int:
        return len(self.counts)


class SpaceSaving:
    """Keep k counters; on overflow, give the minimum counter to the newcomer.

    The newcomer inherits `minimum + 1` instead of being discarded, so for every
    key the sketch holds, estimate(x) >= f(x) — and counters sum to exactly n,
    nothing is thrown away. The price: the evicted key disappears from the
    sketch, and its traffic is folded into a survivor's estimate.
    """

    def __init__(self, k: int) -> None:
        if k < 1:
            raise ValueError("k must be at least 1")
        self.k = k
        self.counts: dict[str, int] = {}
        self.seen = 0
        self.evictions = 0

    @property
    def capacity(self) -> int:
        return self.k

    def add(self, item: str, weight: int = 1) -> None:
        if weight < 1:
            raise ValueError("weight must be positive")
        self.seen += weight
        current = self.counts.get(item)
        if current is not None:
            self.counts[item] = current + weight
            return
        if len(self.counts) < self.capacity:
            self.counts[item] = weight
            return
        victim = min(self.counts, key=lambda key: (self.counts[key], key))
        floor = self.counts.pop(victim)
        self.counts[item] = floor + weight
        self.evictions += 1

    def estimate(self, item: str) -> int:
        return self.counts.get(item, 0)

    def top(self, limit: int | None = None) -> list[tuple[str, int]]:
        ranked = sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked if limit is None else ranked[:limit]

    def __len__(self) -> int:
        return len(self.counts)


def zipfian_stream(events: int, distinct: int, exponent: float, seed: int) -> list[str]:
    """A deterministic skewed stream: key i has weight 1/(i+1)**exponent."""
    rng = random.Random(seed)
    keys = [f"user-{i:05d}" for i in range(distinct)]
    weights = [1.0 / (i + 1) ** exponent for i in range(distinct)]
    return rng.choices(keys, weights=weights, k=events)


def demo() -> None:
    events, distinct, exponent = 40_000, 8_000, 1.1
    stream = zipfian_stream(events, distinct, exponent, seed=7)
    exact = Counter(stream)

    print(f"stream: {events} events over {distinct} keys offered, "
          f"{len(exact)} observed, zipf exponent {exponent}")

    head = 20
    truth = [key for key, _ in exact.most_common(head)]
    print(f"true top {head}: leader appears {exact[truth[0]]}x; the head is "
          f"{sum(exact[k] for k in truth) * 100 / events:.1f}% of all traffic")

    for k in (51, 101, 501):
        sketch = MisraGries(k)
        for item in stream:
            sketch.add(item)
        kept = [key for key in truth if sketch.estimate(key) > 0]
        gaps = [exact[key] - sketch.estimate(key) for key in truth]
        bound = sketch.error_bound
        print(f"MG k={k:4d}: {len(sketch):3d}/{sketch.capacity:3d} counters used, "
              f"{len(kept):2d}/{head} of top-{head} held, "
              f"max shortfall {max(gaps):4d} (bound {bound:4d}, "
              f"within: {all(0 <= g <= bound for g in gaps)}), "
              f"overestimates: {sum(1 for g in gaps if g < 0)}")

    for k in (100, 1000):
        ss = SpaceSaving(k)
        for item in stream:
            ss.add(item)
        kept = [key for key in truth if ss.estimate(key) > 0]
        over = [ss.estimate(key) - exact[key] for key in kept]
        shortfall = sum(exact[key] for key in truth if ss.estimate(key) == 0)
        conserved = sum(ss.counts.values()) == ss.seen
        print(f"SS k={k:4d}: {len(kept):2d}/{head} of top-{head} held, "
              f"overestimates +{min(over)}..+{max(over)}, mean {sum(over) / len(over):+.2f}, "
              f"traffic lost to eviction {shortfall}, evictions {ss.evictions}, "
              f"counters sum to n: {conserved}")

    # The guarantee that does not depend on luck: anything above n/k is held.
    k = 51
    sketch = MisraGries(k)
    for item in stream:
        sketch.add(item)
    threshold = sketch.seen // k
    required = [key for key, count in exact.items() if count > threshold]
    found = [key for key in required if sketch.estimate(key) > 0]
    print(f"keys above n/k={threshold}: {len(found)}/{len(required)} held by MG k={k}, "
          f"{sketch.wipes} wipes to get there")

    # Exact when the alphabet fits in the counter budget.
    tiny = MisraGries(k=10)
    for item in ("a", "b", "c", "a", "a", "b", "c", "c", "c", "c"):
        tiny.add(item)
    print(f"9 items over 3 keys, k=10: exact={tiny.top()}")

    # Weighted events: one call can stand for a batch of occurrences.
    batched = MisraGries(k=3)
    for item, weight in (("a", 5), ("b", 3), ("c", 1), ("d", 4), ("d", 4)):
        batched.add(item, weight)
    print(f"weighted batches: counts={batched.counts} seen={batched.seen} "
          f"error_bound={batched.error_bound}")

    # A returning key inherits the floor; its counter never falls below truth.
    k2 = SpaceSaving(k=2)
    for item in ("a", "a", "a", "a", "a", "b", "b", "c", "b", "b"):
        k2.add(item)
    print(f"SS k=2 on a a a a a b b c b b: counts={k2.counts} "
          f"(true b=4, c=1, so b is reported one high and c is gone)")


if __name__ == "__main__":
    demo()
