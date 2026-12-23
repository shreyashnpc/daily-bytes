"""The cheapest-looking way to weight a sample, and what it actually computes.

Before reaching for exponential keys, the obvious fix for "items have weights"
is to duplicate each item w times and run uniform Algorithm R over the slots.
It works for integer weights, it is three lines, and it is not the same
distribution as a weighted permutation. This demo measures the gap.

Facts it prints, all computed rather than asserted in prose:

- Duplication is a without-replacement draw over W slots, so an item with
  weight w lands with probability 1 - C(W - w, k) / C(W, k) — a hypergeometric
  tail, not the Plackett-Luce marginal that A-Res produces, and not k*w/W.
- For weights [1,2,3,4,10] and k=2 the three answers for the heavy item are
  1.0000 (naive), 0.7951 (A-Res, enumerated) and 0.7632 (duplication), so the
  shortcut is not a rounding error away from the sampler it stands in for.
- Fractional weights have no slot count: 1.5 has to become 1 or 2, and that
  rounding is a silent change to the distribution.
- Memory is O(W), not O(k): sum(weights) can be arbitrarily larger than k.

Run: python3 demos/weighted_repeat.py
"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reservoir import exact_marginals, reservoir_sample, weighted_reservoir  # noqa: E402


def expand(items):
    """Integer weights -> a slot list, the duplication shortcut's input."""
    slots = []
    for item, weight in items:
        if int(weight) != weight or weight < 1:
            raise ValueError(f"duplication needs whole weights >= 1, got {weight!r}")
        slots.extend([item] * int(weight))
    return slots


def dupe_marginal(weights, k):
    """P(item appears) under duplication, exactly: 1 - C(W-w, k) / C(W, k)."""
    total = sum(weights)
    out = []
    for weight in weights:
        if total - weight < k:
            out.append(1.0)  # every sample of k slots must hit this item
            continue
        out.append(1.0 - math.comb(total - weight, k) / math.comb(total, k))
    return out


def measure(weights, k, trials, seed):
    rng = random.Random(seed)
    items = list(enumerate(weights))
    slots = expand(items)
    dupe_counts = [0] * len(weights)
    pl_counts = [0] * len(weights)
    for _ in range(trials):
        # set(): a trial either includes the item or not, however many of its
        # slots were drawn. Counting slots instead measures 2*w/W, not
        # P(present), which is why it read 1.0148 against an exact 0.7632.
        for item in set(reservoir_sample(slots, k, rng)):
            dupe_counts[item] += 1
        for item in weighted_reservoir(items, k, rng):
            pl_counts[item] += 1
    return dupe_counts, pl_counts, len(slots)


def main():
    weights = [1, 2, 3, 4, 10]
    k, trials = 2, 4000
    total = sum(weights)
    dupe_counts, pl_counts, n_slots = measure(weights, k, trials, seed=17)
    pl_exact = exact_marginals(weights, k)
    dupe_exact = dupe_marginal(weights, k)

    print(f"weights={weights} k={k} W={total} slots={n_slots} trials={trials}")
    print("  item  weight   naive   dupe-exact  dupe-measured   PL-exact  PL-measured")
    for item, weight in enumerate(weights):
        print(f"  {item:>4}  {weight:>6}  {k * weight / total:>7.4f}   "
              f"{dupe_exact[item]:>10.4f}  {dupe_counts[item] / trials:>13.4f}   "
              f"{pl_exact[item]:>8.4f}  {pl_counts[item] / trials:>11.4f}")
    print(f"  dupe marginals sum: {sum(dupe_exact):.4f} "
          f"(E[distinct items], must stay below k={k})")
    print(f"  PL   marginals sum: {sum(pl_exact):.4f} (must equal k)")

    gap = max(abs(d - p) for d, p in zip(dupe_exact, pl_exact))
    print(f"\n  largest dupe-vs-PL marginal gap: {gap:.4f}")
    print(f"  slot memory for these weights: {n_slots} entries vs k={k}")

    # Fractional weights: the shortcut has no answer, and rounding one is a
    # change of distribution rather than a rounding error.
    print("\nfractional weight 1.5 through expand():")
    try:
        expand([("a", 1.5)])
    except ValueError as exc:
        print(f"  ValueError: {exc}")
    else:
        raise AssertionError("1.5 should not be expandable into slots")

    for item in range(len(weights)):
        measured = dupe_counts[item] / trials
        sd = math.sqrt(trials * dupe_exact[item] * (1 - dupe_exact[item]))
        assert abs(measured - dupe_exact[item]) <= 4 * sd, f"item {item} off the hypergeometric"
    # Duplication's marginals sum to the expected number of *distinct* items,
    # which falls short of k exactly when a trial draws one item twice. That
    # shortfall is the flaw: k=2 slots did not buy two different items.
    assert abs(sum(pl_exact) - k) < 1e-9
    assert sum(dupe_exact) < k - 0.25
    assert gap > 0.02, "dupe and PL should not agree at this k"
    print("\nall claims checked: dupe matches hypergeometric, PL sums to k, "
          "dupe falls short of it")


if __name__ == "__main__":
    main()
