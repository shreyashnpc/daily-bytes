"""Reservoir sampling: a uniform k-sample from a stream you can read only once.

Holding a list, truncating it, or "keep the first k" all bias the answer toward
the front of the stream. Reservoir sampling keeps a k-slot array and spends one
random number per item, which is enough to give every item the same chance:

Algorithm R (Waterman) — the first k items fill the reservoir; item i > k
replaces a slot chosen uniformly from 0..i-1, and only lands if that slot is in
range. Equivalently it replaces with probability k/i, which is exactly the
factor that keeps the inclusion probability at k/n for every position, no matter
how far the stream runs.

O(k) memory, O(1) time per item. The demo measures the sampler against its
closed-form probability instead of trusting this docstring, and runs a
deliberately wrong variant ("replace a slot every time") to show the bias the
correct k/i factor removes.

Weighted streams need a different rule, because an unweighted reservoir would
over-sample the cheap items. Efraimidis & Spirakis (A-Res): give item i the key
u**(1/w_i) with u uniform in (0, 1) and keep the k largest keys. Taking -log of
both sides turns that into "keep the k smallest -log(u)/w_i": -log(u) is
Exp(rate=1) and dividing by w_i turns it into Exp(rate=w_i), mean 1/w_i. So the
weighted sample is a bottom-k sketch of exponential keys, which a bounded heap
maintains in one pass.

The resulting design is a weighted random *permutation* (Plackett-Luce): the
smallest key belongs to item i with probability w_i/W, the next to item j with
probability w_j/(W - w_i), and so on; the sample is the first k picks. That is
not the same thing as each item being included with probability k*w_i/W, even
though the two agree when k*w_i/W << 1. The demo prints the exact marginals
(enumerated over permutations) next to the naive k*w_i/W and the measured
frequencies, and the heavy item is the interesting row: 10/20 of the weight with
k=2 gives a naive 100%, but the exact marginal is about 80%, and the light items
gain the difference.

Run: python3 demos/reservoir.py
"""

import heapq
import itertools
import math
import random
import time


def reservoir_sample(items, k, rng=None):
    """Uniform k-sample of a one-pass iterable (Algorithm R)."""
    if k <= 0:
        return []
    rng = rng or random.Random(0)
    reservoir = []
    for i, item in enumerate(items, 1):  # 1-based: item i is the i-th seen
        if i <= k:
            reservoir.append(item)
            continue
        j = rng.randrange(i)  # uniform over the i seen positions
        if j < k:
            reservoir[j] = item
    return reservoir


def reservoir_sample_biased(items, k, rng=None):
    """The bug: replace every item after the fill, instead of with p = k/i."""
    if k <= 0:
        return []
    rng = rng or random.Random(0)
    reservoir = []
    for i, item in enumerate(items, 1):
        if i <= k:
            reservoir.append(item)
            continue
        reservoir[rng.randrange(k)] = item  # p = 1, not k/i
    return reservoir


def exponential_key(weight, rng):
    """Exp(rate=weight) key: the A-Res draw, kept as one function to test."""
    if weight <= 0:
        raise ValueError("weight must be positive")
    u = 1.0 - rng.random()  # (0, 1]; log stays finite at u == 1
    return -math.log(u) / weight


def weighted_reservoir(items, k, rng=None):
    """Weighted sample without replacement from (item, weight) pairs (A-Res).

    Keeps the k smallest exponential keys; zero-weight items never qualify.
    Returns the survivors ordered by key, smallest (most likely) first.
    """
    if k <= 0:
        return []
    rng = rng or random.Random(0)
    heap = []  # (-key, seq, item): the k smallest keys, largest of them on top
    for seq, (item, weight) in enumerate(items):
        if weight <= 0:
            continue
        key = exponential_key(weight, rng)
        if len(heap) < k:
            heapq.heappush(heap, (-key, seq, item))
        elif key < -heap[0][0]:
            heapq.heapreplace(heap, (-key, seq, item))
    return [item for _, _, item in sorted(heap, key=lambda t: -t[0])]


def _inclusion_frequencies(sampler, n, k, trials, rng):
    counts = [0] * n
    for _ in range(trials):
        for item in sampler(range(n), k, rng):
            counts[item] += 1
    return counts


def uniform_report(n=100, k=10, trials=4000, seed=7):
    rng = random.Random(seed)
    expected = k / n
    correct = _inclusion_frequencies(reservoir_sample, n, k, trials, rng)
    buggy = _inclusion_frequencies(reservoir_sample_biased, n, k, trials, rng)

    def summarize(counts):
        probs = [c / trials for c in counts]
        worst = max(range(n), key=lambda i: abs(probs[i] - expected))
        early = sum(probs[:k]) / k
        late = sum(probs[-k:]) / k
        return probs[worst], worst, early, late

    return {
        "n": n,
        "k": k,
        "trials": trials,
        "expected": expected,
        "correct": summarize(correct),
        "buggy": summarize(buggy),
    }


def exact_marginals(weights, k):
    """Exact Plackett-Luce inclusion probabilities, by enumerating permutations.

    Cheap enough for the small streams this demo uses (n! for n <= 7); it is the
    reference the sampler is measured against, not part of the sampler.

    The probability has to be the whole permutation's: each ordering contributes
    prod_i w_i / (W - w_1 - ... - w_{i-1}), which sums to 1 over the n! orders.
    Multiplying only the first k factors and adding that prefix probability for
    every completion over-counts by (n - k)!, so the marginals stop summing to k
    (for n=5, k=2 that is a sum of 12 instead of 2).
    """
    n = len(weights)
    total = float(sum(weights))
    marginals = [0.0] * n
    for perm in itertools.permutations(range(n)):
        prob = 1.0
        remaining = total
        for item in perm:
            if remaining <= 0:  # nothing left to draw: only zero-weight tail
                prob = 0.0
                break
            prob *= weights[item] / remaining
            remaining -= weights[item]
        for item in perm[:k]:
            marginals[item] += prob
    return marginals


def weighted_report(n=5, k=2, trials=4000, seed=11):
    weights = [1, 2, 3, 4, 10]
    total = sum(weights)
    rng = random.Random(seed)
    stream = list(enumerate(weights)) + [(n, 0)]  # the zero-weight decoy
    counts = [0] * n
    zero_hits = 0
    for _ in range(trials):
        for item in weighted_reservoir(stream, k, rng):
            if item == n:
                zero_hits += 1
            else:
                counts[item] += 1
    return {
        "weights": weights,
        "k": k,
        "trials": trials,
        "total": total,
        "counts": counts,
        "zero_hits": zero_hits,
        "exact": exact_marginals(weights, k),
    }


def key_check(seed=13, draws=20_000):
    """The claim behind 'bottom-k exponential keys': mean key = 1/weight."""
    rng = random.Random(seed)
    rows = []
    for weight in (1, 2, 5, 10):
        total = sum(exponential_key(weight, rng) for _ in range(draws))
        rows.append((weight, total / draws))
    return rows


def throughput(n=200_000, k=16, seed=3):
    rng = random.Random(seed)
    start = time.perf_counter()
    sample = reservoir_sample(range(n), k, rng)
    elapsed = time.perf_counter() - start
    return n, k, sample, elapsed


def weighted_throughput(n=200_000, k=16, seed=3):
    """Same stream shape as throughput(), but every item carries a weight."""
    rng = random.Random(seed)
    items = [(i, 1 + i % 9) for i in range(n)]
    start = time.perf_counter()
    sample = weighted_reservoir(items, k, rng)
    elapsed = time.perf_counter() - start
    return n, k, sample, elapsed


def main():
    u = uniform_report()
    print(f"uniform: n={u['n']} k={u['k']} trials={u['trials']} "
          f"expected inclusion p={u['expected']:.4f}")
    print("  sampler        worst item   p(worst)   early-k mean   late-k mean")
    for name, key in (("algorithm R", "correct"), ("always-replace", "buggy")):
        prob, item, early, late = u[key]
        print(f"  {name:<14} {item:>10}   {prob:>8.4f}   {early:>12.4f}   {late:>11.4f}")

    w = weighted_report()
    print(f"\nweighted A-Res: weights={w['weights']} k={w['k']} "
          f"trials={w['trials']} W={w['total']}")
    print("  item  weight  naive k*w/W  exact PL   measured   err vs exact")
    for item, weight in enumerate(w["weights"]):
        naive = w["k"] * weight / w["total"]
        exact = w["exact"][item]
        measured = w["counts"][item] / w["trials"]
        print(f"  {item:>4}  {weight:>6}  {naive:>11.4f}  {exact:>8.4f}   "
              f"{measured:>8.4f}   {abs(measured - exact):>12.4f}")
    print(f"  marginal sum: {sum(w['exact']):.4f} (must equal k)")
    print(f"  zero-weight decoy appearances: {w['zero_hits']}")

    print("\nkey check: -log(u)/w should be Exp(rate=w), i.e. mean 1/w")
    print("  weight   mean key   expected 1/w")
    for weight, mean_key in key_check():
        print(f"  {weight:>6}   {mean_key:>8.4f}   {1 / weight:>12.4f}")

    n, k, sample, elapsed = throughput()
    print(f"\nthroughput: {n:,} items -> k={k} in {elapsed * 1000:.0f} ms "
          f"({elapsed / n * 1e9:.0f} ns/item), sample={sorted(sample)[:4]}...")

    wn, wk, wsample, welapsed = weighted_throughput()
    print(f"weighted:   {wn:,} items -> k={wk} in {welapsed * 1000:.0f} ms "
          f"({welapsed / wn * 1e9:.0f} ns/item), "
          f"slowdown {welapsed / elapsed:.2f}x vs uniform")

    assert len(sample) == k and len(set(sample)) == k
    biased = u["buggy"]
    assert abs(biased[0] - u["expected"]) > 5 * abs(u["correct"][0] - u["expected"])
    # The heavy item is NOT guaranteed a slot: measured ~0.80, naive says 1.00.
    assert 0.7 < w["counts"][4] / w["trials"] < 0.9
    assert w["zero_hits"] == 0
    print("\nall claims checked: sample size, uniqueness, bias removed, weights honoured")


if __name__ == "__main__":
    main()
