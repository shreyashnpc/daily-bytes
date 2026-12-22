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

Run: python3 demos/reservoir.py
"""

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


def throughput(n=200_000, k=16, seed=3):
    rng = random.Random(seed)
    start = time.perf_counter()
    sample = reservoir_sample(range(n), k, rng)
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

    n, k, sample, elapsed = throughput()
    print(f"\nthroughput: {n:,} items -> k={k} in {elapsed * 1000:.0f} ms "
          f"({elapsed / n * 1e9:.0f} ns/item), sample={sorted(sample)[:4]}...")

    assert len(sample) == k and len(set(sample)) == k
    biased = u["buggy"]
    assert abs(biased[0] - u["expected"]) > 5 * abs(u["correct"][0] - u["expected"])
    print("\nall claims checked: sample size, uniqueness, bias removed")


if __name__ == "__main__":
    main()
