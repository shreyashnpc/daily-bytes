"""Streaming quantiles without storing the stream: P² and a t-digest.

A percentile is the one summary you cannot keep in a counter. Mean and variance
are one pass over two floats, a max is one float, but "the 99th percentile of
this latency stream" needs either the whole stream or a summary that keeps the
*density* of the data, not just its moments.

Two sketches, both O(1) memory:

P² (Jain & Chlamtac 1985) tracks exactly five markers. The first five points
are sorted and become the marker heights; every later point falls into one of
the four cells and bumps the marker positions above it. Marker *i* then gets
pulled toward its desired position

    n_i' = 1 + (N - 1) * level_i,   levels = (0, p/2, p, (1 + p)/2, 1)

by a parabolic prediction, clamped to stay between its two neighbours. Five
floats track one quantile, for any stream length.

The desired position is the subtle part: the marker *levels* are fixed but
their ranks scale with the stream. A fixed `1 + 2p(i - 1)` instead asks every
marker to stay near rank five, and the sketch collapses onto the low end of the
data after a few hundred points — silently, because the markers stay sorted and
the estimate stays finite.

t-digest (Dunning 2013) is the mergeable cousin. It keeps centroids
(mean, weight), sorted by mean, and compresses them with a scale function

    k(q) = delta / (2*pi) * asin(2q - 1)

that is nearly flat in the middle of the distribution and steep at the tails.
Steep means "few merges allowed here": centroid weights shrink toward both
extremes while the bulk collapses into wide centroids, which is what the weight
table at the bottom of `demo()` measures. Because a centroid is just a weighted
point, two digests merge by concatenating their centroids and re-compressing.

The pipeline in `demo()` reports each sketch next to the exact percentile of
the full stream, so the error is measured, not asserted in prose.
"""

import gc
import math
import random
import sys


class P2Quantile:
    """Single-quantile tracker, five markers, no growth with stream length."""

    def __init__(self, p):
        if not 0.0 < p < 1.0:
            raise ValueError("p must be strictly between 0 and 1")
        self.p = p
        self.q = []          # marker heights
        self.n = []          # marker positions
        self.count = 0
        self._seed = []      # first five observations, before markers exist

    @property
    def markers(self):
        return len(self.q)

    def add(self, x):
        self.count += 1

        if len(self.q) < 5:
            self._seed.append(x)
            if len(self._seed) == 5:
                self.q = sorted(self._seed)
                self.n = [1.0, 2.0, 3.0, 4.0, 5.0]
                self._seed = []
            return

        q, n, p = self.q, self.n, self.p

        # 1. Which cell does x land in? The extremes overwrite the outer
        #    markers, which is what keeps the sketch's support honest.
        if x < q[0]:
            k = 0
            q[0] = x
        elif x >= q[4]:
            k = 3
            q[4] = x
        else:
            k = 1
            while k < 4 and x >= q[k]:
                k += 1
            k -= 1

        # 2. Every marker above the cell's lower edge moves right by one.
        for i in range(k + 1, 5):
            n[i] += 1.0

        # 3. Pull interior markers toward their desired positions. Marker i
        #    tracks quantile level `levels[i]`, so its desired *rank* scales
        #    with the stream, not with the marker index: with a fixed
        #    1 + 2p(i - 1) every marker would want to stay near rank 5 and
        #    the sketch would collapse onto the low end after ~100 points.
        levels = (0.0, p / 2.0, p, (1.0 + p) / 2.0, 1.0)
        span = self.count - 1.0
        for i in (1, 2, 3):
            desired = 1.0 + span * levels[i]
            d = desired - n[i]
            step = 0.0
            if d >= 1.0 and n[i + 1] - n[i] > 1.0:
                step = 1.0
            elif d <= -1.0 and n[i - 1] - n[i] < -1.0:
                step = -1.0
            if step == 0.0:
                continue

            nprev, ncur, nnext = n[i - 1], n[i], n[i + 1]
            qprev, qcur, qnext = q[i - 1], q[i], q[i + 1]

            # Parabolic (P²) prediction from the three current markers.
            if nnext > ncur and ncur > nprev:
                slope = (
                    (ncur - nprev + step) * (qnext - qcur) / (nnext - ncur)
                    + (nnext - ncur - step) * (qcur - qprev) / (ncur - nprev)
                )
                candidate = qcur + step / (nnext - nprev) * slope
            else:
                candidate = qcur

            # The parabola can overshoot on sparse cells; fall back to linear
            # interpolation and, either way, stay inside the neighbours so the
            # marker heights cannot cross.
            if qprev < candidate < qnext:
                q[i] = candidate
            elif step > 0:
                q[i] = qcur + (qnext - qcur) / (nnext - ncur)
            else:
                q[i] = qcur - (qcur - qprev) / (ncur - nprev)

            n[i] += step

    def quantile(self):
        """Interpolate between markers by their estimated ranks."""
        if not self.q:
            values = sorted(self._seed)
            if not values:
                return float("nan")
            idx = min(len(values) - 1, max(0, round(self.p * (len(values) - 1))))
            return values[idx]

        n, q = self.n, self.q
        target = self.p * (self.count - 1) + 1.0
        if target <= n[0]:
            return q[0]
        if target >= n[4]:
            return q[4]
        for i in range(4):
            if n[i] <= target <= n[i + 1]:
                span = n[i + 1] - n[i]
                if span == 0.0:
                    return q[i]
                return q[i] + (target - n[i]) / span * (q[i + 1] - q[i])
        return q[4]


class TDigest:
    """Mergeable centroid sketch; tail-aware compression via a scale function."""

    def __init__(self, delta=100.0, buffer_limit=None):
        if delta <= 1.0:
            raise ValueError("delta must exceed 1")
        self.delta = float(delta)
        self.buffer_limit = buffer_limit or max(8, int(delta))
        self.centroids = []      # sorted list of (mean, weight)
        self._buffer = []
        self.count = 0
        # The extremes are kept outside the centroids: a merged centroid holds
        # an average, so the true smallest and largest points are otherwise
        # lost, and quantile(0)/quantile(1) would report a centroid mean.
        self.minimum = math.inf
        self.maximum = -math.inf

    # -- scale function -------------------------------------------------
    def _k(self, q):
        return self.delta / (2.0 * math.pi) * math.asin(2.0 * q - 1.0)

    def _k_inv(self, k):
        return (math.sin(k * 2.0 * math.pi / self.delta) + 1.0) / 2.0

    def add(self, x):
        self._buffer.append(x)
        self.count += 1
        if x < self.minimum:
            self.minimum = x
        if x > self.maximum:
            self.maximum = x
        if len(self._buffer) >= self.buffer_limit:
            self.compress()

    def compress(self):
        if not self._buffer:
            return
        points = list(self.centroids)
        points.extend((x, 1.0) for x in self._buffer)
        points.sort(key=lambda c: c[0])
        self._buffer = []
        self.centroids = self._compress_sorted(points)

    def _compress_sorted(self, points):
        total = sum(w for _, w in points)
        if len(points) <= 1 or total <= 0.0:
            return [tuple(p) for p in points]

        out = []
        q0 = 0.0
        limit = self._k_inv(self._k(0.0) + 1.0)
        cur_mean, cur_w = points[0]

        for mean, w in points[1:]:
            merged_w = cur_w + w
            if q0 + merged_w / total <= limit:
                cur_mean = (cur_mean * cur_w + mean * w) / merged_w
                cur_w = merged_w
            else:
                out.append((cur_mean, cur_w))
                q0 += cur_w / total
                cur_mean, cur_w = mean, w
                limit = self._k_inv(self._k(q0) + 1.0)

        out.append((cur_mean, cur_w))
        return out

    def merge(self, other):
        """Concatenate centroids, then re-compress. Order does not matter."""
        self._buffer.extend(other._buffer)
        self.count += other.count
        self.minimum = min(self.minimum, other.minimum)
        self.maximum = max(self.maximum, other.maximum)
        points = list(self.centroids) + list(other.centroids)
        points.sort(key=lambda c: c[0])
        self.centroids = self._compress_sorted(points)

    def quantile(self, p):
        if self._buffer:
            self.compress()
        if not self.centroids:
            return float("nan")
        if p <= 0.0:
            return self.minimum
        if p >= 1.0:
            return self.maximum

        # Centroid i represents its weight centred at cumulative mass
        # cum + w/2; interpolate linearly between those centres, anchored at
        # both ends by the true extremes so the tails are not clipped to the
        # first and last centroid means.
        centres = [(0.0, self.minimum)]
        cum = 0.0
        for mean, w in self.centroids:
            centres.append((cum + w / 2.0, mean))
            cum += w
        centres.append((float(self.count), self.maximum))

        target = p * self.count
        for i in range(len(centres) - 1):
            x0, m0 = centres[i]
            x1, m1 = centres[i + 1]
            if x0 <= target <= x1:
                if x1 == x0:
                    return m0
                return m0 + (target - x0) / (x1 - x0) * (m1 - m0)
        return self.maximum


def footprint(obj):
    """Approximate bytes held by obj and everything it refers to.

    sys.getsizeof alone answers for one object's header: a list of 200k floats
    reports 1.6 MB and hides 4.8 MB of floats behind pointers. Walk the
    reference graph with gc and stop at leaves, counting each object once so a
    shared value is not billed twice. Types and modules are treated as leaves —
    they are process-wide, not per-structure.
    """
    seen = set()
    stack = [obj]
    total = 0
    while stack:
        item = stack.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        total += sys.getsizeof(item)
        if isinstance(item, (str, bytes, int, float, complex, bool, type)):
            continue
        stack.extend(gc.get_referents(item))
    return total


def exact_quantile(values, p):
    """Nearest-rank percentile of the full sample, copied and sorted."""
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    idx = min(len(ordered) - 1, max(0, int(round(p * (len(ordered) - 1)))))
    return ordered[idx]


def stream(kind, n, seed):
    """Deterministic streams: uniform, heavy tail, and an adversarial ramp."""
    rng = random.Random(seed)
    if kind == "uniform":
        return [rng.random() for _ in range(n)]
    if kind == "lognormal":
        return [rng.lognormvariate(0.0, 1.2) for _ in range(n)]
    if kind == "ramp":
        # Staircase: long flat runs with rare jumps, the case where a
        # histogram with fixed buckets spends all its resolution in one place.
        return [float(i % 37) * 0.25 + (i // 500) for i in range(n)]
    if kind == "sorted":
        return [i / n for i in range(n)]
    raise ValueError(kind)


PROBES = (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99)


def measure(kind, n, seed=7, delta=100.0):
    data = stream(kind, n, seed)

    p2 = {p: P2Quantile(p) for p in PROBES}
    for x in data:
        for tracker in p2.values():
            tracker.add(x)

    digest = TDigest(delta=delta)
    for x in data:
        digest.add(x)
    digest.compress()

    rows = []
    for p in PROBES:
        truth = exact_quantile(data, p)
        est_p2 = p2[p].quantile()
        est_td = digest.quantile(p)
        rows.append((p, truth, est_p2, est_td))
    return rows, len(data), len(digest.centroids)


def demo():
    for kind, n in (("uniform", 20000), ("lognormal", 20000), ("sorted", 20000)):
        rows, n_seen, n_centroids = measure(kind, n)
        print(f"\n{kind}: {n_seen} points, {len(PROBES)} P² sketches (5 markers each), "
              f"t-digest with {n_centroids} centroids")
        print(f"{'p':>5} {'exact':>10} {'P2':>10} {'P2 rel':>9} "
              f"{'tdigest':>10} {'td rel':>9}")
        worst_p2 = worst_td = 0.0
        for p, truth, est_p2, est_td in rows:
            scale = abs(truth) or 1.0
            err_p2 = abs(est_p2 - truth) / scale
            err_td = abs(est_td - truth) / scale
            worst_p2 = max(worst_p2, err_p2)
            worst_td = max(worst_td, err_td)
            print(f"{p:>5.2f} {truth:>10.4f} {est_p2:>10.4f} {err_p2:>8.2%} "
                  f"{est_td:>10.4f} {err_td:>8.2%}")
        print(f"  worst relative error: P² {worst_p2:.2%}, t-digest {worst_td:.2%}")

    # Merge two digests built from separate halves of the same stream and
    # compare against one digest over the whole thing.
    data = stream("lognormal", 20000, seed=11)
    whole = TDigest(delta=100.0)
    for x in data:
        whole.add(x)
    whole.compress()

    left, right = TDigest(delta=100.0), TDigest(delta=100.0)
    for x in data[:10000]:
        left.add(x)
    for x in data[10000:]:
        right.add(x)
    left.compress()
    right.compress()
    left.merge(right)

    print("\nmerge check (lognormal, two halves of 10k each):")
    for p in PROBES:
        truth = exact_quantile(data, p)
        one = whole.quantile(p)
        two = left.quantile(p)
        print(f"  p={p:<5.2f} exact {truth:>9.4f}  one-shot {one:>9.4f}  "
              f"merged {two:>9.4f}  drift {abs(two - one) / (abs(one) or 1.0):.2%}")

    ramp_n = 20000
    ramp = stream("ramp", ramp_n, seed=0)
    p2 = P2Quantile(0.5)
    for x in ramp:
        p2.add(x)
    truth = exact_quantile(ramp, 0.5)
    print(f"\nadversarial ramp, median: exact {truth:.4f}, P² {p2.quantile():.4f} "
          f"({abs(p2.quantile() - truth) / (truth or 1.0):.2%} off)")
    print(f"marker positions: {[int(v) for v in p2.n]}")
    print(f"markers held: {p2.markers} (constant), points seen: {p2.count}")

    # What does memory buy? Sweep delta on the heavy tail and report both the
    # centroid count and the worst error over the probe set.
    data = stream("lognormal", 20000, seed=7)
    print("\nt-digest memory vs accuracy (lognormal, worst of "
          f"{len(PROBES)} probes):")
    print(f"{'delta':>6} {'centroids':>10} {'worst err':>10} {'err @ p99':>10}")
    for delta in (50.0, 100.0, 200.0, 400.0):
        digest = TDigest(delta=delta)
        for x in data:
            digest.add(x)
        digest.compress()
        worst = 0.0
        err99 = 0.0
        for p in PROBES:
            truth = exact_quantile(data, p)
            err = abs(digest.quantile(p) - truth) / (abs(truth) or 1.0)
            worst = max(worst, err)
            if p == 0.99:
                err99 = err
        print(f"{delta:>6.0f} {len(digest.centroids):>10} "
              f"{worst:>9.2%} {err99:>9.2%}")
        if delta == 400.0:
            tail = [w for _, w in digest.centroids[-6:]]
            middle = [w for _, w in digest.centroids[
                len(digest.centroids) // 2 - 1:len(digest.centroids) // 2 + 2]]
            print(f"  centroid weights, top six: {[round(w) for w in tail]}")
            print(f"  centroid weights, middle: {[round(w) for w in middle]}")

    # "Without storing the stream" should be a number, not an adjective.
    big = stream("lognormal", 200000, seed=5)
    tracker = P2Quantile(0.9)
    digest = TDigest(delta=100.0)
    for x in big:
        tracker.add(x)
        digest.add(x)
    digest.compress()

    print(f"\nmemory, 200,000 points (CPython, bytes):")
    print(f"  the stream as a list:   {footprint(big):>9,}")
    print(f"  P² tracker (5 floats):  {footprint(tracker):>9,}")
    print(f"  t-digest ({len(digest.centroids):>3} centroids): {footprint(digest):>9,}")
    print(f"  ratio: stream / P² = {footprint(big) / footprint(tracker):,.0f}x, "
          f"stream / digest = {footprint(big) / footprint(digest):,.0f}x")


if __name__ == "__main__":
    demo()
