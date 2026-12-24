"""Streaming quantiles without storing the stream: the P² algorithm.

A percentile is the one summary you cannot keep in a counter. Mean and variance
are one pass over two floats, a max is one float, but "the 99th percentile of
this latency stream" needs either the whole stream or a summary that keeps the
*density* of the data, not just its moments.

P² (Jain & Chlamtac 1985) tracks exactly five markers. The first five points
are sorted and become the marker heights; every later point falls into one of
the four cells between them and bumps the marker positions above it. Marker i
then gets pulled toward its desired position

    n_i' = 1 + (N - 1) * level_i,   levels = (0, p/2, p, (1 + p)/2, 1)

by a parabolic prediction, clamped to stay between its two neighbours. Five
floats track one quantile, for any stream length.

The desired position is the subtle part: the marker *levels* are fixed but their
ranks scale with the stream. A fixed `1 + 2p(i - 1)` instead asks every marker to
stay near rank five, and the sketch collapses onto the low end of the data after
a few hundred points — silently, because the markers stay sorted and the
estimate stays finite.

The pipeline in `demo()` reports the sketch next to the exact percentile of the
full stream, so the error is measured, not asserted in prose.
"""

import random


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
        #    with the stream, not with the marker index.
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


def exact_quantile(values, p):
    """Nearest-rank percentile of the full sample, copied and sorted."""
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    idx = min(len(ordered) - 1, max(0, int(round(p * (len(ordered) - 1)))))
    return ordered[idx]


def stream(kind, n, seed):
    """Deterministic streams: uniform, heavy tail, sorted, and a ramp."""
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


def measure(kind, n, seed=7):
    data = stream(kind, n, seed)

    trackers = {p: P2Quantile(p) for p in PROBES}
    for x in data:
        for tracker in trackers.values():
            tracker.add(x)

    rows = []
    for p in PROBES:
        rows.append((p, exact_quantile(data, p), trackers[p].quantile()))
    return rows, data


def demo():
    for kind, n in (("uniform", 20000), ("lognormal", 20000), ("sorted", 20000)):
        rows, data = measure(kind, n)
        print(f"\n{kind}: {len(data)} points, {len(PROBES)} sketches, "
              f"5 markers each")
        print(f"{'p':>5} {'exact':>10} {'P2':>10} {'rel err':>9}")
        worst = 0.0
        for p, truth, estimate in rows:
            err = abs(estimate - truth) / (abs(truth) or 1.0)
            worst = max(worst, err)
            print(f"{p:>5.2f} {truth:>10.4f} {estimate:>10.4f} {err:>8.2%}")
        print(f"  worst relative error: {worst:.2%}")

    ramp = stream("ramp", 20000, seed=0)
    tracker = P2Quantile(0.5)
    for x in ramp:
        tracker.add(x)
    truth = exact_quantile(ramp, 0.5)
    print(f"\nadversarial ramp, median: exact {truth:.4f}, "
          f"P² {tracker.quantile():.4f} "
          f"({abs(tracker.quantile() - truth) / (truth or 1.0):.2%} off)")
    print(f"marker positions: {[int(v) for v in tracker.n]}")
    print(f"markers held: {tracker.markers} (constant), "
          f"points seen: {tracker.count}")


if __name__ == "__main__":
    demo()
