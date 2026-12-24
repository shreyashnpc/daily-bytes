# Streaming quantiles: P² in five floats, t-digest in a few hundred

**2026-12-24** · [`demos/quantile_sketch.py`](../demos/quantile_sketch.py)

Mean and variance fit in a running sum. A max fits in a float. A percentile
fits in nothing: it is a statement about the *shape* of the data, and a counter
that keeps one number has already thrown the shape away. The two standard
answers both keep a small summary of the shape instead of the stream.

## P²: five markers, one quantile

P² asks for one quantile and refuses to spend more than five floats on it. The
first five observations are sorted and become the marker heights `q1..q5`;
their positions `n1..n5` start at 1 through 5. Marker *i* tracks a fixed
quantile level — the min, `p/2`, `p`, `(1+p)/2`, the max — so its desired rank
is that level mapped onto the current stream:

```
n_i' = 1 + (N - 1) * level_i,   level = (0, p/2, p, (1+p)/2, 1)
```

Each new point falls into one of the four cells, bumps the positions above it,
and the three interior markers are pulled one rank toward their target. The
step size is a parabola through the three neighbouring markers, clamped so the
heights can never cross.

That clamp is not defensive coding, it is the algorithm. On a sparse cell the
parabola extrapolates wildly, and a height that jumps past its neighbour leaves
five sorted-looking numbers that describe nothing.

### The bug that produced confident nonsense

The first version used the formula as I remembered it from the paper:

```
n_i' = 1 + 2p(i - 1)
```

which is the desired position in a stream of exactly five points. It has no
`N` in it. Every marker therefore wanted to sit near rank five forever, so the
increments pushed positions up and the parabolic pull dragged them straight
back down. The result on 20,000 lognormal points:

```
q: [0.011, 0.012, 0.013, 0.014, 104.486]
n: [1.0, 2.0, 3.0, 4.0, 20000.0]
```

Four markers jammed against the minimum and one sitting on the maximum, while
`quantile()` returned 52.24 for a true median of 1.005 — a 5,000% error
reported with no exception, no NaN, and markers in perfect order. The tell was
that the marker positions never moved: `[1, 2, 3, 4, N]` is what a collapsed
sketch looks like. Once the desired ranks scaled with `N`, the same code got
the median to 0.16% and the 99th percentile to 2.47%.

## t-digest: centroids and a scale function

P² answers one quantile and cannot merge. Two trackers over two halves of a
stream have no way to become one tracker, which matters when twenty processes
each summarize their own share. The t-digest keeps `(mean, weight)` centroids
sorted by mean and merges any two digests by concatenating and re-compressing.

What decides a merge is the scale function

```
k(q) = delta / (2*pi) * asin(2q - 1)
```

Flat near `q = 0.5`, steep at both ends. Compression allows a new centroid only
while its cumulative weight stays under `k_inv(k(q0) + 1)`, so near the tails —
where `k` climbs fast — almost nothing is allowed to merge. The weight table
from `demo()` at `delta=400` on a 20k lognormal:

```
centroid weights, top six: [10, 3, 7, 5, 2, 1]
centroid weights, middle:  [145, 153, 126]
```

Six points' worth of resolution in the top centroids, a hundred and fifty in
the middle. That is the design working: the middle of a distribution is boring
and the tails are not.

### The bug the probe set could not see

Compression stores a mean, so the first centroid on a 10k lognormal swallowed
six points and reported 0.0163 — the true minimum was 0.0079. `quantile(0)`
was off by a factor of two and every probe from 0.01 to 0.99 was unaffected,
which is exactly the kind of bug a demo table hides. Keeping `minimum` and
`maximum` in two floats outside the merge fixes it, and merging takes the
narrower minimum and wider maximum.

## Measured

20,000 points per stream, `delta=100` unless noted, exact percentile computed
from the full sample:

| stream | P² worst | t-digest worst (centroids) |
| --- | --- | --- |
| uniform | 0.50% | 0.59% (65) |
| lognormal | 2.47% | 3.91% (62) |
| sorted | 0.01% | 0.25% (74) |

The awkward row is the lognormal at `p=0.99`: P²'s five floats beat 62
centroids. That is not a contradiction, it is the difference between the two
problems. P² *specializes* — those five markers were aimed at that one
quantile, so 2.5% is the tuned answer. The digest answers all seven probes
from one structure and merges across processes.

Adding memory to the digest fixes its tail, which the sweep in the demo makes
explicit:

| delta | centroids | worst error | error at p=0.99 |
| --- | --- | --- | --- |
| 50 | 33 | 8.80% | 8.80% |
| 100 | 62 | 3.91% | 3.91% |
| 200 | 131 | 2.11% | 2.11% |
| 400 | 256 | 0.25% | 0.21% |

At `delta=100` the 99th percentile of a lognormal lands inside a centroid that
holds 16 points, so linear interpolation inside that centroid is the error
floor. `delta=400` shrinks the same centroid to a handful of points and the
error to 0.21%.

Merging two digests built from separate 10k halves against one digest over the
whole 20k stream drifts by at most 0.86% at any probe, and shuffling the input
moves nothing (tested).

On the adversarial ramp — a staircase with 37 levels and long flat runs, where
a fixed-bucket histogram spends all its resolution on the wrong band — P² keeps
positions exactly `[1, 5000, 10000, 15000, 20000]` and returns 24.34 for a true
median of 24.0 (1.42%). Five floats, 20,000 points, one and a half percent off.

## What it costs

"Without storing the stream" should be a number. Measured with a reference walk
(`sys.getsizeof` on every object reachable from the sketch, which is the only
way to see the floats hiding behind list pointers):

| structure | bytes | note |
| --- | --- | --- |
| 200,000 points in a list | 6,424,056 | 24 bytes per float plus 8 per slot |
| P² tracker | 2,316 | identical at 10 points and at 100,000 |
| t-digest, 67 centroids | 9,504 | 9,144 at 20k points, 9,928 at 100k |

Most of P²'s 2.3 KB is CPython object furniture — the instance, its `__dict__`,
five attribute-name strings, three lists — not the five numbers doing the work.
The digest's size moves with the number of centroids, which moves with `delta`,
not with the stream: 64 centroids at 20k points and 72 at 100k.

## Which one

- One quantile, cheap, no merging: P². Five floats, tuned error, and the
  desired-rank formula needs `N` or it collapses.
- All quantiles, merging across processes, occasional re-compression: t-digest.
  The cost is `delta`-dependent memory and an error floor set by centroid
  width near the rank you care about.

Both answers are only as trustworthy as the exact percentile computed next to
them, which is why every table here carries the truth column. A quantile sketch
that is never compared against the full sample is a random number generator
with good manners.

Full suite: 192 tests, 28 of them for this demo.
