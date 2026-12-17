# Consistent hashing: the ring, the vnodes, the churn promise

**2026-12-17** · [`demos/consistent_hash.py`](../demos/consistent_hash.py) · [`demos/rendezvous_hash.py`](../demos/rendezvous_hash.py)

`hash(key) % n` is the obvious way to spread keys over `n` machines, and it is
wrong the first time `n` changes: almost every key gets a new owner, so every
cache entry misses and every shard moves at once. Consistent hashing bounds
that damage to `1/(n+1)` of the keyspace by making the assignment a property of
the key and the node list, not of their count.

## The ring

Hash each node onto a 64-bit circle, sort the points, and send a key to the
first point at or after its own hash (wrapping at the top). Adding a node
inserts one point: only keys in the arc before it change owner. Removing one
deletes a point: only that node's keys move, and they land on its clockwise
neighbour.

The implementation is a sorted list of points plus a parallel list of owners,
with `bisect` doing the lookup — `O(log P)` per key and no per-key state.
Membership changes rebuild both lists, which is `O(P log P)` and only happens
when a machine joins or leaves.

## Why one point per node is not enough

With five nodes, five arcs, and a hash that is uniform only in expectation, one
arc can easily cover 40% of the keyspace. The fix is virtual nodes: give each
machine `v` points and it owns `v` arcs, so its share is an average of `v`
independent samples. The standard deviation of that share falls like
`1/sqrt(v)` — the same reason a poll of 64 people beats a poll of one.

The demo's sweep, averaged over 15 rings, makes the decay visible:

| vnodes | worst node share (target 20%) |
| --- | --- |
| 1 | 42.26% |
| 4 | 30.67% |
| 16 | 25.51% |
| 64 | 23.02% |
| 256 | 21.29% |

64 is the usual default because the gain has flattened while the point count
(and the rebuild cost) keeps doubling. Note the honest implication: at 64
vnodes a five-node ring still carries a few points of imbalance, and the demo's
first table shows exactly that — one node at 26.65%, another at 14.64%.

## The alternative: rendezvous hashing

Score every node with `hash(key, node)` and take the maximum. No ring, no
vnode tuning, no rebuild: the key's owner is a function of the key and the
node's name, so a joining node takes only the keys it wins — exactly `1/(n+1)`
in expectation — and removing a node hands its keys to their next-best
candidates.

The cost is a lookup that touches every node (`n` hashes) instead of walking a
sorted list (`log P` comparisons), and the whole node list has to be known per
lookup. Under a few hundred nodes that is unremarkable; past that, the ring's
cheaper probes win.

Both strategies land near the churn target here (10.27% for the ring, 11.11%
for rendezvous, ideal 11.11%), so the choice is not about balance. It is about
whether membership is stable enough to amortise building a ring, and how much
per-lookup work you can afford.

## Real output

```console
$ python3 demos/consistent_hash.py
5 nodes x 64 vnodes, 20,000 keys
   cache-0    5330   26.65%
   cache-1    4384   21.92%
   cache-2    3944   19.72%
   cache-3    2929   14.64%
   cache-4    3413   17.07%

add cache-5: 3,919 keys moved (19.60%, ideal 16.67%)
remove cache-5: every key is back on its old node

mean worst-case node share over 15 rings (5 nodes, target 20.00%)
    1 vnodes:  42.26%
    4 vnodes:  30.67%
   16 vnodes:  25.51%
   64 vnodes:  23.02%
  256 vnodes:  21.29%
```

The 19.60% on join is not an error: `cache-5` inherited an arc whose size is
itself a random variable, and this ring happened to have slack on its left. The
`1/(n+1)` figure is an average over rings, not a per-ring guarantee.

```console
$ python3 demos/rendezvous_hash.py
rendezvous, 8 nodes, 20,000 keys
   cache-0    2498   12.49%
   cache-1    2603   13.01%
   cache-2    2486   12.43%
   cache-3    2465   12.32%
   cache-4    2442   12.21%
   cache-5    2538   12.69%
   cache-6    2441   12.21%
   cache-7    2527   12.63%

add cache-8: 2,221 keys moved (11.11%, ideal 11.11%)

churn on one join, same keys, ideal 11.11%
  ring         10.27%
  rendezvous   11.11%

logical work per lookup
  ring        ~10 comparisons (512 points, bisect)
  rendezvous  9 hash-and-compare

$ python3 -m unittest discover -s tests
Ran 83 tests in 0.611s
OK
```

## Gotchas

- **A hot key is still a hot key.** Consistent hashing balances keys, not
  traffic. One celebrity row can saturate its owner while every other node
  idles; that needs key splitting or request-level replication, not more arcs.
- **Removal is only clean if the hash is stable.** Changing the hash function,
  the vnode naming scheme, or the key prefix remaps the entire keyspace. Treat
  the salt as part of the data format, version it, and migrate deliberately.
- **Heterogeneous machines need weights.** A box with half the memory should
  get half the vnodes, or it will take an equal share and fall over first.
- **Replicas are separate rings.** "The next nodes clockwise" is how you pick
  `r` owners for a key, and they must be distinct machines — with a small node
  count and few vnodes it is easy to pick the same physical box twice.
- **Caches and shards want different guarantees.** A cache tolerates churn
  (misses cost latency); a shard does not (moves cost data transfer). The same
  ring is the wrong starting point for both.
- **Rendezvous hides a linear cost.** With 500 nodes every lookup is 500
  hashes; the ring does 10 comparisons. Benchmark before assuming the simpler
  algorithm is faster.
