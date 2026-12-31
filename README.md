# daily-bytes

One small, self-contained build per day: a runnable demo, tests that prove it
works, and a short note on the idea behind it. Python standard library only —
no dependencies, no setup.

```console
python3 demos/<name>.py                      # run a demo
python3 -m unittest discover -s tests -v     # run every test
```

## Index

| Date | Topic | Demo | Note |
| --- | --- | --- | --- |
| 2026-12-13 | Merkle trees with inclusion proofs | [`demos/merkle_tree.py`](demos/merkle_tree.py) | [`notes/2026-12-13-merkle-tree.md`](notes/2026-12-13-merkle-tree.md) |
| 2026-12-14 | Union-find, plus a percolation estimate | [`demos/union_find.py`](demos/union_find.py) · [`demos/percolation.py`](demos/percolation.py) | [`notes/2026-12-14-union-find.md`](notes/2026-12-14-union-find.md) |
| 2026-12-16 | Token-bucket rate limiting | [`demos/rate_limiter.py`](demos/rate_limiter.py) | [`notes/2026-12-16-token-bucket.md`](notes/2026-12-16-token-bucket.md) |
| 2026-12-17 | Consistent hashing, ring vs rendezvous | [`demos/consistent_hash.py`](demos/consistent_hash.py) · [`demos/rendezvous_hash.py`](demos/rendezvous_hash.py) | [`notes/2026-12-17-consistent-hash.md`](notes/2026-12-17-consistent-hash.md) |
| 2026-12-18 | Cuckoo filters: membership you can delete | [`demos/cuckoo_filter.py`](demos/cuckoo_filter.py) | [`notes/2026-12-18-cuckoo-filter.md`](notes/2026-12-18-cuckoo-filter.md) |
| 2026-12-20 | Heavy hitters: Misra-Gries vs Space-Saving | [`demos/heavy_hitters.py`](demos/heavy_hitters.py) | [`notes/2026-12-20-heavy-hitters.md`](notes/2026-12-20-heavy-hitters.md) |
| 2026-12-21 | HyperLogLog: distinct counts in 12 KB | [`demos/hyperloglog.py`](demos/hyperloglog.py) | [`notes/2026-12-21-hyperloglog.md`](notes/2026-12-21-hyperloglog.md) |
| 2026-12-23 | Reservoir sampling, uniform then weighted (A-Res) | [`demos/reservoir.py`](demos/reservoir.py) · [`demos/weighted_repeat.py`](demos/weighted_repeat.py) | [`notes/2026-12-23-weighted-reservoir.md`](notes/2026-12-23-weighted-reservoir.md) |
| 2026-12-24 | Streaming quantiles: P² vs t-digest | [`demos/quantile_sketch.py`](demos/quantile_sketch.py) | [`notes/2026-12-24-quantile-sketch.md`](notes/2026-12-24-quantile-sketch.md) |
| 2026-12-27 | Skip list: expected log search with no rebalancing | [`demos/skip_list.py`](demos/skip_list.py) | [`notes/2026-12-27-skip-list.md`](notes/2026-12-27-skip-list.md) |
| 2026-12-28 | Interval tree: overlap queries pruned by subtree reach | [`demos/interval_tree.py`](demos/interval_tree.py) | [`notes/2026-12-28-interval-tree.md`](notes/2026-12-28-interval-tree.md) |
| 2026-12-30 | SPSC ring buffer: lock-free, and 27x slower if you spin | [`demos/spsc_ring.py`](demos/spsc_ring.py) | [`notes/2026-12-30-spsc-ring.md`](notes/2026-12-30-spsc-ring.md) |
| 2026-12-31 | Grid search: Dijkstra vs A*, tie-breaking and the price of optimism | [`demos/grid_search.py`](demos/grid_search.py) · [`demos/astar.py`](demos/astar.py) | [`notes/2026-12-31-grid-search.md`](notes/2026-12-31-grid-search.md) |
