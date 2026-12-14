# Union-find: near-linear set merging

**2026-12-14** · [`demos/union_find.py`](../demos/union_find.py) · [`demos/percolation.py`](../demos/percolation.py)

Union-find (disjoint-set union) answers one question fast: are these two
things in the same group? It stores a forest as a parent array and answers
`find(x)` by walking to the root. Merging is attaching one root under
another — nothing else is stored, so it stays tiny.

Two cheap tricks make it fast:

- **Union by size** — hang the smaller tree under the bigger root, so height
  can only grow when the set at least doubles: `O(log n)` worst case.
- **Path halving** — while walking to the root, point each node at its
  grandparent. Every later lookup is shorter, and it needs no second pass
  and no recursion.

Together the amortised cost is `O(α(n))`, the inverse Ackermann function,
which is ≤ 4 for any input that fits in the observable universe. In practice
that means *constant*.

## Why not recursive compression

The textbook `find` is recursive: `parent[x] = find(parent[x])`. It is two
lines and it compresses fully, but it recurses once per level. A 1M-node set
built as a chain blows the interpreter stack before it compresses anything.
The iterative version here does the same job with a `while` loop, and path
halving gets the depth down to 1–2 within a handful of calls.

## Why the answer to "is this edge redundant?" is a union

For an **undirected** graph, an edge closes a cycle exactly when its
endpoints are already connected. So: iterate edges, try to union each one,
and every `union()` that returns `False` is a cycle. That single pass finds
all redundant links with no traversal — which is what makes Kruskal's MST
`O(E log E)` dominated by the sort, not by the connectivity checks.

Directed graphs are a different problem: two edges `a→b` and `b→a` are not
a cycle in the DSU sense, and reachability needs a real traversal.

## Second use: percolation

`demos/percolation.py` fills an `n × n` grid, merging open neighbours, and
adds two virtual nodes: one joined to every open top-row site, one to every
open bottom-row site. The lattice percolates when those two virtual nodes
land in the same set — one `find`. Bisecting on occupancy `p` then estimates
the critical probability, which for site percolation on a square lattice is
about `0.5927`.

## Real output

```console
$ python3 demos/union_find.py
accepted: [(0, 1), (1, 2), (3, 4), (2, 3), (5, 6), (6, 7)]
components: 2 sizes: [5, 3]
redundant: [(7, 5), (0, 3)]
max depth: 2
mst weight: 11
mst edges: [(0, 2, 1), (2, 1, 2), (3, 4, 3), (1, 3, 5)]

$ python3 demos/percolation.py
percolation check, n=30, 40 samples per p:
  p=0.300  percolates in  0/40 samples
  p=0.500  percolates in  0/40 samples
  p=0.593  percolates in 21/40 samples
  p=0.700  percolates in 40/40 samples
  p=0.900  percolates in 40/40 samples

largest cluster at critical point: 526 / 900 sites

estimated threshold for n=32: 0.5851 (theory: ~0.5927)

$ python3 -m unittest discover -s tests
Ran 45 tests in 0.134s
OK
```

The estimate sits 0.008 below theory because the bisection stops after 14
rounds and finite grids percolate a little below the infinite-lattice limit;
raising `rounds` tightens it, not the DSU.

## Gotchas

- `union()` returning `False` is information, not an error — do not raise.
- Union by size and by rank are equivalent in cost; size is easier to verify
  in tests (`component_sizes()` is just the root's size field).
- Kruskal needs the edge list sorted **once**; re-sorting inside the loop
  turns `O(E log E)` into `O(E² log E)`.
- Ids must be dense integers `0..n-1`. For names, map them to ids first; a
  dict-backed DSU costs the constant factor that made it fast.
