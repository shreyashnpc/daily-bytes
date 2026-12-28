# Interval tree: skip the subtrees that cannot reach the query

**2026-12-28** · [`demos/interval_tree.py`](../demos/interval_tree.py)

"Which bookings overlap this window?" sounds like a range query, but keying a
tree by interval *start* does not make it one. A start alone says nothing about
how far the interval reaches: a meeting that began at 09:00 may still be running
at 15:00, so a subtree full of early starts can hold an interval that covers
your whole query, and a subtree of late starts can hold one that began before
your window closed. Sorted-by-start gives you an order, not a filter.

The fix is one number per node: the largest end anywhere in its subtree,
`max_hi`. Two tests then make the walk cheap:

- **Left subtree** — all its starts are below this node's, so only the reach
  matters. If `left.max_hi < lo`, no interval there can touch the query; skip it.
- **Right subtree** — all its starts are at or above this node's start. If the
  node's own start is already past `hi`, nothing to the right can start early
  enough either; skip it.

Nothing else changes: no extra storage per interval, one integer per node, and
the same augment-and-recompute on the way back up from an insert.

## Why a treap and not a BST

The bound is only worth anything on a balanced tree, and the input that breaks a
plain BST is the obvious one: intervals inserted in start order. So every node
carries a random priority and the insert rotates on it, which keeps the shape
independent of the key order. Measured, not asserted:

```
1000 sorted inserts -> height 22, aug_ok=True
```

22 levels for 1000 nodes is right where `4.3 · ln(1000) ≈ 30` would put a
random treap; a degenerate chain would be 1000.

## What pruning is actually worth

Three datasets, 800 intervals each, 500 random windows of width 40, counting
every node the query touches:

```
wide       n= 800  avg visited=  376.96  (47.1% of tree)  found/q=285.69  mismatches=0  height=21  aug_ok=True  max_overlap=420/420
short      n= 800  avg visited=   12.97  ( 1.6% of tree)  found/q=  0.42  mismatches=0  height=21  aug_ok=True  max_overlap=3/3
meetings   n= 800  avg visited=   58.02  ( 7.3% of tree)  found/q= 41.63  mismatches=0  height=22  aug_ok=True  max_overlap=43/43
```

Reading the table honestly, because the flattering row is misleading:

- **`short`** (starts uniform over 100k, lengths 1–20) is the case the structure
  is sold on: 12.97 nodes visited against a brute-force scan of 800, **61.7x
  fewer**, with only 1.6% of the tree touched.
- **`meetings`** (clustered starts, 15–60 minute durations) visits 58 nodes and
  returns 41.6 answers. 71.8% of the visited nodes are hits — near the output
  size, which is the real lower bound. The query has to *return* 42 intervals,
  so no index can be much cheaper.
- **`wide`** (starts uniform over 1000, lengths averaging half the span) visits
  377 nodes and returns **286 answers**. Only 2.1x better than scanning. This is
  not a bug in the pruning: when 36% of all intervals overlap every window, `k`
  is a third of `n` and the cost is dominated by hits, exactly as `O(log n + k)`
  predicts. An interval tree is the wrong tool for "everything overlaps
  everything" — the honest takeaway is that the bound is only impressive when
  intervals are short relative to the axis.

Every query in all three sets was compared against a brute-force scan on the
same data — **0 mismatches** — and stabbing each interval start gives the same
peak overlap as an independent sweep line (420, 3, 43).

## Closed intervals, so 5 is shared

Edge convention is where this class of structure quietly goes wrong, so it is
pinned in the demo output rather than only in a comment:

```
touching [0,5] and [5,9] at a point: [(0, 5), (5, 9)]
single-point [10,10] found at 10: [(10, 10)]
gap at 15: []
```

Half-open `[lo, hi)` is the other defensible choice — it makes
`overlaps` on adjacent intervals empty and is what you want for resource
booking. Closed is what you want for "who was in the building at 15:00". Pick
one and test the seam; the failure mode is a filtering bug that only shows up on
back-to-back events.

## What the tests pin

21 tests. The ones that could actually fail:

- **`check_augmentation`** walks the tree and compares every node's `max_hi`
  with the true subtree maximum, after random *and* sorted inserts. This is the
  whole correctness argument for skipping — if it drifts, answers stay right for
  a while and then quietly go missing.
- Brute-force agreement on 300 random windows, plus a separate test that every
  returned tag really shares a point with the query. A pruning bug loses
  results; a filter bug invents them. Both directions are covered.
- Height bounds after 2000 sorted and 2000 reverse-sorted inserts, so "the treap
  balances" is measured rather than believed.
- Pruning in both directions: `short` must visit under 10% of the tree, and
  `wide` must visit more than `short` on the same `n`. That second test is the
  one that keeps the note honest.
- A query past every interval must touch no more than the spine
  (`< height + 1` nodes), because the right-hand skip should fire at the root
  and stay fired.

Full suite: 221 tests, 21 of them for this demo.

## Where it breaks

- **Memory**: 7 slots per node, 88 bytes on this machine — one flat object, no
  nested containers, so the number is real and not the `getsizeof`-on-a-list
  trap. A list of interval tuples is smaller per item until you count the tuple
  objects; the win here is the index, not the storage.
- **No delete.** Removal means re-inserting the affected subtree or a full
  rebuild; neither is implemented, so the structure is append-only.
- **Duplicate intervals** are kept as separate nodes and both are returned, which
  is what you want for two bookings with identical times — but it means tags
  cannot be used as identity for dedupe.
- **Query cost tracks answers, not effort to find them**, so a window that
  legitimately covers a third of the data will behave like a scan. Measure `k`
  before blaming the tree.
