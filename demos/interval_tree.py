"""Interval tree: answer "which intervals overlap this range?" in O(log n + k).

A treap keyed by interval start, augmented with the largest end in each
subtree. When a subtree's `max_hi` cannot reach the query's low end, or the
node's start is already past the query's high end, the whole subtree is
skipped. Closed intervals: [0, 5] and [5, 9] share the point 5.

The demo prints measured pruning, not a promise of it: for long uniform
intervals almost nothing gets pruned, because every subtree's max_hi reaches
across any query.
"""

import random

QUERY_WIDTH = 40
QUERIES = 500


class _Node:
    __slots__ = ("lo", "hi", "tag", "prio", "left", "right", "max_hi")

    def __init__(self, lo, hi, tag, prio):
        self.lo = lo
        self.hi = hi
        self.tag = tag
        self.prio = prio
        self.left = None
        self.right = None
        self.max_hi = hi


def _update(node):
    m = node.hi
    if node.left is not None and node.left.max_hi > m:
        m = node.left.max_hi
    if node.right is not None and node.right.max_hi > m:
        m = node.right.max_hi
    node.max_hi = m


def _rot_right(y):
    x = y.left
    y.left = x.right
    x.right = y
    _update(y)
    _update(x)
    return x


def _rot_left(x):
    y = x.right
    x.right = y.left
    y.left = x
    _update(x)
    _update(y)
    return y


def _insert(node, lo, hi, tag, prio):
    if node is None:
        return _Node(lo, hi, tag, prio)
    if (lo, hi) < (node.lo, node.hi):
        node.left = _insert(node.left, lo, hi, tag, prio)
        if node.left.prio > node.prio:
            node = _rot_right(node)
    else:
        node.right = _insert(node.right, lo, hi, tag, prio)
        if node.right.prio > node.prio:
            node = _rot_left(node)
    _update(node)
    return node


def _query(node, lo, hi, out, visited):
    if node is None:
        return
    visited[0] += 1
    if node.lo <= hi and lo <= node.hi:
        out.append(node.tag)
    # Left subtree: keys are < node.lo, so only reach matters.
    if node.left is not None and node.left.max_hi >= lo:
        _query(node.left, lo, hi, out, visited)
    # Right subtree: every key there is >= node.lo, so if the node's own start
    # is already past the query, no right-hand interval can start soon enough.
    if node.lo <= hi:
        _query(node.right, lo, hi, out, visited)


class IntervalTree:
    def __init__(self, seed=0):
        self._rng = random.Random(seed)
        self._root = None
        self._n = 0

    def insert(self, lo, hi, tag=None):
        if lo > hi:
            raise ValueError("interval start must not exceed its end")
        tag = (lo, hi) if tag is None else tag
        self._root = _insert(self._root, lo, hi, tag, self._rng.random())
        self._n += 1

    def overlaps(self, lo, hi):
        """Tags of every interval sharing at least one point with [lo, hi]."""
        out, visited = [], [0]
        _query(self._root, lo, hi, out, visited)
        return out, visited[0]

    def stab(self, point):
        return self.overlaps(point, point)

    def items(self):
        """Intervals as (lo, hi, tag), in start order."""
        out, stack, node = [], [], self._root
        while stack or node is not None:
            while node is not None:
                stack.append(node)
                node = node.left
            node = stack.pop()
            out.append((node.lo, node.hi, node.tag))
            node = node.right
        return out

    def height(self):
        def walk(node):
            if node is None:
                return 0
            return 1 + max(walk(node.left), walk(node.right))

        return walk(self._root)

    def check_augmentation(self):
        """True when every node's max_hi equals the true subtree maximum."""
        def walk(node):
            if node is None:
                return True, None
            ok_l, m_l = walk(node.left)
            ok_r, m_r = walk(node.right)
            truth = node.hi
            for m in (m_l, m_r):
                if m is not None and m > truth:
                    truth = m
            return ok_l and ok_r and node.max_hi == truth, truth

        return walk(self._root)[0]

    def __len__(self):
        return self._n


def brute(intervals, lo, hi):
    return [tag for a, b, tag in intervals if a <= hi and lo <= b]


def sweep_max_overlap(items):
    """Max number of closed intervals sharing a point, by sweep line."""
    events = []
    for a, b, _ in items:
        events.append((a, 0))  # starts sort before ends at the same point
        events.append((b, 1))
    events.sort()
    cur = best = 0
    for _, kind in events:
        if kind == 0:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur -= 1
    return best


def make_wide(rng, n, span=1000):
    """Uniform intervals as long as the span: worst case for pruning."""
    out = []
    for i in range(n):
        a = rng.randrange(span)
        out.append((a, min(span, a + rng.randrange(span)), f"wide-{i}"))
    return out


def make_short(rng, n, span=100_000, max_len=20):
    out = []
    for i in range(n):
        a = rng.randrange(span - max_len)
        out.append((a, a + rng.randrange(1, max_len), f"short-{i}"))
    return out


def make_meetings(rng, n, day=1440):
    """Back-to-back-ish meetings: short, locally clustered."""
    out, t = [], rng.randrange(60)
    for i in range(n):
        t += rng.randrange(5, 90)
        if t >= day:
            t = rng.randrange(day - 120)
        out.append((t, t + rng.randrange(15, 60), f"meet-{i}"))
    return out


def measure(name, items, queries, lo_bound, hi_bound):
    tree = IntervalTree(seed=7)
    for a, b, tag in items:
        tree.insert(a, b, tag)
    rng = random.Random(99)  # its own stream: queries stay comparable per row
    visited = hit = mismatched = 0
    for _ in range(queries):
        q_lo = rng.randrange(lo_bound, hi_bound - QUERY_WIDTH)
        q_hi = q_lo + QUERY_WIDTH
        got, v = tree.overlaps(q_lo, q_hi)
        visited += v
        hit += len(got)
        if sorted(got) != sorted(brute(items, q_lo, q_hi)):
            mismatched += 1
    max_overlap_tree = 0
    for a, _, _ in items:
        found, _ = tree.stab(a)
        max_overlap_tree = max(max_overlap_tree, len(found))
    print(
        f"{name:<10} n={len(items):>4}  avg visited={visited / queries:8.2f}"
        f"  ({visited / queries / len(items):5.1%} of tree)"
        f"  found/q={hit / queries:6.2f}  mismatches={mismatched}"
        f"  height={tree.height():>2}  aug_ok={tree.check_augmentation()}"
        f"  max_overlap={max_overlap_tree}/{sweep_max_overlap(items)}"
    )
    return mismatched


def main():
    rng = random.Random(2026)
    print(f"{QUERIES} queries of width {QUERY_WIDTH}, closed intervals\n")
    total = 0
    total += measure("wide", make_wide(rng, 800), QUERIES, 0, 1000)
    total += measure("short", make_short(rng, 800), QUERIES, 0, 100_000)
    total += measure("meetings", make_meetings(rng, 800), QUERIES, 0, 1440)
    print(f"\nmismatches against brute force: {total}")

    tiny = IntervalTree(seed=1)
    for a, b in [(0, 5), (5, 9), (10, 10), (20, 30)]:
        tiny.insert(a, b)
    print("touching [0,5] and [5,9] at a point:",
          sorted(tiny.stab(5)[0]))
    print("single-point [10,10] found at 10:", tiny.stab(10)[0])
    print("gap at 15:", tiny.stab(15)[0])

    ordered = IntervalTree(seed=2)
    for i in range(1000):
        ordered.insert(i, i + 5, i)  # sorted input, the treap must still balance
    print(f"1000 sorted inserts -> height {ordered.height()}, "
          f"aug_ok={ordered.check_augmentation()}")


if __name__ == "__main__":
    main()
