"""Disjoint-set union (union-find) over integer ids 0..n-1.

Union by size keeps trees shallow; path halving keeps lookups near-constant
without recursion. Both are iterative, so a 10M-element set is safe on the
default stack.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

Edge = Tuple[int, int, int]  # (u, v, weight)


class DisjointSet:
    """Union-find with union by size and path halving."""

    __slots__ = ("_parent", "_size", "_components")

    def __init__(self, n: int) -> None:
        if n < 0:
            raise ValueError("size must be non-negative")
        self._parent = list(range(n))
        self._size = [1] * n
        self._components = n

    def __len__(self) -> int:
        return len(self._parent)

    @property
    def components(self) -> int:
        return self._components

    def _check(self, x: int) -> None:
        if not isinstance(x, int):
            raise TypeError("ids must be ints")
        if not 0 <= x < len(self._parent):
            raise IndexError(f"id {x} out of range 0..{len(self._parent) - 1}")

    def find(self, x: int) -> int:
        """Return the representative of x's set, halving the path on the way."""
        self._check(x)
        parent = self._parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        """Merge the sets of a and b. False when they were already joined."""
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        size = self._size
        if size[ra] < size[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        size[ra] += size[rb]
        self._components -= 1
        return True

    def connected(self, a: int, b: int) -> bool:
        return self.find(a) == self.find(b)

    def component_sizes(self) -> List[int]:
        """Sizes of every current set, largest first."""
        size = self._size
        return sorted(
            (size[i] for i in range(len(size)) if self._parent[i] == i),
            reverse=True,
        )

    def groups(self) -> Dict[int, List[int]]:
        """Map representative -> sorted members."""
        out: Dict[int, List[int]] = {}
        for i in range(len(self._parent)):
            out.setdefault(self.find(i), []).append(i)
        return out

    def depth(self, x: int) -> int:
        """Steps from x to its root; used by tests to prove trees stay flat."""
        self._check(x)
        steps = 0
        while self._parent[x] != x:
            x = self._parent[x]
            steps += 1
        return steps


def redundant_edges(n: int, edges: Iterable[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Edges that close a cycle in an undirected graph, in input order."""
    dsu = DisjointSet(n)
    red: List[Tuple[int, int]] = []
    for u, v in edges:
        if not dsu.union(u, v):
            red.append((u, v))
    return red


def mst_weight(n: int, edges: Sequence[Edge]) -> Tuple[int, List[Edge]]:
    """Kruskal: minimum spanning forest weight and the chosen edges."""
    dsu = DisjointSet(n)
    total = 0
    chosen: List[Edge] = []
    for u, v, w in sorted(edges, key=lambda e: e[2]):
        if dsu.union(u, v):
            total += w
            chosen.append((u, v, w))
    return total, chosen


def _demo() -> None:
    # Cables between eight relay stations: one proposed link is redundant.
    links = [(0, 1), (1, 2), (3, 4), (2, 3), (5, 6), (6, 7), (7, 5), (0, 3)]
    dsu = DisjointSet(8)
    accepted = []
    for u, v in links:
        if dsu.union(u, v):
            accepted.append((u, v))
    print("accepted:", accepted)
    print("components:", dsu.components, "sizes:", dsu.component_sizes())
    print("redundant:", redundant_edges(8, links))
    print("max depth:", max(dsu.depth(i) for i in range(8)))

    graph = [
        (0, 1, 4), (0, 2, 1), (2, 1, 2), (1, 3, 5),
        (2, 3, 8), (3, 4, 3), (2, 4, 7),
    ]
    total, chosen = mst_weight(5, graph)
    print("mst weight:", total)
    print("mst edges:", chosen)


if __name__ == "__main__":
    _demo()
