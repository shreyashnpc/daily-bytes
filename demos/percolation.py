"""Monte Carlo site percolation on a square lattice, solved with union-find.

Each site is open with probability p. Open neighbours merge into clusters.
The lattice "percolates" when some cluster joins the top row to the bottom
row — two virtual nodes (top, bottom) make that a single find() comparison.

Run: python3 demos/percolation.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from union_find import DisjointSet  # noqa: E402

class Lattice:
    """One percolation sample on an n x n grid at occupancy p."""

    def __init__(self, n: int, p: float, rng: random.Random) -> None:
        if n <= 0:
            raise ValueError("n must be positive")
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must be in [0, 1]")
        self.n = n
        self.p = p
        self.dsu = DisjointSet(n * n + 2)
        self._build(rng)

    def idx(self, row: int, col: int) -> int:
        return row * self.n + col

    def _build(self, rng: random.Random) -> None:
        n = self.n
        open_site = [[rng.random() < self.p for _ in range(n)] for _ in range(n)]
        self.open_site = open_site
        dsu = self.dsu
        top, bottom = n * n, n * n + 1  # virtual ids after the sites
        self.top, self.bottom = top, bottom
        for row in range(n):
            for col in range(n):
                if not open_site[row][col]:
                    continue
                here = self.idx(row, col)
                if row == 0:
                    dsu.union(here, top)
                if row == n - 1:
                    dsu.union(here, bottom)
                if col + 1 < n and open_site[row][col + 1]:
                    dsu.union(here, self.idx(row, col + 1))
                if row + 1 < n and open_site[row + 1][col]:
                    dsu.union(here, self.idx(row + 1, col))

    def percolates(self) -> bool:
        return self.dsu.connected(self.top, self.bottom)

    def largest_cluster(self) -> int:
        """Sites in the biggest real cluster, ignoring the virtual nodes."""
        sites = self.n * self.n
        sizes = [0] * (sites + 2)
        for site in range(sites):
            sizes[self.dsu.find(site)] += 1
        return max(sizes[:sites]) if sites else 0


def estimate_threshold(n: int, trials: int, rng: random.Random,
                       lo: float = 0.3, hi: float = 0.8, rounds: int = 14
                       ) -> Tuple[float, List[Tuple[float, float]]]:
    """Bisection on p; each point samples `trials` lattices."""
    trace: List[Tuple[float, float]] = []
    for _ in range(rounds):
        mid = (lo + hi) / 2
        hits = sum(Lattice(n, mid, rng).percolates() for _ in range(trials))
        rate = hits / trials
        trace.append((mid, rate))
        if rate >= 0.5:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2, trace


def _demo() -> None:
    rng = random.Random(2026)
    print("percolation check, n=30, 40 samples per p:")
    for p in (0.30, 0.50, 0.593, 0.70, 0.90):
        hits = sum(Lattice(30, p, rng).percolates() for _ in range(40))
        print(f"  p={p:.3f}  percolates in {hits:2d}/40 samples")

    grid = Lattice(30, 0.593, rng)
    print(f"\nlargest cluster at critical point: {grid.largest_cluster()} / "
          f"{grid.n * grid.n} sites")

    est, trace = estimate_threshold(32, 40, rng)
    print(f"\nestimated threshold for n=32: {est:.4f} (theory: ~0.5927)")
    for p, rate in trace:
        print(f"  p={p:.3f} -> {rate:.2f}")


if __name__ == "__main__":
    _demo()
