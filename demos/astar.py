"""A* on the weighted grids from ``grid_search``: a heuristic, and its price.

The grid costs one per step plus the climb, so every move costs at least 1.
Manhattan distance is therefore an admissible lower bound on the remaining
cost, and multiplying it by a factor above 1 makes it inadmissible -- which is
exactly the knob weighted A* turns to trade optimality for expansions.

Both searches share the same lazy-heap shape as ``dijkstra``: push on
relaxation, drop stale or already-closed pops. With an inconsistent (scaled)
heuristic the closed set is what gives up the optimum, not a bug in the heap.
"""

from __future__ import annotations

import heapq
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from grid_search import (  # noqa: E402
    INF,
    Result,
    dijkstra,
    flat_grid,
    make_grid,
    neighbours,
    path_cost,
    reconstruct,
    walls,
)


def manhattan(node, goal) -> int:
    return abs(node[0] - goal[0]) + abs(node[1] - goal[1])


def astar(grid, start=(0, 0), goal=None, weight=1.0, heuristic=manhattan, tie_break="deep") -> Result:
    """Cheapest path with ``f = g + weight * h``; optimal only while
    ``weight * h`` never overestimates the remaining cost (``weight <= 1``).

    ``tie_break="deep"`` orders equal-f entries by larger g. On a uniform grid
    every cell lies on a shortest path, so f ties everywhere; preferring the
    deepest entry turns a full-grid sweep into a corridor walk.
    """
    if goal is None:
        goal = (len(grid[0]) - 1, len(grid) - 1)
    if grid[start[1]][start[0]] is None or grid[goal[1]][goal[0]] is None:
        return Result(INF, (), 0, 0, 0)

    def entry(f, g, cell):
        return (f, -g if tie_break == "deep" else g, g, cell)

    best = {start: 0}
    parent = {}
    closed = set()
    heap = [entry(weight * heuristic(start, goal), 0, start)]
    expanded = skipped = 0
    pushed = 1
    while heap:
        _f, _tie, g, node = heapq.heappop(heap)
        if node in closed or g > best.get(node, INF):
            skipped += 1
            continue
        closed.add(node)
        expanded += 1
        if node == goal:
            return Result(g, reconstruct(parent, goal), expanded, pushed, skipped)
        for cell, cost in neighbours(grid, node):
            ng = g + cost
            if ng < best.get(cell, INF):
                best[cell] = ng
                parent[cell] = node
                heapq.heappush(heap, entry(ng + weight * heuristic(cell, goal), ng, cell))
                pushed += 1
    return Result(INF, (), expanded, pushed, skipped)


def heuristic_is_consistent(grid, goal, weight=1.0, heuristic=manhattan) -> bool:
    """Check ``h(n) <= cost(n, m) + h(m)`` for every open move, and h(goal) == 0."""
    if heuristic(goal, goal) != 0:
        return False
    for y, row in enumerate(grid):
        for x, value in enumerate(row):
            if value is None:
                continue
            node = (x, y)
            for cell, cost in neighbours(grid, node):
                if weight * heuristic(node, goal) > cost + weight * heuristic(cell, goal):
                    return False
    return True


def walled_terrain(seed, size=20, wall_count=30):
    """Random heights plus scattered walls -- the awkward case for A*."""
    rng = random.Random(seed)
    grid = make_grid(rng, size, size)
    for _ in range(wall_count):
        walls(grid, [(rng.randrange(size), rng.randrange(size))])
    return grid


def tradeoff(size=20, seeds=range(60), weights=(1.0, 1.5, 2.0, 3.0, 5.0)):
    """Per weight: instances compared, A* expansions, mean and worst cost gap."""
    rows = []
    baseline = 0
    for weight in weights:
        gaps = []
        expansions = 0
        worst = (0.0, None)
        for seed in seeds:
            grid = walled_terrain(seed, size)
            goal = (size - 1, size - 1)
            if grid[0][0] is None or grid[goal[1]][goal[0]] is None:
                continue
            optimal = dijkstra(grid, (0, 0), goal)
            guess = astar(grid, (0, 0), goal, weight=weight)
            if optimal.cost == INF or guess.cost == INF:
                continue
            gap = 100.0 * (guess.cost - optimal.cost) / optimal.cost
            gaps.append(gap)
            expansions += guess.expanded
            baseline += optimal.expanded if weight == weights[0] else 0
            if gap > worst[0]:
                worst = (gap, seed)
        if gaps:
            rows.append(
                (weight, len(gaps), expansions, sum(gaps) / len(gaps), worst[0], worst[1])
            )
    return rows, baseline


def main() -> None:
    print("heuristic consistency: admissibility needs weight * manhattan <= cheapest move")
    for label, grid in (
        ("flat 20x20", flat_grid(20, 20)),
        ("random 20x20", make_grid(random.Random(1), 20, 20)),
    ):
        goal = (19, 19)
        unit = heuristic_is_consistent(grid, goal)
        scaled = heuristic_is_consistent(grid, goal, weight=1.5)
        print(f"  {label:<14} w=1.0 consistent={unit}   w=1.5 consistent={scaled}")

    print("\ncorner-to-corner on random terrain, heights 1..9")
    print(f"  {'grid':>9}  {'cost':>5}  {'dij.exp':>8}  {'a*.exp':>7}  {'ratio':>6}  {'a* cost':>7}")
    for size in (20, 30, 40, 60):
        grid = make_grid(random.Random(size), size, size)
        goal = (size - 1, size - 1)
        opt = dijkstra(grid, (0, 0), goal)
        star = astar(grid, (0, 0), goal)
        print(
            f"  {size:>4}x{size:<4}  {opt.cost:>5}  {opt.expanded:>8}  {star.expanded:>7}"
            f"  {star.expanded / opt.expanded:>6.2f}  {star.cost:>7}"
        )

    print("\nflat ground, where f ties on every cell of every shortest path")
    for size in (20, 40):
        grid = flat_grid(size, size)
        goal = (size - 1, size - 1)
        opt = dijkstra(grid, (0, 0), goal)
        deep = astar(grid, (0, 0), goal, tie_break="deep")
        shallow = astar(grid, (0, 0), goal, tie_break="shallow")
        print(
            f"  {size:>2}x{size:<2} dijkstra={opt.expanded:>4}"
            f"  astar-deep={deep.expanded:>3}  astar-shallow={shallow.expanded:>4}"
            f"  cost={deep.cost}/{opt.cost}"
        )

    print("\nprice of an optimistic heuristic: 20x20 with 30 walls, 50+ instances per row")
    rows, baseline = tradeoff()
    print(f"  dijkstra baseline expansions per instance: {baseline / rows[0][1]:.1f}")
    print(f"  {'weight':>6}  {'n':>3}  {'a* exp/inst':>11}  {'mean gap':>8}  {'worst gap':>9}  {'worst seed':>10}")
    for weight, count, expansions, mean_gap, worst_gap, worst_seed in rows:
        print(
            f"  {weight:>6.1f}  {count:>3}  {expansions / count:>11.1f}"
            f"  {mean_gap:>7.2f}%  {worst_gap:>8.2f}%  {str(worst_seed):>10}"
        )

    print("\nthe suboptimal route at weight 3.0, checked against the ground cost")
    grid = walled_terrain(49)
    goal = (19, 19)
    optimal = dijkstra(grid, (0, 0), goal)
    greedy = astar(grid, (0, 0), goal, weight=3.0)
    print(f"  dijkstra cost={optimal.cost} steps={optimal.length} expanded={optimal.expanded}")
    print(f"  weighted cost={greedy.cost} steps={greedy.length} expanded={greedy.expanded}")
    print(f"  path cost recomputed from heights: {path_cost(grid, greedy.path)} (reported {greedy.cost})")

    print("\ngoal behind a full wall column")
    blocked = walls(flat_grid(15, 8), [(7, y) for y in range(8)])
    res = astar(blocked, (0, 0), (14, 7))
    print(f"  cost={res.cost} path={res.path} expanded={res.expanded}")


if __name__ == "__main__":
    main()
