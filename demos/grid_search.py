"""Weighted grid search: Dijkstra over a binary heap, with BFS as the baseline.

A grid is a list of rows of integer heights; moving from one cell to an
orthogonal neighbour costs ``1 + abs(height difference)`` -- one step, plus
the climb. Flat ground is therefore unit cost and the cheapest route is the
Manhattan distance, while hills make a longer detour genuinely cheaper.

The heap is lazy: there is no decrease-key, every relaxation pushes a new
entry and a pop whose distance is stale gets discarded. Because edge weights
differ per edge, the first relaxation of a cell is not always final, so the
stale entries are real -- ``Result`` counts pushes and skips separately from
expansions to make that visible.
"""

from __future__ import annotations

import heapq
import random
from collections import deque
from dataclasses import dataclass

INF = float("inf")

STEPS = ((1, 0), (-1, 0), (0, 1), (0, -1))


@dataclass(frozen=True)
class Result:
    """Outcome of one search, with the bookkeeping needed to compare runs."""

    cost: float
    path: tuple
    expanded: int
    pushed: int
    skipped: int

    @property
    def length(self) -> int:
        return len(self.path) - 1

    def __repr__(self) -> str:
        return (
            f"Result(cost={self.cost}, steps={self.length}, "
            f"expanded={self.expanded}, pushed={self.pushed}, skipped={self.skipped})"
        )


def make_grid(rng: random.Random, width: int, height: int, low: int = 1, high: int = 9):
    """Random terrain: every cell is a height between ``low`` and ``high``."""
    if low < 1 or high < low:
        raise ValueError("need 1 <= low <= high")
    return [[rng.randint(low, high) for _ in range(width)] for _ in range(height)]


def flat_grid(width: int, height: int, level: int = 1):
    return [[level] * width for _ in range(height)]


def walls(grid, cells):
    """Set cells to an impassable marker. Returns the grid for chaining."""
    for x, y in cells:
        grid[y][x] = None
    return grid


def move_cost(grid, node, cell) -> int:
    """One step plus the climb: flat ground costs 1, a height-5 wall of a
    hill costs 6 to get over."""
    return 1 + abs(grid[cell[1]][cell[0]] - grid[node[1]][node[0]])


def neighbours(grid, node):
    """Yield ``(cell, cost)`` for each open 4-neighbour of ``node``."""
    x, y = node
    height = len(grid)
    width = len(grid[0])
    for dx, dy in STEPS:
        nx, ny = x + dx, y + dy
        if 0 <= nx < width and 0 <= ny < height:
            cell = (nx, ny)
            if grid[ny][nx] is not None:
                yield cell, move_cost(grid, node, cell)


def reconstruct(parent: dict, goal):
    path = [goal]
    while path[-1] in parent:
        path.append(parent[path[-1]])
    path.reverse()
    return tuple(path)


def path_cost(grid, path) -> float:
    """Cost of walking ``path``; raise if a step is not adjacent or hits a wall."""
    if not path:
        return INF
    total = 0
    for node, cell in zip(path, path[1:]):
        x0, y0 = node
        x1, y1 = cell
        if abs(x0 - x1) + abs(y0 - y1) != 1:
            raise ValueError(f"path jumps from {node} to {cell}")
        if grid[y1][x1] is None:
            raise ValueError(f"path crosses a wall at {cell}")
        total += move_cost(grid, node, cell)
    return total


def dijkstra(grid, start=(0, 0), goal=None) -> Result:
    """Cheapest path, expanding cells in order of distance from the start."""
    if goal is None:
        goal = (len(grid[0]) - 1, len(grid) - 1)
    if grid[start[1]][start[0]] is None or grid[goal[1]][goal[0]] is None:
        return Result(INF, (), 0, 0, 0)

    dist = {start: 0}
    parent = {}
    heap = [(0, start)]
    expanded = skipped = 0
    pushed = 1
    while heap:
        d, node = heapq.heappop(heap)
        if d > dist.get(node, INF):
            skipped += 1
            continue
        expanded += 1
        if node == goal:
            return Result(d, reconstruct(parent, goal), expanded, pushed, skipped)
        for cell, cost in neighbours(grid, node):
            nd = d + cost
            if nd < dist.get(cell, INF):
                dist[cell] = nd
                parent[cell] = node
                heapq.heappush(heap, (nd, cell))
                pushed += 1
    return Result(INF, (), expanded, pushed, skipped)


def distances_from(grid, start=(0, 0)) -> dict:
    """Cost of the cheapest path to every reachable cell."""
    dist = {start: 0}
    heap = [(0, start)]
    while heap:
        d, node = heapq.heappop(heap)
        if d > dist.get(node, INF):
            continue
        for cell, cost in neighbours(grid, node):
            nd = d + cost
            if nd < dist.get(cell, INF):
                dist[cell] = nd
                heapq.heappush(heap, (nd, cell))
    return dist


def bfs(grid, start=(0, 0), goal=None) -> Result:
    """Fewest-steps path, ignoring height changes; reports its real cost too."""
    if goal is None:
        goal = (len(grid[0]) - 1, len(grid) - 1)
    seen = {start}
    parent = {}
    queue = deque([start])
    expanded = 0
    while queue:
        node = queue.popleft()
        expanded += 1
        if node == goal:
            path = reconstruct(parent, goal)
            return Result(path_cost(grid, path), path, expanded, 0, 0)
        for cell, _cost in neighbours(grid, node):
            if cell not in seen:
                seen.add(cell)
                parent[cell] = node
                queue.append(cell)
    return Result(INF, (), expanded, 0, 0)


def best_bfs_blunder(size=30, seeds=range(100)):
    """Seed whose fewest-steps route costs the most relative to the cheapest one.

    Both searches see the same terrain; the loser is the one that ignores the
    climb. Returns ``(seed, grid, bfs_result, dijkstra_result)``.
    """
    worst = None
    for seed in seeds:
        terrain = make_grid(random.Random(seed), size, size)
        hop = bfs(terrain)
        cheap = dijkstra(terrain)
        ratio = hop.cost / cheap.cost
        if worst is None or ratio > worst[0]:
            worst = (ratio, seed, terrain, hop, cheap)
    _ratio, seed, terrain, hop, cheap = worst
    return seed, terrain, hop, cheap


def show(grid, limit=24):
    """Tiny ASCII view: height digit per cell, ``#`` for a wall."""
    for row in grid[:limit]:
        print("".join("#" if cell is None else str(cell) for cell in row[:limit]))


def main() -> None:
    print("same terrain, fewest steps vs cheapest cost (worst of 100 seeded 30x30 grids)")
    seed, _terrain, by_hops, by_cost = best_bfs_blunder()
    print(f"  seed {seed}, BFS      : {by_hops}")
    print(f"  seed {seed}, Dijkstra : {by_cost}")
    print(
        f"  BFS pays {by_hops.cost / by_cost.cost:.2f}x the cheap cost "
        f"for {by_hops.length} fewer steps"
    )

    print("\nrandom terrain, cheapest corner-to-corner route")
    print(f"  {'grid':>9}  {'cost':>6}  {'steps':>5}  {'expanded':>8}  {'pushed':>7}  {'skipped':>7}")
    for size in (20, 40, 80):
        rng = random.Random(size)
        terrain = make_grid(rng, size, size)
        res = dijkstra(terrain, (0, 0), (size - 1, size - 1))
        print(
            f"  {size:>4}x{size:<4}  {res.cost:>6}  {res.length:>5}"
            f"  {res.expanded:>8}  {res.pushed:>7}  {res.skipped:>7}"
        )

    print("\nflat ground: cost and step count must agree with Manhattan distance")
    for size in (10, 30):
        res = dijkstra(flat_grid(size, size), (0, 0), (size - 1, size - 1))
        manhattan = 2 * (size - 1)
        print(f"  {size:>2}x{size:<2} cost={res.cost:>3} steps={res.length:>3} manhattan={manhattan:>3}")

    print("\nunreachable goal behind a full wall")
    blocked = flat_grid(12, 6)
    walls(blocked, [(6, y) for y in range(6)])
    res = dijkstra(blocked, (0, 0), (11, 5))
    print(f"  cost={res.cost} path={res.path} expanded={res.expanded}")


if __name__ == "__main__":
    main()
