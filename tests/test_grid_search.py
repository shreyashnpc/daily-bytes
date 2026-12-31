"""Tests for demos/grid_search.py: optimality vs a plain relaxation reference."""

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "demos"))

from grid_search import (  # noqa: E402
    INF,
    bfs,
    best_bfs_blunder,
    dijkstra,
    distances_from,
    flat_grid,
    make_grid,
    move_cost,
    neighbours,
    path_cost,
    walls,
)


def cells(grid):
    return [
        (x, y)
        for y, row in enumerate(grid)
        for x, value in enumerate(row)
        if value is not None
    ]


def reference_cost(grid, start, goal):
    """Bellman-Ford on the directed move graph: no heap, no assumptions."""
    dist = {start: 0}
    nodes = cells(grid)
    for _ in range(len(nodes)):
        changed = False
        for node in nodes:
            if node not in dist:
                continue
            for cell, cost in neighbours(grid, node):
                candidate = dist[node] + cost
                if candidate < dist.get(cell, INF):
                    dist[cell] = candidate
                    changed = True
        if not changed:
            break
    return dist.get(goal, INF)


class TestGrids(unittest.TestCase):
    def test_same_seed_same_terrain(self):
        a = make_grid(random.Random(4), 9, 7)
        b = make_grid(random.Random(4), 9, 7)
        self.assertEqual(a, b)

    def test_heights_stay_in_range(self):
        grid = make_grid(random.Random(5), 12, 12, low=2, high=5)
        values = {value for row in grid for value in row}
        self.assertEqual(values, set(range(2, 6)))

    def test_inverted_range_is_rejected(self):
        with self.assertRaises(ValueError):
            make_grid(random.Random(6), 4, 4, low=7, high=3)
        with self.assertRaises(ValueError):
            make_grid(random.Random(6), 4, 4, low=0, high=3)

    def test_flat_grid_is_level(self):
        self.assertEqual({v for row in flat_grid(5, 3, level=4) for v in row}, {4})

    def test_move_costs_one_plus_climb(self):
        grid = [[1, 4], [1, 1]]
        self.assertEqual(move_cost(grid, (0, 0), (1, 0)), 1 + 3)
        self.assertEqual(move_cost(grid, (1, 1), (0, 1)), 1 + 0)

    def test_walls_block_neighbour_listing(self):
        grid = walls(flat_grid(3, 3), [(1, 0)])
        got = {cell for cell, _ in neighbours(grid, (1, 1))}
        self.assertEqual(got, {(0, 1), (2, 1), (1, 2)})


class TestDijkstraOptimality(unittest.TestCase):
    def test_matches_bellman_ford_on_random_terrain(self):
        for seed in range(12):
            grid = make_grid(random.Random(seed), 9, 9)
            goal = (8, 8)
            self.assertEqual(
                dijkstra(grid, (0, 0), goal).cost,
                reference_cost(grid, (0, 0), goal),
                f"seed {seed}",
            )

    def test_matches_bellman_ford_with_walls(self):
        rng = random.Random(77)
        for _ in range(8):
            grid = make_grid(rng, 10, 10)
            blocked = [(rng.randrange(1, 9), rng.randrange(10)) for _ in range(6)]
            walls(grid, blocked)
            got = dijkstra(grid, (0, 0), (9, 9)).cost
            want = reference_cost(grid, (0, 0), (9, 9))
            self.assertEqual(got, want)

    def test_unit_ground_walks_the_manhattan_distance(self):
        for size in (5, 25, 61):
            grid = flat_grid(size, size)
            res = dijkstra(grid, (0, 0), (size - 1, size - 1))
            self.assertEqual(res.cost, 2 * (size - 1))
            self.assertEqual(res.length, 2 * (size - 1))

    def test_every_cell_is_as_far_as_manhattan_on_unit_ground(self):
        size = 16
        dist = distances_from(flat_grid(size, size), (3, 4))
        for (x, y), d in dist.items():
            self.assertEqual(d, abs(x - 3) + abs(y - 4))

    def test_a_longer_route_can_be_cheaper(self):
        # A mesa (height 9) blocks the straight column: climbing it twice costs
        # 16 extra, while walking around its 6-cell width costs 12 extra.
        grid = flat_grid(15, 21)
        for y in range(7, 14):
            for x in range(6):
                grid[y][x] = 9
        res = dijkstra(grid, (0, 0), (0, 20))
        self.assertEqual(res.cost, 32)
        self.assertEqual(res.length, 32)
        self.assertGreater(res.length, 20)


class TestPaths(unittest.TestCase):
    def helpers(self, grid, start=(0, 0), goal=None):
        return grid, dijkstra(grid, start, goal)

    def test_path_starts_at_start_and_ends_at_goal(self):
        grid = make_grid(random.Random(3), 14, 11)
        res = dijkstra(grid, (1, 2), (12, 9))
        self.assertEqual(res.path[0], (1, 2))
        self.assertEqual(res.path[-1], (12, 9))

    def test_path_steps_are_adjacent(self):
        grid = make_grid(random.Random(9), 12, 12)
        res = dijkstra(grid)
        for (x0, y0), (x1, y1) in zip(res.path, res.path[1:]):
            self.assertEqual(abs(x0 - x1) + abs(y0 - y1), 1)

    def test_reported_cost_is_what_the_path_costs(self):
        for seed in range(6):
            grid = make_grid(random.Random(seed), 11, 13)
            res = dijkstra(grid, (0, 0), (10, 12))
            self.assertEqual(res.cost, path_cost(grid, res.path))
            self.assertEqual(res.length, len(res.path) - 1)

    def test_start_equals_goal(self):
        grid = flat_grid(5, 5)
        res = dijkstra(grid, (2, 2), (2, 2))
        self.assertEqual((res.cost, res.length, res.expanded), (0, 0, 1))

    def test_empty_path_costs_infinite(self):
        self.assertEqual(path_cost(flat_grid(2, 2), ()), INF)

    def test_a_jumping_path_is_rejected(self):
        with self.assertRaises(ValueError):
            path_cost(flat_grid(3, 3), [(0, 0), (2, 0)])

    def test_a_path_through_a_wall_is_rejected(self):
        grid = walls(flat_grid(3, 3), [(1, 1)])
        with self.assertRaises(ValueError):
            path_cost(grid, [(0, 0), (1, 0), (1, 1)])

    def test_path_never_leaves_the_grid(self):
        grid = make_grid(random.Random(13), 15, 9)
        res = dijkstra(grid, (14, 0), (0, 8))
        for x, y in res.path:
            self.assertTrue(0 <= x < 15 and 0 <= y < 9)


class TestBoundaries(unittest.TestCase):
    def test_goal_behind_a_full_wall_is_unreachable(self):
        grid = walls(flat_grid(9, 5), [(4, y) for y in range(5)])
        res = dijkstra(grid, (0, 0), (8, 4))
        self.assertEqual(res.cost, INF)
        self.assertEqual(res.path, ())

    def test_a_walled_start_has_no_route(self):
        grid = walls(flat_grid(5, 5), [(0, 0)])
        self.assertEqual(dijkstra(grid, (0, 0), (4, 4)).cost, INF)

    def test_a_walled_goal_has_no_route(self):
        grid = walls(flat_grid(5, 5), [(4, 4)])
        self.assertEqual(dijkstra(grid, (0, 0), (4, 4)).cost, INF)

    def test_single_cell_grid(self):
        res = dijkstra(flat_grid(1, 1))
        self.assertEqual((res.cost, res.length), (0, 0))


class TestLazyDeletion(unittest.TestCase):
    def test_stale_entries_exist_and_are_skipped(self):
        grid = make_grid(random.Random(21), 30, 30)
        res = dijkstra(grid)
        self.assertGreater(res.skipped, 0)
        self.assertGreater(res.pushed, res.expanded)

    def test_every_push_is_either_expanded_or_skipped(self):
        grid = make_grid(random.Random(22), 24, 24)
        res = dijkstra(grid)
        # Pushes that never pop are still in the heap when the goal is popped,
        # so the identity only bounds them from above.
        self.assertLessEqual(res.expanded + res.skipped, res.pushed)

    def test_flat_ground_never_improves_a_cell(self):
        # Symmetric costs plus ordered pops: the first relaxation is final.
        res = dijkstra(flat_grid(25, 25))
        self.assertEqual(res.skipped, 0)
        self.assertEqual(res.pushed, 25 * 25)


class TestBfsBaseline(unittest.TestCase):
    def test_on_flat_ground_bfs_matches_dijkstra(self):
        grid = flat_grid(21, 21)
        self.assertEqual(bfs(grid).cost, dijkstra(grid).cost)

    def test_bfs_never_beats_the_cost_optimum(self):
        for seed in range(15):
            grid = make_grid(random.Random(seed), 18, 18)
            self.assertGreaterEqual(bfs(grid).cost, dijkstra(grid).cost)

    def test_bfs_uses_fewer_or_equal_steps(self):
        for seed in range(10):
            grid = make_grid(random.Random(seed), 16, 16)
            self.assertLessEqual(bfs(grid).length, dijkstra(grid).length)

    def test_worst_case_helper_returns_a_real_optimum(self):
        _seed, grid, hop, cheap = best_bfs_blunder(size=14, seeds=range(20))
        self.assertEqual(cheap.cost, reference_cost(grid, (0, 0), (13, 13)))
        self.assertGreaterEqual(hop.cost, cheap.cost)


if __name__ == "__main__":
    unittest.main()
