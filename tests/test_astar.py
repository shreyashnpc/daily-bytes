"""Tests for demos/astar.py: optimality, the consistency check, and the price."""

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "demos"))

from astar import (  # noqa: E402
    astar,
    heuristic_is_consistent,
    manhattan,
    tradeoff,
    walled_terrain,
)
from grid_search import (  # noqa: E402
    INF,
    dijkstra,
    distances_from,
    flat_grid,
    make_grid,
    path_cost,
    walls,
)


class TestOptimality(unittest.TestCase):
    def test_matches_dijkstra_on_random_terrain(self):
        for seed in range(15):
            grid = make_grid(random.Random(seed), 12, 12)
            goal = (11, 11)
            self.assertEqual(
                astar(grid, (0, 0), goal).cost,
                dijkstra(grid, (0, 0), goal).cost,
                f"seed {seed}",
            )

    def test_matches_dijkstra_with_scattered_walls(self):
        for seed in range(15):
            grid = walled_terrain(seed, size=14)
            goal = (13, 13)
            got = astar(grid, (0, 0), goal)
            want = dijkstra(grid, (0, 0), goal)
            self.assertEqual(got.cost, want.cost, f"seed {seed}")
            if got.cost < INF:
                self.assertEqual(path_cost(grid, got.path), got.cost)

    def test_start_equals_goal(self):
        res = astar(flat_grid(6, 6), (3, 3), (3, 3))
        self.assertEqual((res.cost, res.length, res.expanded), (0, 0, 1))

    def test_a_zero_heuristic_is_plain_dijkstra(self):
        grid = make_grid(random.Random(8), 10, 10)
        goal = (9, 9)
        res = astar(grid, (0, 0), goal, heuristic=lambda node, g: 0)
        self.assertEqual(res.cost, dijkstra(grid, (0, 0), goal).cost)

    def test_unreachable_goal(self):
        grid = walls(flat_grid(11, 4), [(5, y) for y in range(4)])
        res = astar(grid, (0, 0), (10, 3))
        self.assertEqual((res.cost, res.path), (INF, ()))

    def test_walled_start_and_goal(self):
        self.assertEqual(astar(walls(flat_grid(4, 4), [(0, 0)]), (0, 0), (3, 3)).cost, INF)
        self.assertEqual(astar(walls(flat_grid(4, 4), [(3, 3)]), (0, 0), (3, 3)).cost, INF)

    def test_paths_are_adjacent_and_inside_the_grid(self):
        grid = walled_terrain(3, size=16)
        res = astar(grid, (0, 0), (15, 15))
        for (x0, y0), (x1, y1) in zip(res.path, res.path[1:]):
            self.assertEqual(abs(x0 - x1) + abs(y0 - y1), 1)
            self.assertTrue(0 <= x1 < 16 and 0 <= y1 < 16)


class TestHeuristic(unittest.TestCase):
    def test_manhattan_is_the_exact_remaining_cost_on_flat_ground(self):
        size = 14
        goal = (2, 3)
        exact = distances_from(flat_grid(size, size), goal)
        for node, cost in exact.items():
            self.assertEqual(manhattan(node, goal), cost)

    def test_unit_heuristic_is_consistent(self):
        self.assertTrue(heuristic_is_consistent(flat_grid(12, 12), (11, 11)))
        self.assertTrue(
            heuristic_is_consistent(walled_terrain(5, size=12), (11, 11))
        )

    def test_scaled_heuristic_is_inconsistent_but_admissible_is_not(self):
        # A step toward the goal lowers h by 1.5 while costing 1: the bound
        # h(n) <= cost + h(next) fails by 0.5 on every move at weight 1.5.
        grid = flat_grid(6, 6)
        self.assertFalse(heuristic_is_consistent(grid, (5, 5), weight=1.5))
        self.assertTrue(heuristic_is_consistent(grid, (5, 5), weight=1.0))

    def test_heuristic_is_zero_at_the_goal(self):
        self.assertEqual(manhattan((4, 4), (4, 4)), 0)


class TestTieBreaking(unittest.TestCase):
    def test_deep_tie_break_walks_one_corridor(self):
        for size in (12, 20, 40):
            res = astar(flat_grid(size, size), (0, 0), (size - 1, size - 1), tie_break="deep")
            self.assertEqual(res.expanded, 2 * size - 1)

    def test_shallow_tie_break_sweeps_the_whole_grid(self):
        size = 20
        res = astar(flat_grid(size, size), (0, 0), (size - 1, size - 1), tie_break="shallow")
        self.assertEqual(res.expanded, size * size)

    def test_tie_break_does_not_change_the_cost(self):
        grid = make_grid(random.Random(9), 15, 15)
        deep = astar(grid, tie_break="deep")
        shallow = astar(grid, tie_break="shallow")
        self.assertEqual(deep.cost, shallow.cost)


class TestPriceOfOptimism(unittest.TestCase):
    def test_weighted_search_never_undercuts_the_optimum(self):
        for seed in range(20):
            grid = walled_terrain(seed, size=12)
            goal = (11, 11)
            optimal = dijkstra(grid, (0, 0), goal)
            for weight in (1.5, 2.0, 3.0):
                guess = astar(grid, (0, 0), goal, weight=weight)
                if guess.cost < INF:
                    self.assertGreaterEqual(guess.cost, optimal.cost)

    def test_weight_three_is_actually_suboptimal_on_a_known_seed(self):
        grid = walled_terrain(49)
        goal = (19, 19)
        optimal = dijkstra(grid, (0, 0), goal)
        greedy = astar(grid, (0, 0), goal, weight=3.0)
        self.assertGreater(greedy.cost, optimal.cost)
        self.assertEqual(path_cost(grid, greedy.path), greedy.cost)
        self.assertLess(greedy.expanded, optimal.expanded)

    def test_tradeoff_rows_report_real_gaps(self):
        rows, baseline = tradeoff(seeds=range(8), weights=(1.0, 3.0))
        self.assertEqual([row[0] for row in rows], [1.0, 3.0])
        by_weight = {row[0]: row for row in rows}
        self.assertEqual(by_weight[1.0][3], 0.0)  # mean gap at weight 1.0
        self.assertGreater(by_weight[3.0][3], 0.0)  # mean gap at weight 3.0
        self.assertGreater(by_weight[3.0][2], 0)
        self.assertGreater(baseline, 0)

    def test_pushes_and_skips_are_accounted_for(self):
        grid = walled_terrain(7, size=15)
        res = astar(grid, (0, 0), (14, 14), weight=2.0)
        self.assertLessEqual(res.expanded + res.skipped, res.pushed)
        self.assertGreaterEqual(res.skipped, 0)


if __name__ == "__main__":
    unittest.main()
