"""Property tests: cross-check union-find and Kruskal against brute force."""

import itertools
import math
import random
import sys
import unittest
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "demos"))

from union_find import DisjointSet, mst_weight  # noqa: E402


def bfs_component_count(n, edges):
    """Ground truth for connectivity, independent of the DSU implementation."""
    adj = [[] for _ in range(n)]
    for u, v in ((e[0], e[1]) for e in edges):
        adj[u].append(v)
        adj[v].append(u)
    seen = [False] * n
    count = 0
    for start in range(n):
        if seen[start]:
            continue
        count += 1
        seen[start] = True
        queue = deque([start])
        while queue:
            x = queue.popleft()
            for y in adj[x]:
                if not seen[y]:
                    seen[y] = True
                    queue.append(y)
    return count


def cheapest_spanning_forest(n, edges):
    """Brute force: cheapest acyclic edge subset of full spanning-forest size."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    unions = 0
    for u, v, _ in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            unions += 1
    if unions == 0:
        return 0

    best = math.inf
    for combo in itertools.combinations(edges, unions):
        p = list(range(n))

        def f(x):
            while p[x] != x:
                x = p[x]
            return x

        weight = 0
        for u, v, w in combo:
            ru, rv = f(u), f(v)
            if ru == rv:
                break
            p[ru] = rv
            weight += w
        else:
            best = min(best, weight)
    return best


class ConnectivityPropertyTests(unittest.TestCase):
    def test_component_count_matches_bfs(self):
        rng = random.Random(2026)
        for _ in range(40):
            n = rng.randint(1, 60)
            edges = [
                (rng.randrange(n), rng.randrange(n))
                for _ in range(rng.randint(0, 3 * n))
            ]
            dsu = DisjointSet(n)
            for u, v in edges:
                dsu.union(u, v)
            self.assertEqual(dsu.components, bfs_component_count(n, edges),
                             msg=f"n={n} edges={edges}")

    def test_groups_are_closed_under_connectivity(self):
        rng = random.Random(99)
        n = 40
        edges = [(rng.randrange(n), rng.randrange(n)) for _ in range(120)]
        dsu = DisjointSet(n)
        for u, v in edges:
            dsu.union(u, v)

        groups = list(dsu.groups().values())
        self.assertEqual(sum(len(g) for g in groups), n)
        self.assertEqual(len(groups), dsu.components)
        for group in groups:
            for a, b in itertools.combinations(group, 2):
                self.assertTrue(dsu.connected(a, b))
        for g1, g2 in itertools.combinations(groups, 2):
            self.assertFalse(dsu.connected(g1[0], g2[0]))

    def test_union_order_does_not_change_partition(self):
        rng = random.Random(5)
        edges = [(rng.randrange(30), rng.randrange(30)) for _ in range(60)]

        def partition(edge_list):
            dsu = DisjointSet(30)
            for u, v in edge_list:
                dsu.union(u, v)
            return sorted(sorted(g) for g in dsu.groups().values())

        expected = partition(edges)
        for _ in range(5):
            shuffled = edges[:]
            rng.shuffle(shuffled)
            self.assertEqual(partition(shuffled), expected)


class KruskalPropertyTests(unittest.TestCase):
    def test_weight_matches_brute_force(self):
        rng = random.Random(11)
        for _ in range(25):
            n = rng.randint(2, 6)
            edges = [
                (u, v, rng.randint(1, 20))
                for u in range(n)
                for v in range(u + 1, n)
                if rng.random() < 0.7
            ]
            if not edges:
                continue
            total, chosen = mst_weight(n, edges)
            self.assertEqual(total, cheapest_spanning_forest(n, edges),
                             msg=f"n={n} edges={edges}")
            self.assertEqual(len(chosen), n - bfs_component_count(n, edges))

    def test_chosen_edges_are_sorted_and_summed(self):
        rng = random.Random(3)
        n = 25
        edges = [
            (rng.randrange(n), rng.randrange(n), rng.randint(1, 100))
            for _ in range(90)
        ]
        total, chosen = mst_weight(n, edges)

        check = DisjointSet(n)
        for u, v, _ in chosen:
            self.assertTrue(check.union(u, v), "chosen edge closes a cycle")

        weights = [w for _, _, w in chosen]
        self.assertEqual(weights, sorted(weights))
        self.assertEqual(total, sum(weights))

    def test_duplicate_weights_are_stable(self):
        n = 6
        edges = [(i, i + 1, 1) for i in range(n - 1)]
        total, chosen = mst_weight(n, edges)
        self.assertEqual(total, n - 1)
        self.assertEqual(len(chosen), n - 1)


if __name__ == "__main__":
    unittest.main()
