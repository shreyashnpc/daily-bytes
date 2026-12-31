# Grid search: Dijkstra, A*, and what the heuristic cannot buy

A weighted grid is the cheapest way to make shortest-path code earn its keep,
and it hides one design choice that decides what every later number means:
where the cost lives.

## The model: cost is a step plus a climb

Each cell is a height (1..9). Moving to an orthogonal neighbour costs

```
1 + abs(height(next) - height(here))
```

Flat ground is unit cost, so the optimum is exactly the Manhattan distance and
the tests can prove it (`distances_from` on a flat 30x30 grid agrees with
`|dx| + |dy|` for every cell). Hills make a longer route genuinely cheaper:
crossing a 9-high mesa twice costs 16 extra, walking around a 6-wide mesa costs
12 extra, and the search finds the 32-cost detour over the 36-cost climb.

The alternative model -- "each cell has a terrain type and entering it costs X"
-- is simpler to write and quietly wrong here, because the cost of a move then
depends on only one of the two cells it joins. With that model the lazy heap
never sees a stale entry: 40x40 produced exactly 1600 pushes for 1600 pops and
zero skips, because ordered pops relax every cell from its cheapest frontier
first. A `skipped` counter that is always zero is not evidence of efficiency,
it is evidence that the cost model cannot express a trade-off. Moving the cost
onto the edge (`1 + climb`) makes it real: 1805 pushes, 1596 expansions, 204
stale pops on the same 40x40.

## Steps are not cost, and BFS is not a baseline

BFS minimises hops. On the same 30x30 terrain (worst of 100 seeded grids,
seed 98) the fewest-steps route is 58 steps and costs 262; the cheapest route
is also 58 steps and costs 124. Same length, 2.11x the price -- the BFS route
climbs everything on the shortest line instead of walking around it. A `cost`
column next to a `steps` column is what makes that visible; either one alone
looks correct.

| grid | cost | steps | expanded | pushed | skipped |
| --- | --- | --- | --- | --- | --- |
| 20x20 | 85 | 38 | 400 | 447 | 47 |
| 40x40 | 174 | 78 | 1596 | 1805 | 204 |
| 80x80 | 336 | 158 | 6396 | 7312 | 910 |

Dijkstra expands cells in distance order, so on random terrain it pops the
whole grid before the goal: 400 of 400 cells on 20x20. That is the number A*
has to beat, and on this terrain it barely does.

## A* on random heights: admissible, and almost pointless

`h = Manhattan`, `f = g + h`. Every move costs at least 1, so `h` is
admissible, and the demo checks consistency by walking every edge rather than
asserting it:

| grid | cost | dijkstra expanded | A* expanded | ratio |
| --- | --- | --- | --- | --- |
| 20x20 | 85 | 400 | 397 | 0.99 |
| 30x30 | 137 | 899 | 897 | 1.00 |
| 40x40 | 174 | 1596 | 1585 | 0.99 |
| 60x60 | 271 | 3600 | 3600 | 1.00 |

A heuristic bounded by the *cheapest possible* move is admissible and nearly
useless when the typical move costs about 3.7. Scaling it to the typical cost
would be a lie on any grid containing one flat step, so the honest version of
"make the heuristic useful" is to admit it is no longer a lower bound.

## Ties beat the heuristic

On flat ground every cell of every shortest path has the same `f`, so the
ranking among equal entries decides the work:

| grid | dijkstra expanded | A* deep tie-break | A* shallow tie-break |
| --- | --- | --- | --- |
| 20x20 | 400 | 39 | 400 |
| 40x40 | 1600 | 79 | 1600 |

A* with `(f, -g, g, cell)` expands one corridor, `2n - 1` cells; with
`(f, g, g, cell)` it sweeps the grid and ties Dijkstra exactly. A 20x
difference from a comparison key: prefer the entry that has already paid more,
because it is closer to the goal among equal estimates.

The bug behind that table is worth recording. The first version packed the tie
into the `g` field of the heap tuple -- `(f, -g, cell)` unpacked as
`f, g, node` -- so `g` came back negative, `ng = g + cost` kept decreasing, and
every relaxation "improved" its cell. The symptom was not a wrong answer: the
probe printed a 20x20 row and a 30x30 row that both expanded almost nothing
(354 and 6 cells) and reported `cost=inf`, then stopped printing entirely and
hit a 180-second timeout inside the weighted-search loop. Distances that can go
negative turn a priority queue into an infinite descent.

## The price of optimism

Multiplying the heuristic by `w > 1` makes it inconsistent, and the closed set
then returns real, valid, costlier paths. Over 50 seeded 20x20 grids with 30
walls each (Dijkstra baseline: 370.0 expansions per instance):

| weight | A* expansions/instance | mean gap | worst gap | worst seed |
| --- | --- | --- | --- | --- |
| 1.0 | 363.6 | 0.00% | 0.00% | - |
| 1.5 | 344.9 | 0.00% | 0.00% | - |
| 2.0 | 281.7 | 0.53% | 6.32% | 41 |
| 3.0 | 68.8 | 5.68% | 18.82% | 49 |
| 5.0 | 42.4 | 16.69% | 44.71% | 49 |

At 3.0 that is 5.38x fewer expansions for 5.68% mean cost error -- and 18.82%
on seed 49, where the returned route is the same 38 steps over hillier ground
(101 against the optimum's 85). The demo recomputes that path's cost from the
heights before printing it, because a search that reports its own estimate is
not evidence. Note that 1.5 is already *inconsistent* on flat ground: a step
toward the goal lowers `h` by 1.5 while costing 1, so `h(n) <= cost + h(next)`
fails by 0.5 on every move -- yet it stayed optimal on all 50 instances. An
inconsistent heuristic permits suboptimality without guaranteeing it, which is
why the table reports a distribution and not a claim.

## Verified locally

`python3 -m unittest discover -s tests -v` -- 278 tests, OK (48 of them new:
30 in `tests/test_grid_search.py`, 18 in `tests/test_astar.py`). Every demo
exits 0. Dijkstra's cost is checked against Bellman-Ford on random terrain and
against walled variants, so "optimal" in this note means the reference agrees,
not that the code agrees with itself.
