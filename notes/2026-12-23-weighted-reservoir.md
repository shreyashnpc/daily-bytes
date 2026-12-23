# Reservoir sampling, uniform then weighted

Uniform reservoir sampling (Algorithm R) landed as yesterday's commit without a
written note, so this one covers both: the uniform pass, and the weighted
extension that took most of the work.

## Uniform: one pass, k slots, every item equally likely

Walk the stream once. The first `k` items fill the reservoir; item `i > k`
replaces a random slot with probability `k/i`. The probability a given item
survives to the end works out to `k/n` regardless of position, which is what
"uniform sample of an unknown-length stream" means. The old bug is to replace a
slot for *every* item after the fill (`p = 1` instead of `k/i`): late items
then swamp the sample. The demo measures both — worst-item inclusion 0.1153
against the expected 0.1000 for Algorithm R, and 1.0000 for the broken variant.

## Weighted: the key is exponential, and the sample is a permutation

Once items carry weight (a click worth more than a view), uniform sampling is
wrong. Efraimidis-Spirakis A-Res fixes it with one number per item:

```
key_i = -log(u_i) / w_i,  u_i ~ Uniform(0, 1]
keep the k smallest keys
```

Why it works: `-log(u)` is Exp(rate=1), so dividing by `w_i` makes the key
Exp(rate=`w_i`) with mean `1/w_i`. The smallest key therefore belongs to item
`i` with probability `w_i/W`; remove it and the next smallest belongs to `j`
with probability `w_j/(W - w_i)`, and so on. The sample is the first `k` picks
of a weighted random permutation (Plackett-Luce), not `k` independent draws.
A heap of size `k` keeps it one pass and O(k) memory.

### The number that is easy to get wrong

`k*w_i/W` looks like the inclusion probability, and it is wrong as soon as
`k*w_i/W` gets close to 1. Measured, k=2 over weights `[1,2,3,4,10]` (W=20):

```
  item  weight  naive k*w/W  exact PL   measured   err vs exact
     0       1       0.1000    0.1269     0.1330         0.0061
     1       2       0.2000    0.2479     0.2362         0.0117
     2       3       0.3000    0.3621     0.3695         0.0074
     3       4       0.4000    0.4680     0.4738         0.0057
     4      10       1.0000    0.7951     0.7875         0.0076
  marginal sum: 2.0000 (must equal k)
  zero-weight decoy appearances: 0
```

The heavy item is not certain: the naive formula promises 100%, the exact
Plackett-Luce marginal is 79.5%, and the light items collect the difference
(their exact marginals sit *above* `k*w_i/W`). Without replacement, one item
cannot occupy both slots, and that constraint is exactly what the naive number
ignores. The `exact PL` column is an enumeration of all `n!` orderings, so the
test compares the sampler to a reference rather than to the approximation that
started the bug.

### Two bugs the checks caught

1. **The reference was wrong before the sampler was.** The first
   `exact_marginals` multiplied only the first `k` probability factors and added
   that prefix probability once per completion permutation. The extra
   `(n-k)!` factor pushed the marginals' sum to 12 instead of `k=2`; every
   per-item number still looked plausible, and only the "marginals must sum to
   k" assertion caught it. Each ordering now contributes its full probability,
   `prod_i w_i/(W - w_1 - ... - w_{i-1})`, which sums to 1 over the `n!` orders.

2. **Counting slots instead of items.** In the duplication demo, a trial that
   drew two slots of the same item counted it twice: measured 1.0148 against an
   exact probability of 0.7632. Presence is a per-trial property, so the counter
   takes `set()` of each sample.

### The shortcut, measured

Duplicating each item `w` times and running Algorithm R is the obvious
alternative. It is not the same distribution — it is a hypergeometric tail,
`1 - C(W-w, k)/C(W, k)`:

```
  item  weight   naive   dupe-exact  dupe-measured   PL-exact  PL-measured
     4      10   1.0000       0.7632         0.7708     0.7951       0.7883
  dupe marginals sum: 1.7105 (E[distinct items], must stay below k=2)
  PL   marginals sum: 2.0000 (must equal k)
```

Three different answers for the same question — 1.0000, 0.7951, 0.7632. And the
marginals sum to 1.71 instead of 2: the shortfall is the expected number of
distinct items, and it is the real cost. Two slots can buy the same item twice,
so "give me 2 items" sometimes returns 1. The shortcut also needs integer
weights (1.5 has no slot count; rounding it silently edits the distribution)
and O(W) memory instead of O(k).

## Cost

`randrange(i)` in Algorithm R is the expensive part, not the heap:

```
throughput: 200,000 items -> k=16 in 80 ms (399 ns/item)
weighted:   200,000 items -> k=16 in 60 ms (300 ns/item), slowdown 0.75x vs uniform
```

The weighted pass comes out *faster* because it draws one `random()` float
(~81 ns) instead of one `randrange(i)` (~350 ns on the same machine) and only
touches the heap while it is small. Absolute numbers are one machine and one
run; the ratio is the part worth remembering.

## What the tests hold

164 tests, all standard library. Beyond the usual size/uniqueness checks:
inclusion frequencies against enumerated marginals with a 4-sigma binomial
band, `sum(marginals) == k`, zero and negative weights never appearing, the key
at both ends of the uniform draw staying finite, a one-shot generator pulled
exactly once, and a 200k-item stream peaking under 200 KB under tracemalloc.

Run: `python3 demos/reservoir.py` and `python3 demos/weighted_repeat.py`.
