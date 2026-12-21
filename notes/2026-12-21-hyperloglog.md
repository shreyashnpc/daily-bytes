# HyperLogLog: distinct counts from a fixed-size sketch

**2026-12-21** · [`demos/hyperloglog.py`](../demos/hyperloglog.py)

Counting uniques the obvious way means holding every key. That is fine at ten
thousand, awkward at ten million, and impossible when the same counter has to
run in twenty processes at once. HyperLogLog answers the same question from a
fixed array of registers, and the array never grows.

The construction is small enough to hold in your head. Hash each key to 64
bits. The top `p` bits pick one of `m = 2**p` registers. The remaining `64 - p`
bits contribute a *rank*: the number of leading zeros plus one.

```
idx  = h >> (64 - p)
rank = (64 - p) - bit_length(h & ((1 << (64 - p)) - 1)) + 1
```

A register keeps the largest rank it has seen. Two consequences fall straight
out: re-adding a key is a no-op (its rank is already there), and the register
file is a summary of "how unusual was the most unusual hash in my slot".

## Why the harmonic mean

If slot *j* saw a hash with `r` leading zeros, about `2**r` keys hashed into
that slot, so each register is an estimate of `m`-scaled density. Averaging
those estimates arithmetically would let one lucky 40-zero hash claim 2^40 keys
and dominate everything. Taking the mean of `2**-register` — the harmonic mean
— does the opposite: large ranks contribute almost nothing, and the estimate

```
E = alpha_m * m**2 / sum(2.0**-M[j])
```

is driven by the registers that saw *ordinary* hashes. `alpha_m` (0.7213 / (1 +
1.079/m) here) corrects the small-m bias.

Two corrections then matter more than the formula:

- **Small range.** Below about `2.5 * m` most registers are still zero, and the
  harmonic mean reads far too high. Linear counting — `m * log(m / zeros)` —
  counts balls-in-bins occupancy instead and is nearly exact there. At p=8 with
  80 distinct keys, the raw estimate is **224.1** and linear counting is
  **80**. Skipping this branch makes every small stream look three times
  bigger, which is exactly the regime a test suite or a per-tenant counter runs
  in.
- **Large range.** Past `2**64 / 30` the raw estimate is corrected back from
  saturation. Unreachable at this scale, cheap to include.

## Measured

```console
$ python3 demos/hyperloglog.py
1) duplicates are no-ops, and the small-range correction earns its keep
   1,000 keys, then the same 1,000 again -> 1000 then 2500
   then 1,500 new keys                    -> 2500 (re-adding the first 1,000 changes nothing)

   m=256, n=80: raw  224.1 ->  80 after linear counting (truth 80, 187 registers empty)
   m=64,  n=400: 308 (truth 400, 0 registers empty) - a 64-register sketch is
   simply too small, which is what the precision knob is for

2) error and memory across precisions
    p      m       n     est     err   packed
   10   1024    1000     945  5.50%     768B
   10   1024   10000    9904  0.96%     768B
   10   1024  100000  100765  0.77%     768B
   12   4096    1000     987  1.30%   3,072B
   12   4096   10000    9904  0.96%   3,072B
   12   4096  100000   99204  0.80%   3,072B
   14  16384    1000    1000  0.00%  12,288B
   14  16384   10000    9974  0.26%  12,288B
   14  16384  100000  100254  0.25%  12,288B

3) merging is exact, in both the overlap and the disjoint case
   A alone            ->   39895 (truth 40,000)
   B alone            ->   19442 (truth 20,000)
   A | B (50,000 cats) ->   49994 (truth 50,000)
   merged registers identical to one-shot sketch: True
   two disjoint 25,000-key sketches ->   49985 (truth 50,000, 0.03% error)
```

The nominal standard error is `1.04 / sqrt(m)`: 3.25% at p=10, 1.62% at p=12,
0.81% at p=14. The p=10 row at n=1000 lands at 5.50% — one draw, and n is right
at m, where the sketch is worst. Raising p to 12 cuts both the error and the
variance, at 4 KB. Twelve kilobytes buys 0.25% at a hundred thousand uniques,
which is 0.75 bytes per key *at any cardinality* — the memory does not grow
with the stream.

The last line of the p=6 case is the honest one: 64 registers simply cannot
count 400 items, and no correction saves it. Precision is a budget decision, not
a knob you turn for accuracy alone.

## Merging is the point

Registers combine with `max()`: a slot's "most unusual hash" over the union is
the larger of the two slots' values. That means two sketches merge exactly, with
no keys involved, and the merged register file is bit-identical to a sketch
built from the union in one pass — the demo checks that with `==`, and the test
suite pins it. Overlapping sets are free: the shared keys contributed the same
ranks on both sides, so re-maxing them changes nothing.

This is why HLL shows up in distributed counters (Redis `PFCOUNT`, ClickHouse
`uniq`): each worker sketches locally, ships 12 KB, and the coordinator merges.
Mismatched precision must be refused, not truncated — silently merging a p=10
sketch with a p=12 one yields a plausible-looking wrong answer, which is worse
than an exception.

## Gotchas

- **No set operations other than union.** You cannot intersect two HLLs, or
  subtract one from another. `inclusion-exclusion` works only if you keep the
  intersection sketch too.
- **No membership.** "Is this key in the set" is unanswerable — that is a Bloom
  or cuckoo filter.
- **Errors do not cancel across unions.** Merging two sketches merges their
  error; you do not get `1/sqrt(2)` for free.
- **Determinism needs a fixed hash.** `blake2b` here is stable across runs and
  machines, which is what makes the numbers in this note reproducible. Python's
  `hash()` is salted per process and would make every run a different draw.
- **Packing is 25% of the win.** Six bits per register is the production
  layout; a byte-per-register sketch costs 33% more memory but merges with a
  plain loop and compares with `==`, which is why the demo keeps bytes.

## The bug the demo caught

The first version computed the rank from the *shifted* window:

```python
window = (h << p) & MASK64
rank = 64 - p - window.bit_length() + 1
```

Since `window == tail << p`, its `bit_length()` is `bit_length(tail) + p`, so
every rank came out `2p` too small and most were negative. A negative rank never
beats a zero register, so the registers stayed empty and a sketch fed a thousand
distinct keys reported **0** — while the linear-counting branch happily turned
that emptiness into a confident small number. Nothing crashed; the estimate just
quietly said "nobody here".

It failed loudly only because the demo printed `1000 then 0`. Reading the code
would not have caught it: both lines are one-liners that look like the paper.
Measuring the shift, and asserting `1 <= rank <= 64 - p + 1` in the test suite,
does.
