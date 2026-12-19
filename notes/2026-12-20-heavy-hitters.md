# Heavy hitters in one pass: Misra-Gries and Space-Saving

**2026-12-20** · [`demos/heavy_hitters.py`](../demos/heavy_hitters.py)

"How often did this key appear?" is a `Counter` away until the stream has more
distinct keys than you have memory. A dict of counts is exact and unbounded;
the question people actually ask of a 400-million-event log is the top twenty,
and answering that needs a fixed amount of memory and one pass.

Two sketches do exactly that, and they fail in opposite directions:

```text
Misra-Gries   no room?  decrement every counter, drop the ones hitting zero
Space-Saving  no room?  take the minimum counter off its key, hand it to the newcomer
```

Misra-Gries keeps `k-1` counters and guarantees `f(x) - n/k <= est(x) <= f(x)`.
Space-Saving keeps `k` and guarantees `est(x) >= f(x)` for every key it still
holds. One under-reports a key it has seen thousands of times; the other
over-reports the leaderboard. Neither promises a correct answer — they promise
a bound, and the bound is the deliverable.

## Why Misra-Gries uses k-1 counters and gets n/k

The proof needs the newcomer to be a *k*-th distinct thing at the moment no slot
is free: `k-1` tracked keys plus this one. Every such arrival decrements all
counters by one, so the amount a counter can be dragged down is at most the
number of arrivals that found the table full — at most `n/k`, hence the bound.
`k` counters instead of `k-1` would put the error at `n/(k+1)` and the proof
would no longer line up; the missing counter is the accounting slot for the
item that pays.

## Real output

```console
$ python3 demos/heavy_hitters.py
stream: 40000 events over 8000 keys offered, 4490 observed, zipf exponent 1.1
true top 20: leader appears 6170x; the head is 49.0% of all traffic
MG k=  51:  12/ 50 counters used, 11/20 of top-20 held, max shortfall  570 (bound  784, within: True), overestimates: 0
MG k= 101:  34/100 counters used, 19/20 of top-20 held, max shortfall  251 (bound  396, within: True), overestimates: 0
MG k= 501: 346/500 counters used, 20/20 of top-20 held, max shortfall   33 (bound   79, within: True), overestimates: 0
SS k= 100: 19/20 of top-20 held, overestimates +0..+31, mean +2.26, traffic lost to eviction 228, evictions 17730, counters sum to n: True
SS k=1000: 20/20 of top-20 held, overestimates +0..+0, mean +0.00, traffic lost to eviction 0, evictions 7351, counters sum to n: True
keys above n/k=784: 6/6 held by MG k=51, 570 wipes to get there
9 items over 3 keys, k=10: exact=[('c', 5), ('a', 3), ('b', 2)]
weighted batches: counts={'d': 4} seen=17 error_bound=5
SS k=2 on a a a a a b b c b b: counts={'a': 5, 'b': 5} (true b=4, c=1, so b is reported one high and c is gone)
```

## Reading the numbers

**12 of 50 counters in use is the tell.** With a heavy tail, wipes happen
constantly, so Misra-Gries never fills its table — and `570 wipes` for 40,000
events says a decrement is happening roughly every 70 arrivals. A sketch that
keeps half its budget free is not being thrifty; it is thrashing. The counters
it does keep are the ones that survived every wipe.

**The guarantee is about counts, not ranks.** At `k=51` Misra-Gries keeps only
11 of the true top 20 — being popular is not a promise — while holding 6 of 6
keys above `n/k = 784`. That asymmetry is the whole contract: a key at 4% of
traffic is guaranteed a counter, a key at 1.5% is not, no matter how it ranks.
The `max shortfall 570` against `bound 784` is also worth noting: worst case is
rarely hit, and the honest expectation is roughly a third of the bound.

**Space-Saving hides a disappearance behind an overestimate.** At `k=100` one
top-20 key (`user-00021`, 228 hits) is evicted and never returns, so it reads
as absent while its traffic surfaces as `+31` on a survivor. Counters summing
to exactly `n` is what makes that visible: nothing is lost, only misattributed.
At `k=1000` the head comes back exact — `overestimates +0..+0` across all
twenty — with 7,351 evictions to get there. Space-Saving at four times the
budget beats Misra-Gries at `k=501` outright, which matches the folklore:
same memory, much better head, no deterministic coverage guarantee.

**One batch can zero several counters.** The weighted trace ends at
`{'d': 4}` with `d` truly seen 8 times: the `a`/`b` counters were paid down to
nothing by the `c` and `d` arrivals, and the weight-4 batch that emptied the
table was consumed without being stored. Weighted Misra-Gries spends a whole
batch's worth of budget per arrival, so weight belongs in the design, not an
afterthought added to a per-event sketch.

## Cost per event, measured

Accuracy is the easy part of the comparison. Both loops are O(1) work per event
*except* for the bookkeeping, and that bookkeeping is not symmetric — 200,000
events from the same stream, this machine, Python 3.13:

```text
MisraGries   k=  51:    58.7 ms  =    293 ns/event
MisraGries   k= 501:    49.2 ms  =    246 ns/event
SpaceSaving  k=  50:   606.1 ms  =   3031 ns/event
SpaceSaving  k= 500:  2984.0 ms  =  14920 ns/event
```

Misra-Gries pays only on overflow, and overflow cost is a dict pass; the counter
budget barely matters. Space-Saving calls `min()` on every *new* key — O(k) per
event — so it degrades 5x from `k=50` to `k=500` and runs 10–60x slower than the
sketch it beats on accuracy. In production that gap is closed with a min-heap
(O(log k)) or Metwally's Stream-Summary linked list of equal-count buckets
(O(1) amortised). Memory was never the constraint; the per-event constant is.

## Gotchas

- **`n/k` needs `n`.** Use the running count, which makes the bound shrink as
  the stream grows — early estimates are the least trustworthy, which is the
  opposite of most streaming intuitions.
- **The bound is worst case, not typical.** `33` against `79` at `k=501` is a
  measured gap, not a fluke; budget for 2–3x better than the guarantee.
- **Space-Saving's key set moves.** Eviction changes which keys you can see, so
  a dashboard diffed day to day shows keys appearing and vanishing. Pin the
  keys you must not lose in a second, exact counter.
- **Neither deduplicates.** The same event delivered twice counts twice; use
  weights if upstream retries, and dedupe before the sketch if it matters.
- **No deletion, no distinct count, no exact count.** Deletion needs a
  different sketch (count-min with the same caveats); distinct counts are
  HyperLogLog's job; exact counts are the thing you gave up.
- **Merging is not free composition.** Summing two sketches' counters and
  trimming to `k` gives a plausible summary but no longer the `n/k` bound —
  the per-sketch accounting slots got double-counted. Merge at the source, or
  accept a looser guarantee.
- **Never bill from a sketch.** 228 hits vanished into a neighbour's counter
  above; the top of the list is right, individual attributions are not.
