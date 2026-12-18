# Cuckoo filters: Bloom's cheap "maybe", with a delete

**2026-12-18** · [`demos/cuckoo_filter.py`](../demos/cuckoo_filter.py)

A Bloom filter costs a few bits per key and answers "definitely not here" or
"probably here". The trade is one-directional and hardcoded: a member is never
reported absent, a stranger is occasionally reported present. That is a fine
deal until something has to leave the set — deleting a Bloom filter key means
clearing bits it shares with neighbours, which turns their members into
strangers. The usual answer is "rebuild it nightly", which is a job and an
outage waiting to happen.

A cuckoo filter keeps the "probably" and adds a real delete. Each key becomes
an 8-bit fingerprint, and the fingerprint lives in one of two buckets:

```
i1 = hash(key) mod n
i2 = i1 XOR hash(fingerprint)
```

Lookup reads two buckets. Insert drops the fingerprint in any free slot of
either. Delete removes one matching fingerprint from either. Nothing else is
stored — no key, no pointer, no per-entry index. Eight bits per key.

## Why XOR, and not "store both indices"

The obvious way to support relocation is to store the pair `(i1, i2)` with each
entry. That doubles the entry and, worse, the bucket no longer fits in a cache
line cheaply. The XOR trick removes the choice entirely: whichever bucket an
entry is currently in, XOR-ing its fingerprint's offset lands on the other one,
because `(i1 ^ o) ^ o == i1`. An entry does not need to remember where it came
from, and a kick chain can walk indefinitely without bookkeeping.

Two consequences follow directly. The bucket count must be a power of two, so
the XOR stays inside the table and every index is reachable — hence the
rounding-up in the constructor. And the offset must be derived from the
fingerprint alone, never from the key, or a lookup would need the key it is
trying to avoid storing.

## Kicking, and what "full" means

When both candidate buckets are full, the filter evicts a random resident and
tries to place it in that resident's alternate bucket, repeating until a slot
frees up or `max_kicks` (500 here) runs out. The walk is a random graph
traversal, not a scan, so it is fast but not guaranteed: a near-full table can
cycle between two buckets forever.

```console
$ python3 demos/cuckoo_filter.py
inserted 3987 keys into 4096 slots (load 97.3%)
false negatives among inserted keys: 0
false positives: 656/20000 (3.28%) at load 97.3%
deleted 1993 keys; still reported present: 29
survivors found: 1994/1994
same key deleted twice: False
after deletes, new keys accepted: 3/3
bucket occupancy: min=0 max=4 mean=1.95 (cap 4)
small filter: 16 keys into 16 slots, lookups of stored keys all hit: True
```

It packs to 97.3% before refusing, which is close to the ~97.6% ceiling known
for four-slot cuckoo buckets. That last couple of percent is not free space to
squeeze: the closer a table runs to the ceiling, the longer the kick chains, so
a filter sized to sit at 99% spends its life doing 500-kick walks that mostly
fail. Sizing for 85–90% is the honest number. Occupancy after deleting half the
keys averages 1.95 of 4, and the empty buckets are not a bug — deletes free
slots where they happen, not where the next insert wants one.

## The rollback, and the bug it hides

If the kick chain fails, the filter must be exactly as it was: all entries
where they started, size unchanged, refused insert leaving no trace. Every
evicted entry is recorded so the chain can be walked backwards.

The bug worth writing down: record **what was evicted**, not **what was
written**. The first version stored the fingerprint it placed into each slot,
so the rollback wrote the same value back and the evicted resident vanished.
The insert still returned `False`, so callers saw a clean failure while the
filter had silently eaten 36 keys — a false negative in a structure whose whole
contract is that members are never reported absent. It only appears above
about 90% load, where kicks actually happen, which is why the demo measures
false negatives and the tests compare the entire table around a refused insert.

That class of bug is the argument for keeping the invariant assertion in the
test suite rather than trusting the algorithm's reputation.

## Deletion is per fingerprint, not per key

`deleted 1993 keys; still reported present: 29` is not leakage. Those 29 keys
shared an 8-bit fingerprint with a neighbour that was not deleted, and a
fingerprint is all the filter keeps. Deleting removes one occurrence; if
another key's fingerprint is still in a candidate bucket, the answer stays
"maybe present". This is why the delete API returns whether it removed
something, and why `same key deleted twice` is `False`: with set semantics gone,
counts are the caller's problem.

The same coin has another face: inserting a key twice stores its fingerprint
twice, wasting a slot. A cuckoo filter does not deduplicate, so a pipeline that
re-inserts on retry needs its own idempotency (or accepts the waste until the
next rebuild).

## Gotchas

- **Fingerprint collisions are the false-positive rate.** At 8 bits and 3.28%
  here, `2 × bucket_size / 2^bits` is the back-of-envelope — wider fingerprints
  cut it linearly and raise storage. 12 bits is the usual production choice.
- **Deletion requires knowing the key.** You cannot delete by fingerprint alone
  without also guessing which bucket: the fingerprint is stored many times.
- **No enumeration, no counts.** You get membership and nothing else. Counting
  needs a count-min sketch; iteration needs a real index.
- **Duplicates are silent.** Same as `set` semantics failing open, so dedupe
  upstream if it matters.
- **Not thread-safe.** Kicks mutate several buckets in sequence; a reader can
  see a half-moved entry. Guard it, or make readers retry on a miss of a key
  known to be present.
- **Rebuild beats resizing.** Growing means rehashing every key, which the
  filter cannot do — it does not store keys. Keep the source of truth.
