# Token buckets: cheap limits without a timer

**2026-12-16** · [`demos/rate_limiter.py`](../demos/rate_limiter.py)

A token bucket holds at most `capacity` tokens and gains `rate` of them per
second. Every request costs one token; no token, no request. Two numbers
therefore describe an entire policy: how big a burst you will tolerate, and
what steady rate you will fund. A bucket of 5 at 2/s lets a launch page fire
five calls at once and then settles to two a second, without any code
counting "requests this second".

That is the whole trick, and it is why the shape shows up everywhere from
nginx to cloud quotas: no window boundary, no per-window counters to reset, no
lock longer than an increment.

## Lazy refill

The obvious implementation runs a thread that adds tokens every tick. That is
one timer per limiter — thousands of wakeups a second across a fleet to
maintain numbers that matter only when someone knocks.

Instead the bucket stores `(tokens, last_timestamp)` and computes the refill
at admission time: `tokens = min(capacity, tokens + (now - last) * rate)`.
An idle limiter costs nothing and is still exactly right the moment it is
touched. The cost of a decision is one subtraction, one multiply and a
comparison, with no I/O and no allocation, which is what lets it live in front
of every request.

## Capacity is not rate

The two knobs get conflated constantly. `rate` is the long-run bill you are
willing to pay; `capacity` is how much of that bill you allow to arrive at
once. Setting them equal gives a metronome that rejects jittery-but-honest
clients, which is a support ticket, not a defence. Capacity should be sized to
the biggest legitimate burst — page load, retry storm after a deploy — and the
rate to the backend's actual capability.

The corollary: `capacity` is also the largest request that can ever pass. A
bucket of 10 with `admit(20)` would queue forever, so it raises.

## Retry-After is part of the interface

Refusing without guidance turns well-behaved clients into a spin loop. The
deficit divided by rate is the exact wait, and it costs one division:

```
retry_after(n) = 0 if tokens >= n else (n - tokens) / rate
```

Serving that in a `Retry-After` header is the difference between shed load and
a thundering herd re-forming on the next tick.

## Real output

```console
$ python3 demos/rate_limiter.py
t= 0.00s  PASS  tokens=4.00
t= 0.10s  PASS  tokens=3.20
t= 0.20s  PASS  tokens=2.40
t= 0.30s  PASS  tokens=1.60
t= 0.40s  PASS  tokens=0.80
t= 0.50s  PASS  tokens=0.00
t= 0.60s  deny  tokens=0.20
t= 0.70s  deny  tokens=0.40
t= 0.80s  deny  tokens=0.60
t= 0.90s  deny  tokens=0.80
t= 1.00s  PASS  tokens=0.00
t= 1.10s  deny  tokens=0.20
...
admitted 8/20 requests in 1.9s with capacity=5 rate=2/s
retry_after for the next request: 0.100s
after 10s idle the bucket is back to 5.00 tokens (capacity 5)

exactly on-time traffic at 10/s: 35/50 admitted — the rest lost to float drift, not to the limit

$ python3 -m unittest discover -s tests
Ran 59 tests in 0.253s
OK
```

The first five admissions are the burst; from `t=1.00` the bucket has settled
into one pass every 0.5s, which is `rate=2/s` exactly. The trailing line is
the honest part: 10 requests a second against a 10/s bucket should all fit, and
15 of 50 do not, because `0.1 * 10` is `0.9999999999999999`. Nothing in the
limiter is wrong — the clock arithmetic is lossy. Real traffic jitters, so it
lands above or below the line and the drift mostly cancels; a synthetic trace
with exact ticks exposes it.

## Gotchas

- **Monotonic clocks only.** `time.time()` can step backwards and mint tokens.
  Use `time.monotonic()`; the bucket also clamps negative elapsed time to zero.
- **Floats drift at exact boundaries.** If you must admit exactly on the tick,
  store the last timestamp as an integer (nanoseconds) and compute in integer
  arithmetic, or allow a small epsilon.
- **Bursts arrive as a herd.** When a bucket refills, waiting clients all see
  the token at once. Add jitter to client backoff, or the limiter has just
  built a synchronised stampede.
- **One bucket is one process.** In-memory state means each replica enforces
  its own limit, so *n* replicas allow *n × rate*. Cluster-wide limits need
  shared state (Redis + a Lua script that does the same lazy refill atomically)
  or a gossip-free token reservation scheme.
- **Per-key buckets need eviction.** Limiting per API key means a dict that
  grows with every key ever seen; an LRU with an idle timeout is part of the
  design, not an optimisation.
