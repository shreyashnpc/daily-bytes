"""A token-bucket rate limiter with an injectable clock.

The bucket holds at most `capacity` tokens and refills at `rate` tokens per
second. A request is admitted only if it can pay for itself in tokens, which
gives a hard ceiling on average throughput while still allowing a burst of
`capacity` requests after an idle period.

Refill is lazy: `tokens` is advanced inside `admit()` from the time elapsed
since the last call. There is no background thread and an idle limiter costs
nothing, which is what makes this cheap enough to put in front of every
request. Time comes from a `Clock` so tests and simulations never sleep.

Run: python3 demos/rate_limiter.py
"""

from __future__ import annotations

from typing import List, Optional, Tuple


class Clock:
    """Minimal clock protocol: monotonic seconds as a float."""

    def now(self) -> float:  # pragma: no cover - interface only
        raise NotImplementedError


class ManualClock(Clock):
    """A clock that only moves when told to. Used by tests and demos."""

    def __init__(self, start: float = 0.0) -> None:
        self._t = float(start)

    def now(self) -> float:
        return self._t

    def advance(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("time cannot run backwards by hand either")
        self._t += seconds


class TokenBucket:
    """Classic token bucket: `capacity` burst, `rate` sustained per second."""

    def __init__(self, capacity: int, rate: float, clock: Optional[Clock] = None) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if rate <= 0:
            raise ValueError("rate must be positive")
        self.capacity = capacity
        self.rate = float(rate)
        self.clock: Clock = clock or ManualClock()
        self._tokens = float(capacity)
        self._last = self.clock.now()

    def _refill(self) -> None:
        now = self.clock.now()
        elapsed = now - self._last
        if elapsed > 0:  # a clock that jumps backwards must not mint tokens
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
            self._last = now

    @property
    def tokens(self) -> float:
        self._refill()
        return self._tokens

    def admit(self, n: int = 1) -> bool:
        """Take `n` tokens if available. Never partially admits a request."""
        if n <= 0:
            raise ValueError("n must be positive")
        if n > self.capacity:
            raise ValueError("a request larger than the bucket can never pass")
        self._refill()
        if self._tokens >= n:
            self._tokens -= n
            return True
        return False

    def retry_after(self, n: int = 1) -> float:
        """Seconds until `n` tokens will be available; 0.0 if they already are."""
        if n <= 0:
            raise ValueError("n must be positive")
        self._refill()
        if self._tokens >= n:
            return 0.0
        return (n - self._tokens) / self.rate

    def run(self, arrivals: List[float], n: int = 1) -> List[Tuple[float, bool, float]]:
        """Replay arrival timestamps (seconds) and report (when, ok, tokens left).

        Replay needs a clock it can steer, so a real wall clock is refused
        rather than silently feeding every request the same instant.
        """
        if not isinstance(self.clock, ManualClock):
            raise TypeError("run() needs a ManualClock to replay a trace")
        results = []
        for when in arrivals:
            self.clock.advance(max(0.0, when - self.clock.now()))
            ok = self.admit(n)
            results.append((when, ok, self._tokens))
        return results


def main() -> None:
    clock = ManualClock()
    bucket = TokenBucket(capacity=5, rate=2.0, clock=clock)
    arrivals = [i * 0.1 for i in range(20)]

    trace = bucket.run(arrivals)
    for when, ok, tokens in trace:
        print(f"t={when:5.2f}s  {'PASS' if ok else 'deny'}  tokens={tokens:4.2f}")

    admitted = sum(1 for _, ok, _ in trace if ok)
    print()
    print(f"admitted {admitted}/{len(arrivals)} requests in "
          f"{arrivals[-1]:.1f}s with capacity=5 rate=2/s")
    print(f"retry_after for the next request: {bucket.retry_after():.3f}s")

    clock.advance(10.0)
    print(f"after 10s idle the bucket is back to {bucket.tokens:.2f} tokens "
          f"(capacity {bucket.capacity})")

    # Sustained load at exactly the refill interval: 10 req/s against a 10/s
    # bucket. 0.1s * 10 is 0.9999999999999999 in binary, so roughly one tick in
    # three lands a hair short and is refused. Honest numbers, not a tidy story.
    clock2 = ManualClock()
    steady = TokenBucket(capacity=1, rate=10.0, clock=clock2)
    ticks = [i * 0.1 for i in range(50)]
    passed = sum(1 for _, ok, _ in steady.run(ticks) if ok)
    print(f"\nexactly on-time traffic at 10/s: {passed}/{len(ticks)} admitted "
          f"— the rest lost to float drift, not to the limit")


if __name__ == "__main__":
    main()
