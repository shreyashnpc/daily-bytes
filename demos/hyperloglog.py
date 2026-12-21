"""HyperLogLog: count distinct items in a few kilobytes, no key storage.

Counting uniques by holding every key works until the key set does not fit in
memory. HyperLogLog answers the same question from a fixed-size sketch: hash
each item to 64 bits, use the top p bits to pick one of m = 2**p registers, and
store in that register the length of the run of zeros that follows, plus one.

    idx  = h >> (64 - p)              # which register
    rank = leading_zeros(h, after idx) + 1

A register only ever keeps the largest rank it has seen, so a duplicate is a
no-op by construction. The estimate turns ranks into a cardinality by taking
the harmonic mean, which is dominated by the smallest ranks — one lucky hash
with 30 leading zeros cannot drag the whole answer up the way it would with an
arithmetic mean:

    E = alpha_m * m**2 / sum(2.0**-M[j])

Two corrections matter in practice. Below about 2.5*m the harmonic mean is
biased high because so many registers are still zero, so the sketch switches to
linear counting, `m * log(m / zeros)`, which is nearly exact in that range.
Above 2**64/30 — unreachable here, but the formula is cheap — the estimate is
corrected back from saturation.

Merging is free: registers combine with max(), so two sketches of disjoint or
overlapping key sets union exactly, without ever re-reading the keys. That is
the property that makes HLL useful in a distributed counter, and it is the one
the tests pin hardest.

Run: python3 demos/hyperloglog.py
"""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, List

HASH_BITS = 64
LARGE_RANGE = 1 << HASH_BITS
BITS_PER_REGISTER = 6  # the width a packed implementation actually needs


def hash64(value: object) -> int:
    """Stable 64-bit hash of a key, tagged by type to keep 1 and "1" apart."""
    payload = f"{type(value).__name__}:{value}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


class HyperLogLog:
    """Fixed-memory distinct-count sketch with a mergeable register array."""

    def __init__(self, precision: int = 14) -> None:
        if not 4 <= precision <= 18:
            raise ValueError("precision must be between 4 and 18 bits")
        self.precision = precision
        self.registers = bytearray(1 << precision)
        self._alpha = 0.7213 / (1.0 + 1.079 / len(self.registers))

    # -- internals ---------------------------------------------------------
    @property
    def size(self) -> int:
        return len(self.registers)

    def _index_and_rank(self, value: object) -> tuple[int, int]:
        h = hash64(value)
        index = h >> (HASH_BITS - self.precision)
        # Spend the top p bits on the index, then rank the leading zeros of the
        # remaining window. bit_length() counts from the top, so measuring the
        # shifted value (r << p) would silently overcount by p.
        window_bits = HASH_BITS - self.precision
        tail = h & ((1 << window_bits) - 1)
        rank = window_bits - tail.bit_length() + 1
        return index, rank

    # -- public API --------------------------------------------------------
    def add(self, value: object) -> None:
        index, rank = self._index_and_rank(value)
        if rank > self.registers[index]:
            self.registers[index] = rank

    def update(self, values: Iterable[object]) -> None:
        for value in values:
            self.add(value)

    def merge(self, other: "HyperLogLog") -> "HyperLogLog":
        """Union another sketch in place: registers combine with max()."""
        if other.precision != self.precision:
            raise ValueError("cannot merge sketches with different precision")
        for i, rank in enumerate(other.registers):
            if rank > self.registers[i]:
                self.registers[i] = rank
        return self

    def estimate(self) -> int:
        m = self.size
        summary = math.fsum(2.0 ** -r for r in self.registers)
        raw = self._alpha * m * m / summary
        zeros = self.registers.count(0)
        if raw <= 2.5 * m and zeros:
            # Linear counting: exact-ish while most registers are still empty.
            return int(round(m * math.log(m / zeros)))
        if raw > LARGE_RANGE / 30.0:
            return int(round(-LARGE_RANGE * math.log1p(-raw / LARGE_RANGE)))
        return int(round(raw))

    def raw_estimate(self) -> float:
        """The uncorrected harmonic-mean estimate, for showing the correction."""
        m = self.size
        return self._alpha * m * m / math.fsum(2.0 ** -r for r in self.registers)

    @property
    def memory_bytes(self) -> int:
        """Bytes a packed implementation would spend (6 bits per register)."""
        return math.ceil(self.size * BITS_PER_REGISTER / 8)

    def __len__(self) -> int:
        return self.estimate()

    def __repr__(self) -> str:
        return f"HyperLogLog(precision={self.precision}, estimate={self.estimate()})"


def _distinct_keys(count: int, prefix: str = "user") -> List[str]:
    return [f"{prefix}-{i}" for i in range(count)]


def _error(estimate: int, actual: int) -> float:
    return abs(estimate - actual) / actual


def main() -> None:
    print("1) duplicates are no-ops, and the small-range correction earns its keep")
    sketch = HyperLogLog(precision=14)
    sketch.update(_distinct_keys(1000))
    once = sketch.estimate()
    sketch.update(_distinct_keys(1000))
    sketch.update(_distinct_keys(2500))
    twice = sketch.estimate()
    print(f"   1,000 keys, then the same 1,000 again -> {once} then {twice}")
    print(
        "   then 1,500 new keys                    -> "
        f"{sketch.estimate()} (re-adding the first 1,000 changes nothing)"
    )

    below = HyperLogLog(precision=8)  # 256 registers, 80 keys: mostly empty
    below.update(_distinct_keys(80))
    print(
        f"\n   m=256, n=80: raw {below.raw_estimate():6.1f} -> "
        f"{below.estimate():3d} after linear counting (truth 80, "
        f"{below.registers.count(0)} registers empty)"
    )
    tiny = HyperLogLog(precision=6)  # 64 registers, 400 keys: saturated
    tiny.update(_distinct_keys(400))
    print(
        f"   m=64,  n=400: {tiny.estimate():3d} (truth 400, "
        f"{tiny.registers.count(0)} registers empty) - a 64-register sketch is"
    )
    print("   simply too small, which is what the precision knob is for")

    print("\n2) error and memory across precisions")
    print(f"   {'p':>2} {'m':>6} {'n':>7} {'est':>7} {'err':>7} {'packed':>8}")
    precisions = (10, 12, 14)
    counts = (1_000, 10_000, 100_000)
    for p in precisions:
        for n in counts:
            sketch = HyperLogLog(precision=p)
            sketch.update(_distinct_keys(n))
            est = sketch.estimate()
            print(
                f"   {p:>2} {sketch.size:>6} {n:>7} {est:>7} "
                f"{_error(est, n):>6.2%} {sketch.memory_bytes:>7,}B"
            )

    print("\n3) merging is exact, in both the overlap and the disjoint case")
    left = HyperLogLog(precision=12)
    right = HyperLogLog(precision=12)
    left.update(_distinct_keys(40_000))
    # Overlap: the second sketch re-sees the last 10,000 keys and adds 20,000 new
    right.update(_distinct_keys(50_000)[30_000:])
    merged = HyperLogLog(precision=12)
    print(f"   A alone            -> {left.estimate():>7} (truth 40,000)")
    print(f"   B alone            -> {right.estimate():>7} (truth 20,000)")
    merged.merge(left).merge(right)
    print(f"   A | B (50,000 cats) -> {merged.estimate():>7} (truth 50,000)")

    whole = HyperLogLog(precision=12)
    whole.update(_distinct_keys(50_000))
    same_registers = whole.registers == merged.registers
    print(f"   merged registers identical to one-shot sketch: {same_registers}")

    disjoint = HyperLogLog(precision=12)
    disjoint.update(_distinct_keys(25_000, prefix="a"))
    part = HyperLogLog(precision=12)
    part.update(_distinct_keys(25_000, prefix="b"))
    disjoint.merge(part)
    print(
        f"   two disjoint 25,000-key sketches -> {disjoint.estimate():>7} "
        f"(truth 50,000, {_error(disjoint.estimate(), 50_000):.2%} error)"
    )


if __name__ == "__main__":
    main()
