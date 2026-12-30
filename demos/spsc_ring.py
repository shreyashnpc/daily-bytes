"""Single-producer / single-consumer ring buffer, plus a real throughput probe.

The queue is a fixed list of slots and two monotonic counters:

    head  -> index of the next slot to read   (advanced only by the consumer)
    tail  -> index of the next slot to write  (advanced only by the producer)
    len   = tail - head

Each side writes exactly one of those counters, and each item slot is written
before the counter that publishes it.  That is the whole reason the queue can
run without a mutex: there is never a moment where one thread writes a counter
that the other thread also writes.

In CPython the win is not parallelism -- the GIL is still there.  It is that a
push or a pop becomes a couple of attribute assignments instead of an acquire
and release of a lock object, which the probe below measures both ways.

Run:  python3 demos/spsc_ring.py
"""

import queue
import threading
import time

MISSING = object()


class SpscRing:
    """Fixed-capacity FIFO for exactly one producer thread and one consumer."""

    __slots__ = ("_slots", "_mask", "_tail", "_head")

    def __init__(self, capacity):
        if capacity < 2 or capacity & (capacity - 1):
            raise ValueError("capacity must be a power of two >= 2")
        self._slots = [None] * capacity
        self._mask = capacity - 1
        self._head = 0
        self._tail = 0

    @property
    def capacity(self):
        return self._mask + 1

    def __len__(self):
        return self._tail - self._head

    def push(self, item):
        """Accept the item, or return False when the queue is full."""
        tail = self._tail
        if tail - self._head >= self._mask + 1:
            return False
        self._slots[tail & self._mask] = item
        self._tail = tail + 1
        return True

    def pop(self):
        """Return the oldest item, or MISSING when the queue is empty."""
        head = self._head
        if head == self._tail:
            return MISSING
        item = self._slots[head & self._mask]
        self._slots[head & self._mask] = None  # release the reference
        self._head = head + 1
        return item

    def push_batch(self, items):
        """Write as many items as fit; return how many were accepted."""
        accepted = 0
        for item in items:
            if not self.push(item):
                break
            accepted += 1
        return accepted

    def pop_batch(self, limit):
        """Drain at most `limit` items into a list."""
        out = []
        for _ in range(limit):
            item = self.pop()
            if item is MISSING:
                break
            out.append(item)
        return out


def drain_with_ring(total, capacity, spin_yield):
    """Push 0..total-1 through an SpscRing and checksum what comes out."""
    ring = SpscRing(capacity)
    received = []

    def producer():
        for i in range(total):
            while not ring.push(i):
                if spin_yield:
                    time.sleep(0)

    def consumer():
        while len(received) < total:
            batch = ring.pop_batch(64)
            if batch:
                received.extend(batch)
            elif spin_yield:
                time.sleep(0)

    start = time.perf_counter()
    p = threading.Thread(target=producer)
    c = threading.Thread(target=consumer)
    p.start()
    c.start()
    p.join()
    c.join()
    return time.perf_counter() - start, received


def drain_with_queue(total, capacity):
    """Same workload through queue.Queue, which takes a lock per item."""
    q = queue.Queue(maxsize=capacity)
    received = []

    def producer():
        for i in range(total):
            q.put(i)

    def consumer():
        while len(received) < total:
            received.append(q.get())

    start = time.perf_counter()
    p = threading.Thread(target=producer)
    c = threading.Thread(target=consumer)
    p.start()
    c.start()
    p.join()
    c.join()
    return time.perf_counter() - start, received


def single_threaded_pair_ns(total, capacity):
    """Cost of one push+pop on one thread, so no GIL handoff is involved.

    A fair pairing: both queues stay near empty, so `put_nowait` never has to
    park a producer and `push` never returns False.
    """
    ring = SpscRing(capacity)
    start = time.perf_counter()
    for i in range(total):
        ring.push(i)
        ring.pop()
    ring_ns = (time.perf_counter() - start) / total * 1e9

    q = queue.Queue(maxsize=capacity)
    start = time.perf_counter()
    for i in range(total):
        q.put_nowait(i)
        q.get_nowait()
    queue_ns = (time.perf_counter() - start) / total * 1e9
    return ring_ns, queue_ns


def expected_checksum(total):
    return total * (total - 1) // 2


def show_wrap():
    ring = SpscRing(4)
    print("capacity", ring.capacity, "mask", ring._mask)
    for i in range(4):
        assert ring.push(i)
    print("full, push(4) accepted?", ring.push(4), "len", len(ring))
    got = [ring.pop(), ring.pop()]
    print("drained two:", got, "len", len(ring))
    assert ring.push(4) and ring.push(5)
    # head is at 2, tail at 6: both counters are past the slot count.
    print("after wrap head", ring._head, "tail", ring._tail,
          "slots", ring._slots)
    print("drain:", [ring.pop() for _ in range(4)])
    print("empty pop is MISSING?", ring.pop() is MISSING)


def main():
    show_wrap()
    total = 100_000
    capacity = 1024
    want = expected_checksum(total)
    print(f"\ntransferring {total:,} ints through a {capacity}-slot queue")
    print(f"{'transport':<28}{'seconds':>10}{'msgs/sec':>12}{'checksum ok':>13}")

    rows = [
        ("spsc ring, spin", lambda: drain_with_ring(total, capacity, False)),
        ("spsc ring, yield", lambda: drain_with_ring(total, capacity, True)),
        ("queue.Queue", lambda: drain_with_queue(total, capacity)),
    ]
    times = {}
    for label, fn in rows:
        elapsed, received = fn()
        times[label] = elapsed
        ok = sum(received) == want and len(received) == total
        print(f"{label:<28}{elapsed:>10.3f}{total / elapsed:>12,.0f}"
              f"{str(ok):>13}")

    base = times["queue.Queue"]
    for label in ("spsc ring, spin", "spsc ring, yield"):
        print(f"{label:<28} {times[label] / base:.2f}x the queue's time")

    ring_ns, queue_ns = single_threaded_pair_ns(200_000, capacity)
    print(f"\none thread, no handoff: push+pop {ring_ns:.0f} ns, "
          f"put_nowait+get_nowait {queue_ns:.0f} ns")
    print(f"lock-free ring is {queue_ns / ring_ns:.2f}x cheaper per pair")


if __name__ == "__main__":
    main()
