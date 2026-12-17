"""Rendezvous (highest-random-weight) hashing.

Every node scores ``hash(key, node)`` and the key goes to the highest score.
There is no ring and no vnode tuning: the score is a per-key ranking, so the
load is balanced by construction and a joining node takes only the keys it
wins -- about 1/(n+1) of them -- no matter how lopsided the others are.

The price is a lookup that touches every node instead of walking a sorted
point list, which matters past a few hundred nodes.  This demo puts the two
strategies side by side on the same keys.
"""

from __future__ import annotations

import hashlib

from consistent_hash import HashRing

__all__ = ["pick", "counts"]


def _score(key: bytes, node: str) -> int:
    return int.from_bytes(
        hashlib.blake2b(key + b"|" + node.encode(), digest_size=8).digest(), "big"
    )


def _key_bytes(key: object) -> bytes:
    return key if isinstance(key, bytes) else ("k:" + str(key)).encode()


def pick(key: object, nodes) -> str:
    """Return the node with the highest score for this key."""
    nodes = list(nodes)
    if not nodes:
        raise LookupError("no nodes to choose from")
    key_bytes = _key_bytes(key)
    return max(nodes, key=lambda node: _score(key_bytes, node))


def counts(keys, nodes) -> dict[str, int]:
    tally = {node: 0 for node in nodes}
    for key in keys:
        tally[pick(key, nodes)] += 1
    return tally


def main() -> None:
    nodes = [f"cache-{i}" for i in range(8)]
    keys = [f"user:{i}" for i in range(20_000)]
    total = len(keys)

    print(f"rendezvous, {len(nodes)} nodes, {total:,} keys")
    owned = counts(keys, nodes)
    for node, share in sorted(owned.items()):
        print(f"  {node:>8}  {share:>6}  {share / total:7.2%}")

    before = {key: pick(key, nodes) for key in keys}
    new_nodes = nodes + ["cache-8"]
    moved = sum(1 for key in keys if pick(key, new_nodes) != before[key])
    print(f"\nadd cache-8: {moved:,} keys moved "
          f"({moved / total:.2%}, ideal {1 / 9:.2%})")

    ring = HashRing(nodes, vnodes=64)
    ring_before = {key: ring.get(key) for key in keys}
    ring.add("cache-8")
    ring_moved = sum(1 for key in keys if ring.get(key) != ring_before[key])
    print(f"\nchurn on one join, same keys, ideal {1 / 9:.2%}")
    print(f"  ring        {ring_moved / total:7.2%}")
    print(f"  rendezvous  {moved / total:7.2%}")

    print("\nlogical work per lookup")
    print(f"  ring        ~{(len(nodes) * ring.vnodes).bit_length()} comparisons "
          f"({len(nodes) * ring.vnodes} points, bisect)")
    print(f"  rendezvous  {len(new_nodes)} hash-and-compare")


if __name__ == "__main__":
    main()
