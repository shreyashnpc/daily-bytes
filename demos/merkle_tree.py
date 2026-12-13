"""Minimal Merkle tree with inclusion proofs. SHA-256, stdlib only.

A Merkle tree hashes every data block into a leaf, then hashes pairs of nodes
together until a single root remains. Changing any leaf changes the root, and
any leaf can be proven to belong to the tree with only O(log n) sibling hashes.

Leaves and inner nodes are domain-separated (0x00 / 0x01 prefixes) so a leaf
hash can never be passed off as an inner-node hash.
"""

from __future__ import annotations

import hashlib
import sys

__all__ = ["MerkleTree", "leaf_hash", "node_hash", "verify_proof"]


def leaf_hash(data: bytes) -> str:
    """Hash a data block into a leaf node."""
    return hashlib.sha256(b"\x00" + bytes(data)).hexdigest()


def node_hash(left: str, right: str) -> str:
    """Hash two child hashes into their parent."""
    return hashlib.sha256(b"\x01" + bytes.fromhex(left) + bytes.fromhex(right)).hexdigest()


class MerkleTree:
    """Build a Merkle tree over a non-empty sequence of byte strings."""

    def __init__(self, leaves):
        self.leaves = [bytes(leaf) for leaf in leaves]
        if not self.leaves:
            raise ValueError("a Merkle tree needs at least one leaf")
        self.levels = self._build()

    def _build(self):
        levels = [[leaf_hash(leaf) for leaf in self.leaves]]
        while len(levels[-1]) > 1:
            level = levels[-1]
            if len(level) % 2:  # odd node count: promote a copy of the last node
                level = level + [level[-1]]
            levels.append([node_hash(level[i], level[i + 1]) for i in range(0, len(level), 2)])
        return levels

    @property
    def root(self) -> str:
        return self.levels[-1][0]

    @property
    def height(self) -> int:
        return len(self.levels) - 1

    def proof(self, index: int):
        """Return the audit path for leaf `index` as [(sibling_hash, side), ...]."""
        if not 0 <= index < len(self.leaves):
            raise IndexError(f"leaf index {index} out of range")
        path = []
        for level in self.levels[:-1]:
            if len(level) % 2:
                level = level + [level[-1]]
            sibling = index + 1 if index % 2 == 0 else index - 1
            side = "right" if index % 2 == 0 else "left"
            path.append((level[sibling], side))
            index //= 2
        return path


def verify_proof(leaf: bytes, proof, root: str) -> bool:
    """Recompute the root from one leaf and its audit path."""
    current = leaf_hash(leaf)
    try:
        for sibling, side in proof:
            if side == "right":
                current = node_hash(current, sibling)
            elif side == "left":
                current = node_hash(sibling, current)
            else:
                return False
    except (TypeError, ValueError):
        return False
    return current == root


def _demo(lines):
    tree = MerkleTree([line.encode() for line in lines])
    print(f"leaves: {len(tree.leaves)}  height: {tree.height}")
    print(f"root:   {tree.root}")

    for i, line in enumerate(lines):
        ok = verify_proof(line.encode(), tree.proof(i), tree.root)
        print(f"  proof[{i}] for {line!r}: {'ok' if ok else 'FAILED'}")

    tampered = lines[0].encode() + b" (tampered)"
    print(f"  tampered proof[0]: {'accepted (BUG)' if verify_proof(tampered, tree.proof(0), tree.root) else 'rejected'}")


if __name__ == "__main__":
    _demo(sys.argv[1:] or ["alpha", "bravo", "charlie", "delta", "echo"])
