# Merkle trees, in about sixty lines

*2026-12-13*

A Merkle tree hashes each data block into a leaf, hashes pairs of nodes into
parents, and repeats until one hash is left: the root. That single 32-byte
root commits to every leaf, so two parties holding the same root agree on the
entire data set without exchanging it.

The trade you get is **O(log n) membership proofs**. To prove leaf `i` belongs
to the tree you send the root, the leaf, its index, and one sibling hash per
level. The verifier recomputes upwards and compares. For a million leaves that
is 20 hashes — a few hundred bytes instead of the data set.

## Why it shows up everywhere

- **Git** — trees and commits hang off parent hashes; changing a file changes
  every ancestor hash up to the commit.
- **Certificate Transparency** — SCTs prove a certificate is in the public log.
- **Blockchains** — a block header commits to all transactions; light clients
  verify single transactions against the header.
- **Anti-entropy / sync** — compare roots, descend only into subtrees that
  disagree. This is how Dynamo-style stores reconcile replicas cheaply.

## Two details that are easy to get wrong

**Domain separation.** Hash leaves as `SHA256(0x00 || data)` and inner nodes as
`SHA256(0x01 || left || right)`. Without the prefixes, a crafted leaf can hash
to the same value as some inner node, and the verifier accepts a proof for data
that was never in the tree. The demo does this properly.

**Odd node counts.** Several conventions exist: promote the lone node, duplicate
it, or pad with a fixed empty hash. This demo duplicates the last node and marks
the sibling side in the proof, so verification never needs to know `n`. Padding
is preferable when the tree must be consistent across implementations, since
duplication lets two different leaf lists share a root. `[a, b, c]` and
`[a, b, c, c]` hash to the same root here — a real limitation, not a bug in the
proofs.

## Try it

```console
$ python3 demos/merkle_tree.py
leaves: 5  height: 3
root:   69e1cb80c82444aaa5c19164fddd4bbdab6c808d40e81851805a5a803e521f52
  proof[0] for 'alpha': ok
  proof[1] for 'bravo': ok
  proof[2] for 'charlie': ok
  proof[3] for 'delta': ok
  proof[4] for 'echo': ok
  tampered proof[0]: rejected
```

## What this demo deliberately omits

Sparse trees (needed for key-value stores), proof batching, persistence of the
node cache, and second-preimage hardening beyond the domain prefixes. Those are
where the real engineering lives; the core idea is small.
