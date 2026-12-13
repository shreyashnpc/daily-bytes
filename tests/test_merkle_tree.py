import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demos"))

from merkle_tree import MerkleTree, leaf_hash, verify_proof  # noqa: E402


class MerkleTreeTest(unittest.TestCase):
    def test_single_leaf_root_is_leaf_hash(self):
        tree = MerkleTree([b"only"])
        self.assertEqual(tree.root, leaf_hash(b"only"))
        self.assertEqual(tree.height, 0)

    def test_roots_differ_when_data_differs(self):
        a = MerkleTree([b"a", b"b", b"c"]).root
        b = MerkleTree([b"a", b"b", b"d"]).root
        self.assertNotEqual(a, b)

    def test_root_is_order_sensitive(self):
        self.assertNotEqual(MerkleTree([b"a", b"b"]).root, MerkleTree([b"b", b"a"]).root)

    def test_every_proof_verifies_for_all_sizes(self):
        for size in range(1, 10):  # covers even and odd leaf counts
            leaves = [f"leaf-{i}".encode() for i in range(size)]
            tree = MerkleTree(leaves)
            for i, leaf in enumerate(leaves):
                with self.subTest(size=size, index=i):
                    self.assertTrue(verify_proof(leaf, tree.proof(i), tree.root))

    def test_tampered_leaf_is_rejected(self):
        tree = MerkleTree([b"alpha", b"bravo", b"charlie"])
        proof = tree.proof(1)
        self.assertFalse(verify_proof(b"bravo!", proof, tree.root))

    def test_proof_cannot_be_reused_for_other_index(self):
        tree = MerkleTree([b"a", b"b", b"c", b"d"])
        self.assertFalse(verify_proof(b"a", tree.proof(2), tree.root))

    def test_proof_length_is_tree_height(self):
        tree = MerkleTree([f"leaf-{i}".encode() for i in range(8)])
        self.assertEqual(len(tree.proof(0)), tree.height)

    def test_rejects_empty_tree_and_bad_index(self):
        with self.assertRaises(ValueError):
            MerkleTree([])
        with self.assertRaises(IndexError):
            MerkleTree([b"a"]).proof(1)

    def test_malformed_proof_returns_false(self):
        tree = MerkleTree([b"a", b"b"])
        self.assertFalse(verify_proof(b"a", [("zz", "right")], tree.root))
        self.assertFalse(verify_proof(b"a", [("00" * 32, "sideways")], tree.root))


if __name__ == "__main__":
    unittest.main()
