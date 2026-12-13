# daily-bytes

[![tests](https://github.com/shreyashnpc/daily-bytes/actions/workflows/ci.yml/badge.svg)](https://github.com/shreyashnpc/daily-bytes/actions/workflows/ci.yml)

One small, self-contained build per day: a runnable demo, tests that prove it
works, and a short note on the idea behind it. Python standard library only —
no dependencies, no setup.

```console
python3 demos/<name>.py                      # run a demo
python3 -m unittest discover -s tests -v     # run every test
```

## Index

| Date | Topic | Demo | Note |
| --- | --- | --- | --- |
| 2026-12-13 | Merkle trees with inclusion proofs | [`demos/merkle_tree.py`](demos/merkle_tree.py) | [`notes/2026-12-13-merkle-tree.md`](notes/2026-12-13-merkle-tree.md) |
