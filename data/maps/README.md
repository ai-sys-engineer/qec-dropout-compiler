# Archived Defect Maps (`train`, `R7`, `R8`)

This directory contains the exact RNG-sampled hardware defect maps (`dead_qubits` and
`dead_couplers`) used across development (`train`), diagnostic (`R7`), and held-out
(`R8`) evaluations:

- `bb144_train.json` (10 maps) & `surface_d7_train.json` (8 maps) — training set (`seed=20261126`)
- `bb144_r7.json` (20 maps) & `surface_d7_r7.json` (16 maps) — diagnostic set (`seed=20261126`, used for compiler bug diagnosis)
- `bb144_r8.json` (20 maps) & `surface_d7_r8.json` (16 maps) — **blind held-out evaluation set** (`seed=20261130`)
- `R7_TRAIN_MANIFEST_SHA256.json` & `R8_MANIFEST_SHA256.json` — SHA-256 integrity manifests

## Qubit-ID Compatibility

The integer qubit IDs inside these JSON files correspond to the four benchmark graph
layouts used in the baseline comparison (`bb144_hex`, `bb144_deg5`, `surface_d7_square`,
`surface_d7_hex`). Because those benchmark JSON files are intentionally omitted from
this MIT repository, **do not** apply these archived map IDs directly to
`bench_generators.make_bb144_gross_demo()` (which uses a standalone textbook canonical
numbering). `codes.validate_defect_map_compatibility()` enforces this guard automatically.

To reproduce exact per-map `R8` tables with matching qubit IDs, see [`../../REPRODUCING_BENCHMARKS.md`](../../REPRODUCING_BENCHMARKS.md).
