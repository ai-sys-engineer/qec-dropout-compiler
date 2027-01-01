# Reproducing Benchmarks and External Baseline Runs

This repository (`qec-dropout-compiler`) is licensed under the **MIT License** and contains **no source code, benchmark JSONs, or `.stim` circuit outputs from `riverlane/ACID`**. All shipped modules operate strictly on standard `stim.Circuit` objects and self-contained Python dependencies.

The full-check scheduling baseline in [`RESULTS.md`](RESULTS.md) is **`riverlane/ACID`** (Stasiu Wolanski, *Automated Compilation Including Dropouts: Tolerating Defective Components in Stabiliser Codes*, [arXiv:2512.01943](https://arxiv.org/abs/2512.01943)), a separate project under **CC BY-NC-SA 4.0** (NonCommercial–ShareAlike).

---

## 0. Reproducing Tables and Figures Locally (Standalone)

No external files are required to verify the archived numbers or regenerate the README plots:

```bash
# Verify provenance hashes, run compiler smoke tests, and recount all published totals from results/:
pytest -v

# Regenerate figures/bb144_r8_summary.png and figures/v2_1_vs_family_c_blind.png from results/:
python scripts/generate_figures.py
```

---

## 1. Install `riverlane/ACID` in a Separate Environment

To re-run the external baseline comparisons, create a separate virtual environment outside this repository and install `riverlane/ACID` under its own `CC BY-NC-SA 4.0` license:

```bash
# Outside qec-dropout-compiler/
git clone https://github.com/riverlane/ACID.git ../external_acid
cd ../external_acid
# Exact commit evaluated in the archived R8 comparison:
git checkout 801b2ab41d2e
```

Follow `riverlane/ACID`'s own `README.md` for installation (archived runs used `OR-Tools 9.15.6755` and `stim 1.16.0`).

---

## 2. Export Matching Benchmark Graph JSONs (for Exact `R8` Qubit-ID Parity)

The archived defect maps in [`data/maps/`](data/maps/) (`bb144_r8.json`, `surface_d7_r8.json`, `bb144_r7.json`, `surface_d7_r7.json`) store integer `dead_qubits` and `dead_couplers` indexed to the four benchmark graph layouts from Wolanski (`arXiv:2512.01943` §5):

- `bb144_hex` (`n = 144, k = 12, 432` edges)
- `bb144_deg5` (`n = 144, k = 12, 360` edges)
- `surface_d7_square` (`n = 109, k = 1`)
- `surface_d7_hex` (`n = 97, k = 1`)

Export each benchmark code from your separate `external_acid` installation into a local (gitignored) `benchmarks/<name>.json` file matching the schema expected by [`src/codes.py`](src/codes.py):

```json
{
  "num_qubits": 144,
  "expected_k": 12,
  "edges": [[0, 1], ...],
  "x_checks": [{"label": "X0", "qubits": [0, 1, ...]}, ...],
  "z_checks": [{"label": "Z0", "qubits": [0, 2, ...]}, ...],
  "coords": {"0": [0.0, 0.0], ...}
}
```

Set `QEC_BENCH_DIR=/path/to/benchmarks` when loading codes via `codes.load_code("bb144_hex")`. `.gitignore` excludes `benchmarks/*.json` and `*acid*.stim` so external files are not accidentally committed.

---

## 3. Exact Evaluation Parameters

1. **ACID solver budgets:** Run ACID's BB144 / Surface compilation CLI for each defect map in `data/maps/bb144_r8.json` (and `surface_d7_r8.json`) at three CP-SAT time limits — **`25 s`**, **`60 s`**, and **`120 s`** — with `R = ceil(target_layers / L)` (`target_layers = 24` for BB144, `28` for Surface `d = 7`). Select the gate-passing export by `(lowest L, full-gate > core-only, fewest total_physical_ticks, highest budget)`. (On `R8`, all 20 BB144 maps produced identical `L` across 25/60/120 s and selected `120 s`.)
2. **Matched reset convention (`m_only`):** Normalize both compilers' circuits to identical measurement-only Pauli-frame tracking (`M`/`MX`, zero active mid-circuit resets) via [`src/circuit_conventions.py`](src/circuit_conventions.py) (`normalize_to_m_only`).
3. **`family_C` compilation:** Compile each map with [`src/compiler.py`](src/compiler.py) using `frozen_family_c_config(dem_iters=4)` from [`examples/compile_gross_demo.py`](examples/compile_gross_demo.py).
4. **Memory wrapping & completeness gate:**
   - **Uniform+idle (`p = 1e-3` and `2.5e-3`):** Wrap physical ticks with [`src/fair_verifier.py`](src/fair_verifier.py) (`mode="joint_mpp"`). Evaluate both `acid_native` and `acid_wrapped`, comparing against the variant with the lower pooled failure rate per decoder.
   - **`SI1000-Z` / `SI1000-X` (`p = 1e-3`) and Surface `d = 7`:** Wrap physical ticks with [`src/fair_verifier.py`](src/fair_verifier.py) (`mode="transversal_z"` / `"transversal_x"`) and verify `missing_new_body_anchored == 0`, `body_anchored_observable_leak == 0`, and `obs_rank_preserved == True` via [`src/detector_completeness_gate.py`](src/detector_completeness_gate.py).
5. **Decoders & exact distances:**
   - Pinned decoders (`seed = 20261126`, `20,000` shots/map at `p = 1e-3`, `1,000` shots/map at `p = 2.5e-3`): `tesseract-decoder==0.1.1.dev20261117025421` (`tesseract-short-beam`, primary at `p = 1e-3`), `relay-bp==0.3.0` (`S5`, primary at `p = 2.5e-3`), `ldpc==2.4.1` (`osd_cs-7`, 30 iter), and `PyMatching==2.4.0` (Surface `d = 7`, `100k–500k` shots stopping at 500 failures).
   - Exact circuit distances certified with [`tropidist`](https://github.com/Fanerst/tropidist) (MIT, commit `6dfdc653ae4e`) across full 24-layer split-CSS sectors with independent Stim physical error replays.
6. **Aggregation:** Pass raw shot-count JSONs to [`src/r8_summarize.py`](src/r8_summarize.py) to reproduce the Wilson CIs, Katz rate-ratio CIs, one-sided stratified CMH tests, and Sinter CSVs in [`results/`](results/). See [`PROVENANCE.md`](PROVENANCE.md) for exact hash and audit details.

---

## 4. Compiler `v2.1`

**The blind comparison against `family_C` requires no external files.** All 20 maps are in [`results/v2_1_vs_family_C/maps.json`](results/v2_1_vs_family_C/maps.json). `v21.run_compiler(maps, seed=50123, det_budget=None, wall_budget_per_map=None)` compiles them in order. To compile map index `i` (0-based) alone, pass `seed = 50123 + 1009 * i`.

**On ACID's layouts or a custom coupling graph**, provide both the coupling graph and a 2-layer base partition:

```python
import json
import codes, compiler, compiler_v2_1 as v21

chip = next(m for m in json.load(open("data/maps/bb144_r8.json")) if m["map_id"] == "bb144_r8_19")
code = codes.load_code(chip["benchmark"])           # requires QEC_BENCH_DIR, see Section 2
start = compiler.canonical_base_partition(code)     # same base partition as family_C

v21.get_cleanroom_code = lambda name: code
v21.load_base_partition = lambda name: ([*start[0]], [*start[1]])
out = v21.run_compiler([dict(chip, code_name=chip["benchmark"])], seed=50123, det_budget=None, wall_budget_per_map=None)
circuit_text = out["circuits"]["bb144_r8_19"]
```

Each `R8` map was compiled individually with `seed = 50123`, then evaluated identically to Section 3. Archived runs used `OR-Tools 9.15.6755`; different `OR-Tools` versions may produce different circuits.

---

## 5. License Boundary Reminder

`riverlane/ACID` is licensed under **CC BY-NC-SA 4.0**. If you use `qec-dropout-compiler` in a commercial setting, run only the MIT-licensed code in this repository and do not invoke `riverlane/ACID` unless you hold an appropriate license from its copyright holder.
