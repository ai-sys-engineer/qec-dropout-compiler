# `qec-dropout-compiler`

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

When a quantum processor has dead qubits or dead couplers, standard error-correction circuits break or require extra contraction layers that drive up logical error rates. This repository provides two independently written MIT compilers—**`family_C`** (`src/compiler.py`, clean-room) and **`v2.1`** (`src/compiler_v2_1.py`)—that exploit redundant stabilizers in the `[[144, 12, 12]]` Bivariate Bicycle ("gross") code to omit obstructed checks while preserving the full stabilizer span, falling back to Steiner-tree repairs only when clustered defects exceed redundancy.

Included standalone are a memory-circuit verifier (`src/fair_verifier.py`), an independent detector-completeness gate (`src/detector_completeness_gate.py`), and the raw simulation datasets in [`results/`](results/). Across 20 held-out `R8` `BB144` dropout maps (`p = 1e-3`, `400,000` shots, `tesseract_sb`, `Uniform+idle`), pooled logical failures were `142` for the full-check baseline ACID, `47` for `family_C` (blind), and `22` for `v2.1` (non-blind), with `L = 2` contraction layers on `16/20` maps vs. `4/20` for ACID.

![BB144 R8 Benchmark Summary](figures/bb144_r8_summary.png)

**Detailed docs:** Pooled tables, subset breakdowns, exact distances, and Surface `d = 7` data are in [`RESULTS.md`](RESULTS.md). License/provenance boundary, SHA-256/AST verification, `SI1000` wrapper fix, and archived-JSON notes are in [`PROVENANCE.md`](PROVENANCE.md). External baseline reproduction is in [`REPRODUCING_BENCHMARKS.md`](REPRODUCING_BENCHMARKS.md).

---

## Quickstart

Runs standalone with no external repositories or benchmark JSONs required:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip && pip install -e ".[dev,plots]"

pytest -v                                                              # tests + exact results/ recounts
python examples/compile_gross_demo.py --dead-qubits 5 --dem-iters 1    # family_C demo
python examples/compile_gross_demo.py --family v2.1 --dead-qubits 5    # v2.1 demo
python scripts/generate_figures.py                                     # regenerate plots from results/
```

Python example (`v2.1` on a 5-coupler map from `results/v2_1_vs_family_C/maps.json`):

```python
import json, compiler_v2_1 as v21

entry = json.load(open("results/v2_1_vs_family_C/maps.json"))["maps"][12]
out = v21.run_compiler([entry], seed=50123, det_budget=None, wall_budget_per_map=None)
circuit_text = out["circuits"][entry["map_id"]]
```

---

## Summary Data

All numbers derive from [`results/`](results/); `pytest` recounts the headline totals. Under `Uniform+idle`, depolarizing noise `p` applies to gates, resets, measurements, and idle qubits (ACID's paper Appendix C omits idle noise); every row compares compilers under the same noise model, decoder settings, and RNG seed. ACID (Wolanski, [`arXiv:2512.01943`](https://arxiv.org/abs/2512.01943)) is reported in its lower-failure-rate variant (`acid_wrapped` or `acid_native`) per track.

### Held-Out `R8` (`20` `BB144` Maps; `family_C` blind, `v2.1` non-blind)

| Track | Noise `p` | Decoder | Shots | ACID Fails | `family_C` (blind) | `v2.1` (non-blind) |
|---|---:|---|---:|---:|---:|---:|
| Uniform+idle *(primary)* | `1e-3` | `tesseract_sb` | `400,000` | `142` | `47` (`3.02×`) | `22` (`6.45×`) |
| Uniform+idle *(high-noise)* | `2.5e-3` | `relay_bp_s5` | `20,000` | `1,715` | `886` (`1.94×`) | `336` (`5.10×`) |
| `SI1000-Z` *(corrected)* | `1e-3` | `tesseract_sb` | `400,000` | `174` | `33` (`5.27×`) | `24` (`7.25×`) |
| `SI1000-X` *(corrected)* | `1e-3` | `tesseract_sb` | `400,000` | `158` | `17` (`9.29×`) | `34` (`4.65×`) |

*Ratios are `ACID / compiler`; 95% CIs and secondary decoders (`relay_bp_s5`, `bposd_r7`) are in [`RESULTS.md`](RESULTS.md).*

**Blind `v2.1` vs. `family_C` (separate 20-map suite on this repo's layouts, `p = 2.5e-3`; no ACID):** Under `Uniform+idle`, `v2.1` recorded `571` vs. `682` failures (`1.19×`, `10k` shots, `osd_cs-7`) on 10 six-coupler maps, `657` vs. `1,753` (`2.67×`, `5k` shots) on 10 five-coupler maps, and `249` vs. `1,147` (`4.61×`, `10k` shots) across all 20 maps under `Relay-BP`. Full blind tables (including `SI1000-Z/X`) and plot are in [`RESULTS.md`](RESULTS.md#5-compiler-v21).

---

## How the Compilers Work

The `[[144, 12, 12]]` gross code defines `72` X-checks and `72` Z-checks with `66` linearly independent checks per basis (`6` redundant per basis).

- **`family_C` (`src/compiler.py`):** Starts from a canonical 2-layer base partition (`d_end = 8` on `bb144_hex`), computes the punctured CSS subspace, uses deterministic `OR-Tools` CP-SAT to omit obstructed checks while preserving full stabilizer rowspace span, adds Steiner-tree repair layers when dropouts exceed redundancy, and runs up to 4 Stim DEM-feedback passes. Supports BB144 and Surface codes (`~30 s–3 min`/map).
- **`v2.1` (`src/compiler_v2_1.py`):** Builds up to two commuting quotient-reduced plans and multiple CP-SAT schedules with dedicated per-layer fill budgets, selects candidates via a short 300-shot uniform-noise simulation (`p = 2.5e-3`), and retains Stim DEM refinement only when it reduces simulated failure rate (`~8 s–2 min`/map; cross-machine parity requires `OR-Tools 9.15.6755`). `src/qec_lib/` is the separate helper snapshot pinned with `v2.1` (comment-cleaned for release; original and released hashes in `results/SHA256_SCRUB_MANIFEST.json`), kept apart from `family_C`'s top-level `src/` modules.

---

## Scope and Caveats

All results are memory-circuit simulations on `≤144` qubits with `≤4` dead qubits and `≤4` dead couplers.

- **Non-redundant codes (`Surface d = 7`):** Check-redundancy scheduling does not apply without redundant checks. On local `PyMatching` Surface `d = 7`, `family_C` yields geometric-mean ratio `1.0385×` (`SI1000-Z`) and `0.6377×` (`SI1000-X`), with a known gauge-extraction bug leaving 1 X + 1 Z check unmeasured on `surface_d7_r8_07` (`0/40` BB144 maps). `v2.1` supports BB144 only.
- **`v2.1` `SI1000-X` & uncertified distances:** `v2.1` had higher failures than `family_C` on `R8` `SI1000-X` (`34` vs. `17`) and on the 5 blind 6-coupler maps with `3–4` dead qubits (`185` vs. `129` in `1,250` shots). Exact `tropidist` distances were certified for `family_C` and ACID (`80/80` `SI1000` circuits), not `v2.1`.
- **Blindness & map concentration:** `family_C`'s `Uniform+idle` `p = 1e-3` lead over ACID is concentrated on 3 of 20 maps (`r8_08`, `r8_09`, `r8_19`); excluding them it is `42` vs. `66` failures (`1.57×`, `p = 0.013`), and the other 17 maps have overlapping 95% CIs. `v2.1` on `R8` was non-blind (excluding `r8_16` and `r8_18`, `v2.1` and `family_C` both had `19` failures in `360,000` shots). On the blind 6-coupler maps (`Uniform+idle`, `osd_cs-7`), removing `prac_07` leaves `518` vs. `516` in `9,000` shots. On `R8` at `p = 2.5e-3` (`relay_bp_s5`), `family_C` had `>3×` higher LER than ACID on `r8_16` and `r8_18`, and `732` vs. `675` across the 10 five-coupler maps; mean physical ticks/layer on `R8` was `7.00` (ACID) vs. `7.22` (`family_C`).
- **Audit disclosures:** The post-unseal `SI1000` wrapper fix, remaining boundary asymmetries, and legacy internal names in `results/` (`practice`, `b42`) are documented in [`PROVENANCE.md`](PROVENANCE.md).

---

## Related Work, Provenance, and License

- **Related work:** ACID (Wolanski, [`arXiv:2512.01943`](https://arxiv.org/abs/2512.01943)); manual redundant-stabilizer omission for logical measurements (Blackwell et al., IBM, Dec 22, 2026, [`arXiv:2612.37397`](https://arxiv.org/abs/2612.37397), published after the Dec 12–13 `family_C` blind run; not compared here); `tropidist` exact distance certification (Cheng, Guo, and Pan, [`arXiv:2611.08247`](https://arxiv.org/abs/2611.08247)); Surface-code dropouts and dynamical BB codes ([`arXiv:2512.10871`](https://arxiv.org/abs/2512.10871), [`arXiv:2504.08918`](https://arxiv.org/abs/2504.08918)).
- **License, provenance & AI authorship:** Contains no `riverlane/ACID` (`CC BY-NC-SA 4.0`) source code, benchmark JSONs, or `.stim` files. Most of this code and documentation was written by AI coding agents under human research direction and cross-model read-only auditing (no manual line-by-line human code review), so parts of it may not be protected by copyright; the [MIT License](LICENSE) covers whatever rights the author holds and grants no rights to third-party code, data, or patents. Correctness properties are verified mechanically via `stim`, `OR-Tools`, `tropidist`, AST checks, and `pytest` ([`PROVENANCE.md`](PROVENANCE.md)).
- **Citation:** See [`CITATION.cff`](CITATION.cff) (also cite Wolanski `arXiv:2512.01943` for ACID baseline counts and Cheng, Guo, and Pan `arXiv:2611.08247` for `tropidist`).
