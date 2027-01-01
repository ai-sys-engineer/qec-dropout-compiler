# Provenance, Verification, and Audit Record

Verification record for [`RESULTS.md`](RESULTS.md) and [`results/`](results/): clean-room boundary, SHA-256/AST provenance, the post-unseal `SI1000` wrapper fix, evaluation blindness, archived-JSON naming notes, and AI authorship.

---

## 1. Clean-Room & License Boundary

- **Repository license:** [MIT License](LICENSE) (covers whatever rights the author holds in the code and data here; parts written by AI may not be protected by copyright; grants no rights to third-party code, data, or patents).
- **No third-party comparator artifacts:** Contains zero `riverlane/ACID` (`CC BY-NC-SA 4.0`) source code, benchmark graph JSONs (`bb144_hex`, `bb144_deg5`, `surface_d7_square`, `surface_d7_hex`), ACID wrappers, or ACID `.stim` files. All `src/` modules operate on standard `stim.Circuit` objects.
- **External comparator boundary:** `riverlane/ACID` was installed locally in a separate environment to run baseline comparisons, and its `README`, example scripts, and installed package files were opened to set up benchmarks. `family_C` (`src/compiler.py`) was written in clean-room sessions with no access to ACID; `v2.1` (`src/compiler_v2_1.py`) and the remaining modules were independently written without copying ACID code.
- **Qubit-ID & hygiene guards:** `codes.validate_defect_map_compatibility()` blocks applying archived study maps (`data/maps/*`) to the standalone demo graph (`gross_demo_algebraic`). `tests/test_standalone_cleanroom.py::test_clean_room_source_boundary` verifies zero `acid` imports, `runpy.run_path` calls, or local filesystem paths (`/work/`, `/plan/`, `/home/`, `/tmp/claude-1000`) in `src/`.

---

## 2. Source Code SHA-256 Provenance & Module Layout

- **Manifest & AST verification:** As-tested (`original_sha256`) and released (`released_sha256`) SHA-256 digests for all 33 shipped source, manifest, and result files are listed in [`results/SHA256_SCRUB_MANIFEST.json`](results/SHA256_SCRUB_MANIFEST.json) and checked by `pytest` against `results/v2_1_vs_family_C/frozen.json`. Historical comments and internal labels were stripped before release; every compiler and verifier module was mechanically verified AST-identical (docstrings stripped) with byte-identical compiled Stim circuits, with string-only exceptions in `src/r8_summarize.py` (two cleaned Markdown headings) and `src/qec_lib/codes.py` / `fast_scoring.py` (minor error-message wording). Outside the compilers and verifiers, `src/codes.py` (added `build_benchmark_code()` and a qubit-ID guard, removed a local path), `src/r8_common.py` (updated paths, removed unused constants), and `src/bench_generators.py` (new for this release) are not AST-identical; see the manifest.
- **Why `src/` and `src/qec_lib/` both ship five core modules:** `src/qec_lib/` is the frozen helper snapshot (`fair_verifier.py`, `codes.py`, `bench_generators.py`, `circuit_conventions.py`, `detector_completeness_gate.py`, plus `base_partitions.json`, `body_completeness.py`, `fast_scoring.py`, `primitives.py`) pinned with `v2.1` in `frozen.json`. Keeping it separate from `family_C`'s top-level `src/` modules preserves exact SHA-256 reproducibility for both compilers.

---

## 3. Post-Unseal `SI1000` Wrapper Fix & Remaining Boundary Asymmetries

- **Bug and fix:** The `Uniform+idle` (`joint_mpp`) tracks had `0/20` missing checks and were never modified. In the initial `SI1000` run (`transversal_z`/`x`), a bug in `src/fair_verifier.py` omitted final-boundary detectors on qubits measured without reset near cycle end (`61` Z / `4` X omitted on `acid_wrapped`, `18` Z / `9` X on `family_C`), creating an artificial `d = 2` on `acid_wrapped` `bb144_r8_14` Z (`16` errors). Patching final-boundary completion (`track_init_dep=True`), certifying `0` missing body-anchored checks and `0` observable leaks across `184/184` circuits via [`src/detector_completeness_gate.py`](src/detector_completeness_gate.py), and re-decoding all `80/80` unchanged compiled circuits (`seed = 20261126`) reproduced all `40/40` unmodified jobs bit-exactly, restored `bb144_r8_14` Z to `d = 6` (`16 → 3` errors; `10/13` fixed shots fired restored checks on replay), shifted pooled `SI1000-Z` `tesseract_sb` from `5.67×` (`187` vs. `33`) to `5.27×` (`174` vs. `33`), and left `SI1000-X` `tesseract_sb` unchanged at `9.29×` (`158` vs. `17`). Both initial ([`results/blind_eval/`](results/blind_eval/)) and corrected ([`results/si1000_corrected/`](results/si1000_corrected/)) datasets remain archived.
- **Remaining boundary asymmetries:** (1) At the initial boundary, `src/fair_verifier.py` retains `76` preparation-dependent detectors on `acid_wrapped` `SI1000-X` (`bb144_r8_10`–`19`; `family_C`: `0`; plus `34` in Surface `d = 7`), which are deterministic only for known product-state inputs (not arbitrary unknown states). (2) Final-boundary completion emits only state-independent (`init_dep == 0`) stabilizers, excluding `2` prep-anchored final parities on `family_C` `bb144_r8_19` (`acid_wrapped`: `0`; plus `21` in Surface `d = 7`). Both asymmetries give the baseline extra boundary checks; on heuristic decoders (`relay_bp_s5`, `bposd_r7`), boundary-check changes shift counts `~1–3%` in either direction.

---

## 4. Splits, Blindness & Archived JSON Notes

- **Splits:** `train` (`10` BB144 + `8` Surface, `seed = 20261126`), diagnostic `R7` (`20` + `16`, [`R7_TRAIN_MANIFEST_SHA256.json`](data/maps/R7_TRAIN_MANIFEST_SHA256.json)), and sealed `R8` (`20` + `16`, `seed = 20261130`, [`R8_MANIFEST_SHA256.json`](data/maps/R8_MANIFEST_SHA256.json)). `family_C` on `R8` was **blind**; `v2.1` on `R8` was **non-blind** (evaluated after `R8` was open and `family_C`'s failures on `r8_16`/`r8_18` motivated the search). Cloud `ms/shot` jitter across 40 identical VM re-runs was `0.82×–1.25×` (`~±20%`).
- **Why the blind `v2.1` vs. `family_C` files say `"practice"`:** In [`results/v2_1_vs_family_C/`](results/v2_1_vs_family_C/), `results.json` (`"which": "practice"`), `maps.json` (`"split": "practice_v2_1"`, IDs `prac_00`–`prac_19`), and `frozen.json` (`"practice_map_seed": 2026122301`) carry the certification script's internal split name, kept untouched so file SHA-256 hashes remain verifiable. Both compilers, `qec_lib/`, and the evaluation rules were frozen first (`frozen_at: 2026-12-23T21:12:16`) before drawing those 20 maps and completing the run (`finished_at: 2026-12-24T01:57:15`).
- **Top-level metadata in `results/v2_1_vs_acid/raw_results.json`:** The top-level `map_outcomes` block was carried over from `blind_eval` (Dec 13) and describes `family_C` and ACID, not `v2.1`. By contrast, `parity_gate` was re-run fresh on `2026-12-25T16:57:06Z` to verify bit-exact VM-vs.-laptop parity using the earlier `R7` `family_C`/ACID reference cases; the 80 `jobs` entries are `v2.1`.
- **Other legacy internal labels:** Archived JSON keys, manifests, and helper identifiers such as `b42` / `b40` (`b42_gate_passed`, `wasted_stabilizers_b40`, `_complete_transversal_final_boundary_b42`) and private dev spec names in `data/maps/*MANIFEST*.json` were left unchanged to preserve verified SHA-256 hashes.

---

## 5. Privacy Scrubbing & AI Authorship

- **Hostname scrubbing:** Raw cloud JSONs (`results/{blind_eval,si1000_corrected,v2_1_vs_acid}/raw_results.json`) had VM/container `hostname` values replaced with neutral labels (`gcp-n2-highcpu-32` / `laptop`) with zero numerical changes (hashes in [`results/SHA256_SCRUB_MANIFEST.json`](results/SHA256_SCRUB_MANIFEST.json)).
- **AI authorship:** `family_C`, verification modules, and analysis scripts were built with AI coding agents under human research direction and read-only cross-model auditing (no manual line-by-line human code review). `v2.1` originated from a generation-4 full-file proposal in a modified [ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve) run seeded from simplified `family_C` (no access to `R8`), then repaired and refined with AI coding tools. All correctness properties (hardware validity, determinism, detector completeness, AST equivalence, exact distances, and benchmark recounts) are verified mechanically via `stim`, `OR-Tools`, `tropidist`, and `pytest`.
