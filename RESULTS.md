# Benchmark Results (`BB144` `R8`, Surface `d = 7`, and `v2.1` Comparisons)

Pooled tables, subset breakdowns, and distance summaries matching the machine-readable per-map datasets in [`results/`](results/):

- **Sections 1–3:** `family_C` (`src/compiler.py`) vs. **ACID** (Wolanski, [`arXiv:2512.01943`](https://arxiv.org/abs/2512.01943)) on the 20 held-out `R8` `BB144` dropout maps.
- **Section 4:** Local Surface `d = 7` (`PyMatching`, `SI1000`, `p = 1e-3`, `64/64` circuits).
- **Section 5:** `v2.1` (`src/compiler_v2_1.py`) vs. ACID on `R8` (non-blind) and vs. `family_C` on 20 fresh maps (blind).

For SHA-256 provenance, AST equivalence, the `SI1000` wrapper fix, boundary asymmetries, and archived-JSON naming notes, see [`PROVENANCE.md`](PROVENANCE.md).

### Archived Data & Environment

- **Per-map datasets (`pytest` checks file hashes and headline totals):** [`results/blind_eval/`](results/blind_eval/) (`uniform+idle` + initial `SI1000`; `src/r8_summarize.py` reproduces every pooled statistic), [`results/si1000_corrected/`](results/si1000_corrected/) (corrected `SI1000`, `80/80` jobs), [`results/exact_distances_si1000.json`](results/exact_distances_si1000.json) (`80/80` exact full-24L `tropidist` distances, `0` Stim replay failures), [`results/surface_d7.json`](results/surface_d7.json) (`64/64` circuits), and [`results/v2_1_vs_acid/`](results/v2_1_vs_acid/) & [`results/v2_1_vs_family_C/`](results/v2_1_vs_family_C/) (`v2.1` datasets).
- **As-tested hashes & pinned stack (`seed = 20261126`):** `family_C` `d549b2db056b...`, `v2.1` `785e9af92e6a...` (full manifest in [`results/SHA256_SCRUB_MANIFEST.json`](results/SHA256_SCRUB_MANIFEST.json)); `stim==1.16.0`, `tesseract-decoder==0.1.1.dev20261117025421` (`tesseract-short-beam`), `relay-bp==0.3.0` (`S5`), `ldpc==2.4.1` (`osd_cs-7`, 30 iter), `PyMatching==2.4.0`, `tropidist` (MIT, `6dfdc653ae4e`).
- **Cloud VM & timing jitter:** `n2-highcpu-32` (`32` vCPUs, Xeon AVX-512), bit-exact against local parity checks before decoding. Shared-VM decode latencies (`ms/shot`) show `~±20%` run-to-run jitter (`0.82×–1.25×` across 40 identical re-runs).

---

## 1. Complete Pooled `BB144` `R8` Summary (`family_C` vs. ACID)

Per-map columns report non-overlapping 95% Wilson CIs (`Lower / Overlap / Higher` LER for `family_C` vs. ACID). Mean physical ticks/layer: `7.22` (`family_C`) vs. `7.00` (ACID). Contraction layers/cycle (`L`): `family_C` `16` at `L = 2`, `4` at `L = 4`; ACID `4` at `L = 2`, `5` at `L = 3`, `10` at `L = 4`, `1` at `L = 5` (identical across `25/60/120 s` CP-SAT budgets; `36` lower-`L` attempts proven `INFEASIBLE` at `120 s`). On diagnostic `R7` (`20` maps): `family_C` `16/20` at `L = 2` vs. `2/20` for ACID. Defect-free `bb144_hex` end-cycle distance: `d_end = 8` (`canonical_base_partition`, `tropidist`) vs. `d_end = 7` in local `OR-Tools 9.15` ACID runs.

| Track | Noise `p` | Decoder (* primary) | Baseline Variant (ACID) | `family_C` Fails | Baseline Fails | Ratio (Baseline/fC) [95% CI] | One-Sided CMH `p` | Per-Map (Lower / Overlap / Higher) | Maps `>3×` Higher |
|---|---:|---|---|---:|---:|---|---|---|---|
| Uniform+idle *(primary)* | `1e-3` | `tesseract_sb` * | `acid_wrapped` *(lower-rate)* | `47 / 400,000` | `142 / 400,000` | `3.02×` `[2.17, 4.20]` | `3.97e-12` | `3 / 17 / 0` | `0` |
| Uniform+idle *(secondary)* | `1e-3` | `tesseract_sb` | `acid_native` | `47 / 400,000` | `344 / 400,000` | `7.32×` | — | — | — |
| Uniform+idle *(secondary)* | `1e-3` | `relay_bp_s5` | `acid_native` *(lower-rate)* | `160 / 400,000` | `354 / 400,000` | `2.21×` `[1.84, 2.67]` | — | — | — |
| Uniform+idle *(secondary)* | `1e-3` | `relay_bp_s5` | `acid_wrapped` | `160 / 400,000` | `678 / 400,000` | `4.24×` `[3.57, 5.03]` | `7.35e-72` | `9 / 11 / 0` | `0` |
| Uniform+idle *(secondary)* | `1e-3` | `bposd_r7` | `acid_native` *(lower-rate)* | `988 / 400,000` | `3,759 / 400,000` | `3.80×` `[3.55, 4.08]` | — | — | — |
| Uniform+idle *(secondary)* | `1e-3` | `bposd_r7` | `acid_wrapped` | `988 / 400,000` | `5,923 / 400,000` | `5.99×` `[5.61, 6.41]` | `< 1e-300` | `16 / 4 / 0` | `0` |
| Uniform+idle *(high-noise)* | `2.5e-3` | `relay_bp_s5` * | `acid_native` *(lower-rate)* | `886 / 20,000` | `1,715 / 20,000` | `1.94×` `[1.79, 2.09]` | `3.23e-69` | `12 / 6 / 2` | `2` (`r8_16`, `r8_18`) |
| Uniform+idle *(high-noise)* | `2.5e-3` | `bposd_r7` | `acid_native` *(lower-rate)* | `2,272 / 20,000` | `5,400 / 20,000` | `2.38×` `[2.27, 2.49]` | `< 1e-300` | `14 / 4 / 2` | `0` |
| `SI1000-Z` *(corrected)* | `1e-3` | `tesseract_sb` * | `acid_wrapped` | `33 / 400,000` | `174 / 400,000` | `5.27×` `[3.63, 7.65]` | `1.08e-22` | `4 / 16 / 0` | `0` |
| `SI1000-Z` *(corrected)* | `1e-3` | `relay_bp_s5` | `acid_wrapped` | `119 / 400,000` | `920 / 400,000` | `7.73×` `[6.39, 9.36]` | `8.44e-137` | `10 / 10 / 0` | `0` |
| `SI1000-Z` *(corrected)* | `1e-3` | `bposd_r7` | `acid_wrapped` | `855 / 400,000` | `6,520 / 400,000` | `7.63×` `[7.10, 8.19]` | `< 1e-300` (`z = -66.6`) | `18 / 2 / 0` | `0` |
| `SI1000-X` *(corrected)* | `1e-3` | `tesseract_sb` * | `acid_wrapped` | `17 / 400,000` | `158 / 400,000` | `9.29×` `[5.64, 15.33]` | `1.73e-26` | `3 / 17 / 0` | `0` |
| `SI1000-X` *(corrected)* | `1e-3` | `relay_bp_s5` | `acid_wrapped` | `86 / 400,000` | `809 / 400,000` | `9.41×` `[7.53, 11.75]` | `2.28e-129` | `11 / 9 / 0` | `0` |
| `SI1000-X` *(corrected)* | `1e-3` | `bposd_r7` | `acid_wrapped` | `886 / 400,000` | `5,787 / 400,000` | `6.53×` `[6.09, 7.01]` | `< 1e-300` (`z = -60.5`) | `18 / 2 / 0` | `0` |

Sensitivity checks on the primary `Uniform+idle` (`p = 1e-3`, `tesseract_sb`) row: dropping any single map leaves pooled ratio `≥ 2.27×`; dropping the three maps with largest differences (`r8_08`, `r8_09`, `r8_19`) leaves `1.57×` (`p = 0.013`); per-layer normalization gives `3.00×`. Observed `tesseract_sb` decode time at `p = 1e-3`: median ratio `3.0×` (`1.03×–19.9×`, shorter on `20/20` maps), pooled `5.3×` (`40.9` vs. `217.1` ms/shot; `±20%` jitter).

---

## 2. `Uniform+idle` Per-Map Highlights & Exact Distances (`joint_mpp`, `0/20` Missing Checks)

Per-map shot counts, CIs, and latencies are archived in [`results/blind_eval/raw_results.json`](results/blind_eval/raw_results.json) and [`sinter_results.csv`](results/blind_eval/sinter_results.csv).

- **`p = 1e-3` (`tesseract_sb` vs. `acid_wrapped`):** Non-overlapping lower LER on `3/20` maps (`r8_08` `2` vs. `13`, `r8_09` `3` vs. `42`, `r8_19` `0` vs. `21` per `20,000` shots); `17` overlap; `0` higher.
- **`p = 2.5e-3` (`relay_bp_s5` vs. `acid_native`):** `12` lower / `6` overlap / `2` higher (`>3×` higher on `r8_16`: `267` vs. `49`, and `r8_18`: `399` vs. `128` per `1,000` shots, where `family_C` used `228` and `216` ticks vs. `168`). Across the 10 five-coupler maps (`bb144_deg5`), pooled failures are `732` (`family_C`) vs. `675` (`acid_native`) of `10,000`. Excluding `r8_08`, `r8_09`, and `r8_19`, the overall ratio is `1.07×` (`p = 0.06`).
- **Exact uniform `tropidist` distances (`family_C` vs. `acid_native`):** **`3` higher / `16` equal / `1` lower** for `family_C`—higher on `r8_16`, `r8_18`, `r8_19` (`6` vs. `5`), lower on `r8_01` (`6` vs. `7`), and tied on the other 16 maps (`d = 5` on `r8_02`–`09`, `r8_17`; `d = 6` on `r8_00`, `r8_10`–`15`). Per-map values are archived as `exact_d` in [`results/blind_eval/sinter_results.csv`](results/blind_eval/sinter_results.csv) (`json_metadata`); only the detailed uniform certificate JSON is omitted.

---

## 3. `SI1000-Z` / `SI1000-X` (`p = 1e-3`, Corrected Wrapper)

Per-map shot counts and exact full-24L `tropidist` certificates (`80/80` exact, `0` Stim replay failures) are in [`results/si1000_corrected/`](results/si1000_corrected/) and [`results/exact_distances_si1000.json`](results/exact_distances_si1000.json). Wrapper-bug details are in [`PROVENANCE.md`](PROVENANCE.md#3-post-unseal-si1000-wrapper-fix--remaining-boundary-asymmetries).

- **`si1000_z` (`tesseract_sb`):** Exact distance **`10` higher / `9` equal / `1` lower** for `family_C`; `4` non-overlapping lower maps (`r8_04`, `r8_09`, `r8_18`, `r8_19`), `16` overlap, `0` higher. The wrapper fix restored `acid_wrapped` `r8_14` Z from `d = 2` (`16` errors) to `d = 6` (`3` errors, shifting from lower to overlap).
- **`si1000_x` (`tesseract_sb`):** Exact distance **`4` higher / `14` equal / `2` lower** for `family_C`; `3` non-overlapping lower maps (`r8_09`, `r8_18`, `r8_19`), `17` overlap, `0` higher. Every map had unchanged `tesseract_sb` failure counts before vs. after the wrapper fix.

---

## 4. Supporting Benchmark: Local Surface `d = 7` (`PyMatching`, `SI1000`, `p = 1e-3`)

Full per-map rows (`64/64` circuits, all passing the detector-completeness gate) are in [`results/surface_d7.json`](results/surface_d7.json). Stopping rule: `100,000–500,000` shots (batches of `50,000`), early-stopping at `500` errors, symmetric `seed = 20261126`. On `surface_d7_r8_07`, `family_C`'s gauge extraction leaves 1 X + 1 Z stabilizer unmeasured due to a disconnected alive subgraph (`0` on ACID).

- **`si1000_z` (`16` maps):** `16/16` (`family_C`) vs. `15/16` (ACID) graphlike DEMs (`n = 15` both-valid geometric-mean ratio `Baseline / fC = 1.0385×`, exact layers and `T = 28`; diagnostic `R7`: `0.74×`).
- **`si1000_x` (`16` maps):** `15/16` (`family_C`) vs. `10/16` (ACID) graphlike DEMs (`n = 9` both-valid geometric-mean ratio `0.6377×` exact layers / `0.6232×` `T = 28`; diagnostic `R7`: `0.71×`).

---

## 5. Compiler `v2.1`

Source: `src/compiler_v2_1.py`. Two separate evaluations were conducted on different maps and noise levels; their ratios should not be multiplied. `tests/test_v2_1.py` recounts both datasets directly from `results/` independently of `src/r8_summarize.py`.

### 5a. `v2.1` vs. ACID on the 20 `R8` Maps *(Non-Blind)*

**Evaluation status:** Non-blind. `R8` had already been opened for `family_C` and ACID's results were known; `family_C`'s high-noise failures on `r8_16` and `r8_18` motivated the search that led to `v2.1`, though `v2.1` was not developed or tuned on `R8`. Maps, noise models, decoders, seed (`20261126`), and shots match Sections 1–3; ACID and `family_C` counts are reused directly. Data: [`results/v2_1_vs_acid/`](results/v2_1_vs_acid/) (per-map counts for `v2.1` / `family_C` / ACID are in `raw_results.json`; on the two high-failure maps `r8_16` and `r8_18`, failures fell from `10`/`18` to `1`/`2` at `p = 1e-3` and from `267`/`399` to `22`/`91` at `p = 2.5e-3`).

| Track | Noise `p` | Decoder (* primary) | `v2.1` | `family_C` | ACID | ACID / `v2.1` [95% CI] | Per-Map vs. ACID (Lower / Overlap / Higher) | `family_C` / `v2.1` [95% CI] |
|---|---:|---|---:|---:|---:|---|---|---|
| Uniform+idle | `1e-3` | `tesseract_sb` * | `22 / 400,000` | `47` | `142` | `6.45×` `[4.12, 10.11]` | `4 / 16 / 0` | `2.14×` `[1.29, 3.54]` |
| Uniform+idle | `1e-3` | `relay_bp_s5` | `95 / 400,000` | `160` | `354` | `3.73×` `[2.97, 4.67]` | `7 / 13 / 0` | `1.68×` `[1.31, 2.17]` |
| Uniform+idle | `1e-3` | `bposd_r7` | `674 / 400,000` | `988` | `3,759` | `5.58×` `[5.14, 6.05]` | `16 / 4 / 0` | `1.47×` `[1.33, 1.62]` |
| Uniform+idle | `2.5e-3` | `relay_bp_s5` * | `336 / 20,000` | `886` | `1,715` | `5.10×` `[4.55, 5.73]` | `13 / 7 / 0` | `2.64×` `[2.33, 2.99]` |
| Uniform+idle | `2.5e-3` | `bposd_r7` | `1,573 / 20,000` | `2,272` | `5,400` | `3.43×` `[3.26, 3.62]` | `16 / 4 / 0` | `1.44×` `[1.36, 1.54]` |
| `SI1000-Z` | `1e-3` | `tesseract_sb` * | `24 / 400,000` | `33` | `174` | `7.25×` `[4.73, 11.11]` | `5 / 15 / 0` | `1.38×` `[0.81, 2.33]` |
| `SI1000-Z` | `1e-3` | `relay_bp_s5` | `94 / 400,000` | `119` | `920` | `9.79×` `[7.92, 12.10]` | `11 / 9 / 0` | `1.27×` `[0.97, 1.66]` |
| `SI1000-Z` | `1e-3` | `bposd_r7` | `796 / 400,000` | `855` | `6,520` | `8.19×` `[7.61, 8.82]` | `18 / 2 / 0` | `1.07×` `[0.98, 1.18]` |
| `SI1000-X` | `1e-3` | `tesseract_sb` * | `34 / 400,000` | `17` | `158` | `4.65×` `[3.21, 6.73]` | `2 / 18 / 0` | `0.50×` `[0.28, 0.89]` |
| `SI1000-X` | `1e-3` | `relay_bp_s5` | `115 / 400,000` | `86` | `809` | `7.03×` `[5.79, 8.55]` | `9 / 11 / 0` | `0.75×` `[0.57, 0.99]` |
| `SI1000-X` | `1e-3` | `bposd_r7` | `923 / 400,000` | `886` | `5,787` | `6.27×` `[5.85, 6.72]` | `17 / 2 / 1` | `0.96×` `[0.88, 1.05]` |

**Subset breakdown** (`uniform+idle`, `p = 1e-3`, `tesseract_sb`; dead-qubit subset split defined post hoc):

| Subset | `v2.1` | `family_C` | ACID | ACID / `v2.1` [95% CI] |
|---|---:|---:|---:|---|
| All 20 maps | `22` | `47` | `142` | `6.45×` `[4.12, 10.11]` |
| Excluding `r8_16` and `r8_18` (18) | `19` | `19` | `119` | `6.26×` `[3.86, 10.16]` |
| Only `r8_16` and `r8_18` (2) | `3` | `28` | `23` | `7.67×` `[2.30, 25.53]` |
| 6 couplers/qubit (`bb144_hex`, 10) | `17` | `17` | `85` | `5.00×` `[2.97, 8.42]` |
| 5 couplers/qubit (`bb144_deg5`, 10) | `5` | `30` | `57` | `11.40×` `[4.57, 28.44]` |
| 2 or 3 dead qubits (8) | `12` | `39` | `121` | `10.08×` `[5.57, 18.25]` |
| At most 1 dead qubit (12) | `10` | `8` | `21` | `2.10×` `[0.99, 4.46]` |

### 5b. `v2.1` vs. `family_C` on 20 Fresh Maps *(Blind)*

![Blind Comparison: v2.1 vs family_C](figures/v2_1_vs_family_c_blind.png)

Generated after freezing `v2.1`, `family_C`, `qec_lib/`, and pass criteria ([`results/v2_1_vs_family_C/frozen.json`](results/v2_1_vs_family_C/frozen.json)). The archived files retain the certification script's internal split label (`"practice"` / `"practice_v2_1"`, map IDs `prac_00`–`prac_19`) to preserve SHA-256 hashes; all 20 maps were freshly drawn after the freeze (`PROVENANCE.md`). Maps use this repository's coupling graphs (`bb144_gross_demo` and `bb144_deg5_clean`, on which `v2.1` was developed while `family_C` was developed on ACID's layouts), with up to `4` dead qubits and `4` dead couplers at `p = 2.5e-3`. ACID was not part of this comparison.

| Track and Decoder | Subset | `v2.1` | `family_C` | `family_C` / `v2.1` [95% CI] |
|---|---|---:|---:|---|
| Uniform+idle, `osd_cs-7` | All 20 maps | `1,228 / 15,000` | `2,435 / 15,000` | `1.98×` `[1.86, 2.12]` |
| Uniform+idle, `osd_cs-7` | 6 couplers (10) | `571 / 10,000` | `682 / 10,000` | `1.19×` `[1.07, 1.33]` |
| Uniform+idle, `osd_cs-7` | 5 couplers (10) | `657 / 5,000` | `1,753 / 5,000` | `2.67×` `[2.46, 2.89]` |
| Uniform+idle, `Relay-BP` (12 layers) | All 20 maps | `249 / 10,000` | `1,147 / 10,000` | `4.61×` `[4.03, 5.27]` |
| Uniform+idle, `Relay-BP` (12 layers) | 6 couplers (10) | `67 / 5,000` | `75 / 5,000` | `1.12×` `[0.81, 1.55]` |
| Uniform+idle, `Relay-BP` (12 layers) | 5 couplers (10) | `182 / 5,000` | `1,072 / 5,000` | `5.89×` `[5.06, 6.86]` |
| `SI1000-Z`, `osd_cs-7` | All 20 maps | `491 / 5,000` | `603 / 5,000` | `1.23×` `[1.10, 1.37]` |
| `SI1000-Z`, `osd_cs-7` | 6 couplers (10) | `201 / 2,500` | `250 / 2,500` | `1.24×` `[1.04, 1.48]` |
| `SI1000-Z`, `osd_cs-7` | 5 couplers (10) | `290 / 2,500` | `353 / 2,500` | `1.22×` `[1.05, 1.41]` |
| `SI1000-Z`, `osd_cs-7` | 6 couplers, 3–4 dead qubits (5) | `121 / 1,250` | `159 / 1,250` | `1.31×` `[1.05, 1.64]` |
| `SI1000-X`, `osd_cs-7` | All 20 maps | `594 / 5,000` | `651 / 5,000` | `1.10×` `[0.99, 1.22]` |
| `SI1000-X`, `osd_cs-7` | 6 couplers (10) | `275 / 2,500` | `237 / 2,500` | `0.86×` `[0.73, 1.02]` |
| `SI1000-X`, `osd_cs-7` | 5 couplers (10) | `319 / 2,500` | `414 / 2,500` | `1.30×` `[1.13, 1.49]` |
| `SI1000-X`, `osd_cs-7` | 6 couplers, 3–4 dead qubits (5) | `185 / 1,250` | `129 / 1,250` | `0.70×` `[0.56, 0.86]` |

- **Concentration by layout:** Most of the pooled difference is on the 10 five-coupler maps. On the 10 six-coupler maps (`Uniform+idle`, `osd_cs-7`), removing `prac_07` leaves `518` vs. `516` in `9,000` shots.
- **Layer counts on `prac_15` and `prac_18`:** `family_C` required `L = 5` layers/cycle on two five-coupler maps (`25` layers instead of `24`; `15` instead of `12` under Relay-BP).
- **Post-hoc subset:** The 3–4 dead-qubit 6-coupler split (`5` maps) was computed after inspecting per-map counts.

### 5c. Observed Limits of `v2.1`

- **`SI1000-X` failure counts:** `v2.1` recorded higher failures than `family_C` on `R8` `SI1000-X` (`34` vs. `17`) and on the 5 blind 6-coupler maps with `3–4` dead qubits (`185` vs. `129` in `1,250` shots). Cause not investigated; candidate selection in `v2.1` simulates uniform noise only.
- **Uncertified distances:** Exact `tropidist` distances were not computed for `v2.1` (only heuristic upper bounds of `4`–`6` on the Section 5b maps).
- **Code scope:** Tested on the 144-qubit gross code only; Surface codes are not supported.
- **Unused audit fields:** One branch in `v2.1`'s proxy audit checks distance/failure-rate fields that are unpopulated during candidate building, so proxy ranking falls back to layer count, ticks, and DEM-cost estimates before final simulation selection. The effect was not measured.
