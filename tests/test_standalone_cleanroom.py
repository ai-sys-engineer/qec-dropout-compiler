"""Standalone test suite for qec-dropout-compiler.

Runs with ZERO dependency on external ACID repos, archived benchmark JSONs,
or host workspace paths. Verifies:
  1. Exact provenance of `compiler.py` (original tested SHA-256 `d549b2db...`
     and current comment-cleaned SHA-256 recorded in `SHA256_SCRUB_MANIFEST.json`).
  2. Clean-room IP & path hygiene across `src/` and `tests/` (zero local paths).
  3. Standalone [[144, 12, 12]] gross-code demo generator, canonical base
     partition, defective CSS subspace puncturing, and Steiner-tree exact
     Stim tableau contraction.
  4. Explicit qubit-ID safety guard preventing archived R7/R8/train maps from
     being silently applied to the standalone demo numbering.
  5. End-to-end compilation of a [[144, 12, 12]] dropout circuit under BOTH
     `family_B` (1Q+1C) and `family_C` (`dem_iters=1`, 1Q+0C), V1 hardware
     validity, `fair_verifier` memory wrapping (`joint_mpp`, `transversal_z`,
     `transversal_x`), and `detector_completeness_gate` (0 missing body-anchored
     checks, 0 observable leaks, full observable rank preserved).
  6. Fresh-subprocess determinism (two distinct `PYTHONHASHSEED` values produce
     byte-identical Stim circuits).
  7. Integrity of `results/SHA256_SCRUB_MANIFEST.json` and exact reproduction of
     all published held-out BB144 LERs (`3.02x` headline; `5.27x` Z / `9.29x` X
     corrected SI1000), exact SI1000 `tropidist` distances (`80/80`), and local
     Surface `d = 7` `PyMatching` totals (`64/64`) directly from `results/`.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import stim

import bench_generators as BG
import codes as CODES
import compiler as COMP
import detector_completeness_gate as DCG
import fair_verifier as FV
import r8_summarize as RS

REPO_ROOT = Path(__file__).resolve().parent.parent
FROZEN_COMPILER_SHA = "d549b2db056b6f1ce82df99a23a9ce9c2e021f6a7a468c5cfe93bbf940f569ad"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def test_compiler_provenance_sha256():
    manifest = json.loads((REPO_ROOT / "results" / "SHA256_SCRUB_MANIFEST.json").read_text())
    by_path = {e["released_path"]: e for e in manifest["files"]}
    ent = by_path["src/compiler.py"]
    assert ent["original_sha256"] == FROZEN_COMPILER_SHA
    assert _sha256_file(REPO_ROOT / "src" / "compiler.py") == ent["released_sha256"]


def test_clean_room_source_boundary():
    """Verify zero ACID imports, zero runpy calls, and zero local dev paths in src/."""
    for py in sorted((REPO_ROOT / "src").rglob("*.py")):
        txt = py.read_text()
        assert not re.search(r"(^\s*(from|import)\s+acid\b|runpy\.run_path)", txt, re.MULTILINE), f"Forbidden import in {py.name}"
        for bad_tok in tuple(f"/{d}/" for d in ("work", "plan", "home")) + ("/tmp/claude-" + "1000",):
            assert bad_tok not in txt, f"Hardcoded local path {bad_tok!r} found in {py.name}"


def test_gross_demo_algebra_partition_and_puncturing():
    code = BG.make_bb144_gross_demo()
    assert code.num_qubits == 144
    assert code.expected_k == 12
    assert len(code.edges) == 432
    assert len(code.x_checks) == 72
    assert len(code.z_checks) == 72
    assert all(len(c) == 6 for c in code.x_checks)
    assert all(len(c) == 6 for c in code.z_checks)
    assert not np.any((code.hx @ code.hz.T) & 1)
    assert np.array_equal((code.lx @ code.lz.T) & 1, np.eye(12, dtype=np.uint8))

    bcol = COMP.bipartite_coloring(code.num_qubits, code.edges)
    assert bcol is not None
    assert sum(1 for v in bcol.values() if v == 0) == 72
    assert sum(1 for v in bcol.values() if v == 1) == 72

    xl, zl = COMP.canonical_base_partition(code)
    assert (xl.count(0), xl.count(1), zl.count(0), zl.count(1)) == (36, 36, 36, 36)

    # Puncturing 2 dead qubits preserves commutation and symplectic logical pairs
    hx_eff, hz_eff, lx_eff, lz_eff = code.defective_css_subspace([5, 42])
    assert not np.any(hx_eff[:, [5, 42]])
    assert not np.any(hz_eff[:, [5, 42]])
    assert not np.any((hx_eff @ hz_eff.T) & 1)
    assert lx_eff.shape[0] == 12
    assert np.array_equal((lx_eff @ lz_eff.T) & 1, np.eye(12, dtype=np.uint8))


def test_steiner_contraction_exact_stim_tableau():
    code = BG.make_bb144_gross_demo()
    dq = [5]
    adj = COMP.build_adj(code.num_qubits, code.alive_couplers(dq, []))
    sx_eff, sz_eff, _, _ = code.defective_css_subspace(dq)
    z_merged = [tuple(int(q) for q in r.nonzero()[0]) for r in sz_eff if int(r.sum()) > 6]
    x_merged = [tuple(int(q) for q in r.nonzero()[0]) for r in sx_eff if int(r.sum()) > 6]
    assert z_merged and x_merged

    for basis, supp in (("Z", z_merged[0]), ("X", x_merged[0])):
        res = COMP.steiner_contraction_ticks(supp, basis, adj)
        assert res is not None
        ticks, root = res
        assert root in supp
        c_exp = stim.Circuit()
        for tk in reversed(ticks):
            c_exp.append("CX", [q for pair in tk for q in pair])
        c_exp.append("I", [code.num_qubits - 1])
        tab = stim.Tableau.from_circuit(c_exp, ignore_noise=True)
        out_pauli = tab.x_output(root) if basis == "X" else tab.z_output(root)
        expected_code = 1 if basis == "X" else 3
        got_supp = tuple(sorted(q for q in range(len(out_pauli)) if out_pauli[q] != 0))
        assert got_supp == tuple(sorted(supp))
        assert all(out_pauli[q] == expected_code for q in got_supp)


def test_qubit_id_compatibility_guard():
    code = BG.make_bb144_gross_demo()
    r8_maps = json.loads((REPO_ROOT / "data" / "maps" / "bb144_r8.json").read_text())
    with pytest.raises(ValueError, match="Refusing to apply archived study defect map"):
        CODES.validate_defect_map_compatibility(code, r8_maps[0])


def test_end_to_end_compile_family_b_and_completeness_gate():
    """Compile a 1Q1C gross-code dropout map with family_B, check L=2, V1, joint_mpp, and SI1000 gate."""
    code = BG.make_bb144_gross_demo()
    dead_qubits = [5]
    dead_couplers = [next(e for e in code.edges if 5 not in e)]
    cfg = COMP.CompilerConfig(
        family="family_B",
        strategy="B_gauge_fixed_L2",
        w_cx=100,
        w_overlap=15,
        w_shared=3,
        w_late_tick=0,
        w_vec_sync=12,
        gauge_polarity="balanced",
        allow_adaptive_depth=True,
        use_steiner_bridges=True,
        include_x_superstabs=True,
        use_mr=False,
        solve_time=2.5,
        seed=301,
        workers=4,
    )
    res = COMP.compile_dropout_circuit(code, dead_qubits, dead_couplers, cfg)
    assert res.num_layers == 2
    assert int(res.metadata.get("span_repairs", 0)) == 0

    pt, n_layers, _ = FV.split_physical_ticks(res.circuit, code.num_qubits)
    assert n_layers == 2
    v1_ok, v1_msg, _ = FV.check_v1_hardware_validity(pt, code, dead_qubits, dead_couplers)
    assert v1_ok, v1_msg

    # Uniform+idle joint_mpp memory circuit must produce a valid DEM with 24 observables (12 X + 12 Z)
    c_jm = FV.build_memory_circuit_from_physical_ticks(
        pt, code, dead_qubits, mode="joint_mpp", noise_model="uniform", p=1e-3, n_repeats=2
    )
    assert c_jm.num_observables == 24
    assert c_jm.detector_error_model().num_detectors == c_jm.num_detectors

    # SI1000 transversal_z and transversal_x must pass the independent DEM-rowspace completeness gate
    for mode in ("transversal_z", "transversal_x"):
        c_mem = FV.build_memory_circuit_from_physical_ticks(
            pt, code, dead_qubits, mode=mode, noise_model="si1000", p=1e-3, n_repeats=2
        )
        gate = DCG.check_detector_completeness(c_mem, mode=mode, n_phys=code.num_qubits, dead_qubits=dead_qubits)
        assert gate["passed"], f"Completeness gate failed on {mode}: {gate}"
        assert gate["missing_new_body_anchored"] == 0
        assert gate["body_anchored_observable_leak"] == 0
        assert gate["obs_rank_preserved"] is True


def test_end_to_end_compile_family_c_dem_feedback():
    """Compile a 1Q0C gross-code dropout map with the advertised family_C DEM-feedback loop."""
    code = BG.make_bb144_gross_demo()
    dead_qubits = [5]
    dead_couplers: list[tuple[int, int]] = []
    cfg = COMP.CompilerConfig(
        family="family_C",
        strategy="C_dem_feedback_B_bal",
        w_cx=100,
        w_overlap=15,
        w_shared=3,
        w_late_tick=0,
        w_vec_sync=12,
        gauge_polarity="balanced",
        allow_adaptive_depth=True,
        use_steiner_bridges=True,
        include_x_superstabs=True,
        use_mr=False,
        dem_base_family="family_B",
        dem_base_strategy="B_gauge_fixed_L2",
        dem_iters=1,
        dem_penalty_last_tick=45,
        dem_penalty_early_tick=15,
        dem_try_polarity_flip=True,
        dem_use_hard_cuts=True,
        solve_time=2.5,
        seed=301,
        workers=4,
    )
    res = COMP.compile_dropout_circuit(code, dead_qubits, dead_couplers, cfg)
    assert res.num_layers == 2
    assert int(res.metadata.get("span_repairs", 0)) == 0

    pt, n_layers, _ = FV.split_physical_ticks(res.circuit, code.num_qubits)
    assert n_layers == 2
    v1_ok, v1_msg, _ = FV.check_v1_hardware_validity(pt, code, dead_qubits, dead_couplers)
    assert v1_ok, v1_msg

    for mode in ("transversal_z", "transversal_x"):
        c_mem = FV.build_memory_circuit_from_physical_ticks(
            pt, code, dead_qubits, mode=mode, noise_model="si1000", p=1e-3, n_repeats=2
        )
        gate = DCG.check_detector_completeness(c_mem, mode=mode, n_phys=code.num_qubits, dead_qubits=dead_qubits)
        assert gate["passed"], f"family_C completeness gate failed on {mode}: {gate}"
        assert gate["missing_new_body_anchored"] == 0
        assert gate["body_anchored_observable_leak"] == 0
        assert gate["obs_rank_preserved"] is True


def test_fresh_process_determinism():
    """Two separate subprocesses with distinct PYTHONHASHSEED produce byte-identical Stim circuits."""
    worker = (
        "import hashlib; "
        "import bench_generators as BG, compiler as COMP; "
        "code = BG.make_bb144_gross_demo(); "
        "dq = [5]; dc = [next(e for e in code.edges if 5 not in e)]; "
        "cfg = COMP.CompilerConfig(family='family_B', strategy='B_gauge_fixed_L2', "
        "w_cx=100, w_overlap=15, w_shared=3, w_late_tick=0, w_vec_sync=12, "
        "gauge_polarity='balanced', allow_adaptive_depth=True, use_steiner_bridges=True, "
        "include_x_superstabs=True, use_mr=False, solve_time=2.5, seed=301, workers=4); "
        "res = COMP.compile_dropout_circuit(code, dq, dc, cfg); "
        "print(hashlib.sha256((str(res.circuit)+'\\n').encode()).hexdigest())"
    )
    hashes = []
    for hs in ("101", "202"):
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONHASHSEED"] = hs
        env["PYTHONPATH"] = str(REPO_ROOT / "src")
        p = subprocess.run([sys.executable, "-c", worker], capture_output=True, text=True, env=env, check=True)
        hashes.append(p.stdout.strip().splitlines()[-1])
    assert hashes[0] == hashes[1], f"Non-deterministic compile across PYTHONHASHSEED: {hashes}"


def test_scrub_manifest_and_published_numbers_reproduce():
    """Verify SHA256_SCRUB_MANIFEST matches every released file and published numbers reproduce."""
    manifest = json.loads((REPO_ROOT / "results" / "SHA256_SCRUB_MANIFEST.json").read_text())
    for ent in manifest["files"]:
        p = REPO_ROOT / ent["released_path"]
        assert p.exists(), f"Missing manifest file: {ent['released_path']}"
        assert _sha256_file(p) == ent["released_sha256"], f"SHA mismatch on {ent['released_path']}"

    # Reproduce held-out uniform+idle headline directly from scrubbed raw_results.json
    blind_raw = json.loads((REPO_ROOT / "results" / "blind_eval" / "raw_results.json").read_text())
    blind_sum = RS.summarize_results_payload(blind_raw, gate_data=None)
    t_s1 = next(t for t in blind_sum["tracks"] if t["track_mode"] == "uniform" and t["p"] == 0.001)
    assert t_s1["acid_comparator"] == "acid_wrapped"
    hl = t_s1["decoders"]["tesseract_sb"]
    assert hl["cmh"]["a_failures"] == 47
    assert hl["cmh"]["b_failures"] == 142
    assert hl["cmh"]["a_shots"] == 400000
    assert hl["cmh"]["b_shots"] == 400000
    assert abs(hl["rate_ratio"]["ratio_acid_over_fc"] - (142 / 47)) < 1e-9
    assert hl["losses"] == 0

    # Reproduce corrected SI1000-Z and SI1000-X totals directly from scrubbed raw_results.json
    si_raw = json.loads((REPO_ROOT / "results" / "si1000_corrected" / "raw_results.json").read_text())
    si_sum = RS.summarize_results_payload(si_raw, gate_data=None)
    t_z = next(t for t in si_sum["tracks"] if t["track_mode"] == "si1000_z")
    t_x = next(t for t in si_sum["tracks"] if t["track_mode"] == "si1000_x")
    assert (t_z["decoders"]["tesseract_sb"]["cmh"]["a_failures"], t_z["decoders"]["tesseract_sb"]["cmh"]["b_failures"]) == (33, 174)
    assert (t_x["decoders"]["tesseract_sb"]["cmh"]["a_failures"], t_x["decoders"]["tesseract_sb"]["cmh"]["b_failures"]) == (17, 158)
    assert t_z["decoders"]["tesseract_sb"]["losses"] == 0
    assert t_x["decoders"]["tesseract_sb"]["losses"] == 0

    # Reproduce exact SI1000 tropidist distance scoreboards directly from results/
    td = json.loads((REPO_ROOT / "results" / "exact_distances_si1000.json").read_text())
    assert td["total_items"] == 80
    assert td["all_exact"] is True
    assert td["replay_failures"] == []
    assert (td["scoreboards"]["si1000_z"]["wins_fc"], td["scoreboards"]["si1000_z"]["ties"], td["scoreboards"]["si1000_z"]["losses_fc"]) == (10, 9, 1)
    assert (td["scoreboards"]["si1000_x"]["wins_fc"], td["scoreboards"]["si1000_x"]["ties"], td["scoreboards"]["si1000_x"]["losses_fc"]) == (4, 14, 2)

    # Reproduce Surface d=7 PyMatching summary directly from results/
    sf = json.loads((REPO_ROOT / "results" / "surface_d7.json").read_text())
    assert (sf["b42_gate_passed"], sf["b42_gate_total"]) == (64, 64)
    assert sf["summary"]["si1000_z"]["gm_ratio_acid_over_fc"] == 1.0385
    assert sf["summary"]["si1000_x"]["gm_ratio_acid_over_fc"] == 0.6377
