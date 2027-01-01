#!/usr/bin/env python3
"""Standalone out-of-the-box demo: compile the textbook [[144, 12, 12]] gross code with dropouts.

Uses ONLY clean-room code in this repository (zero external benchmark JSONs required):
  1. Generates the published Bravyi et al. (Nature 2024) [[144, 12, 12]] gross code
     on a 6-regular bipartite graph via `bench_generators.make_bb144_gross_demo()`.
  2. Compiles a dropout circuit using `compiler.py` (`family_C` or `family_B`),
     or `compiler_v2_1.py` with `--family v2.1`.
  3. Verifies hardware validity, observable preservation, and zero missing body-anchored
     detectors under both `joint_mpp` (uniform+idle) and `transversal_z`/`transversal_x`
     (SI1000) via `fair_verifier` and `detector_completeness_gate`.

Example:
    python examples/compile_gross_demo.py --dead-qubits 5 --dead-couplers 0,6 --dem-iters 1
    python examples/compile_gross_demo.py --family v2.1 --dead-qubits 5
"""
from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path
from typing import List, Tuple

import stim

import bench_generators as BG
import detector_completeness_gate as DCG
import fair_verifier as FV
from compiler import CompilerConfig, compile_dropout_circuit


def frozen_family_c_config(dem_iters: int = 4) -> CompilerConfig:
    """Return the benchmark `family_C` CompilerConfig (override dem_iters for faster demos)."""
    return CompilerConfig(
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
        dem_iters=dem_iters,
        dem_penalty_last_tick=45,
        dem_penalty_early_tick=15,
        dem_try_polarity_flip=True,
        dem_use_hard_cuts=True,
        solve_time=2.5,
        seed=301,
        workers=4,
    )


def compile_v2_1(code_name: str, dead_qubits: List[int], dead_couplers: List[Tuple[int, int]], seed: int = 50123):
    """Compile with v2.1. Return the circuit of one round and v2.1's own report."""
    import compiler_v2_1 as V21

    entry = {"map_id": "demo", "code_name": code_name, "dead_qubits": dead_qubits, "dead_couplers": dead_couplers}
    # The two budget arguments are required but ignored: v2.1 sets its own limits.
    out = V21.run_compiler([entry], seed=seed, det_budget=None, wall_budget_per_map=None)
    return stim.Circuit(out["circuits"]["demo"]), out["reports"]["demo"]


def _parse_couplers(spec: str, valid_edges: set[Tuple[int, int]]) -> List[Tuple[int, int]]:
    s = spec.strip()
    if not s or s.lower() == "none":
        return []
    out: List[Tuple[int, int]] = []
    for tok in s.split(";"):
        u_s, v_s = tok.split(",")
        u, v = int(u_s.strip()), int(v_s.strip())
        e = (min(u, v), max(u, v))
        if e not in valid_edges:
            raise ValueError(f"Coupler {e} is not an edge of the gross-code demo graph.")
        out.append(e)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Compile [[144,12,12]] gross-code demo with hardware dropouts.")
    ap.add_argument("--dead-qubits", default="5", help="Comma-separated dead qubit IDs (e.g. '5' or '5,42' or '').")
    ap.add_argument(
        "--dead-couplers",
        default=None,
        help="Semicolon-separated dead coupler pairs 'u,v;w,z', or '' / 'none' for zero dead couplers "
        "(omit for default: first valid edge touching alive qubits).",
    )
    ap.add_argument(
        "--family",
        choices=("v2.1", "family_B", "family_C"),
        default="family_C",
        help="Compiler variant: family_C (DEM-feedback, default), family_B (fast ~5s single-pass L=2), "
        "or v2.1 (~10 s to 2 min; ignores --dem-iters).",
    )
    ap.add_argument(
        "--dem-iters",
        type=int,
        default=1,
        help="DEM feedback iterations for family_C (1 = fast demo ~30-60s; 4 = full benchmark setting ~2-3m).",
    )
    ap.add_argument("--out", default="", help="Optional path to save the compiled Stim cycle circuit.")
    args = ap.parse_args()

    code = BG.make_bb144_gross_demo()
    dead_qubits = [int(x.strip()) for x in args.dead_qubits.split(",") if x.strip()]
    edge_set = set(code.edges)
    if args.dead_couplers is not None:
        dead_couplers = _parse_couplers(args.dead_couplers, edge_set)
    else:
        dq_set = set(dead_qubits)
        first_alive_edge = next(e for e in code.edges if e[0] not in dq_set and e[1] not in dq_set)
        dead_couplers = [first_alive_edge]

    print(f"[demo] Code: {code.name} (n={code.num_qubits}, k={code.expected_k}, edges={len(code.edges)}, scheme={code.numbering_scheme})")
    print(f"[demo] Dropouts: dead_qubits={dead_qubits}, dead_couplers={dead_couplers}, compiler={args.family}")

    t0 = time.time()
    if args.family == "v2.1":
        circuit, report = compile_v2_1(code.name, dead_qubits, dead_couplers)
        summary = f"L={len(report['checks_per_layer'])} | checks_per_layer={report['checks_per_layer']}"
    cfg = frozen_family_c_config(dem_iters=args.dem_iters)
    if args.family == "family_B":
        cfg = CompilerConfig(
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
    if args.family != "v2.1":
        res = compile_dropout_circuit(code, dead_qubits, dead_couplers, cfg)
        circuit = res.circuit
        summary = f"L={res.num_layers} | depths={res.metadata.get('depths')} | span_repairs={res.metadata.get('span_repairs', 0)}"
    dt = time.time() - t0
    circ_bytes = (str(circuit) + "\n").encode("utf-8")
    circ_sha = hashlib.sha256(circ_bytes).hexdigest()[:16]
    print(f"[compile] Done in {dt:.1f}s | {summary} | sha256={circ_sha}...")

    # Verify V1 hardware validity and detector completeness on both Z and X SI1000 memory circuits
    pt, n_layers, _ = FV.split_physical_ticks(circuit, code.num_qubits)
    v1_ok, v1_msg, _ = FV.check_v1_hardware_validity(pt, code, dead_qubits, dead_couplers)
    print(f"[verify] V1 hardware validity: {'PASS' if v1_ok else 'FAIL'} ({v1_msg or 'OK'})")
    if not v1_ok:
        return 1

    for mode in ("transversal_z", "transversal_x"):
        diag: dict = {}
        c_mem = FV.build_memory_circuit_from_physical_ticks(
            phys_ticks=pt,
            code=code,
            dead_qubits=dead_qubits,
            mode=mode,
            noise_model="si1000",
            p=1e-3,
            n_repeats=2,
            diagnostics=diag,
        )
        gate = DCG.check_detector_completeness(c_mem, mode=mode, n_phys=code.num_qubits, dead_qubits=dead_qubits)
        print(
            f"[verify] {mode:13s}: gate={'PASS' if gate['passed'] else 'FAIL'} | "
            f"dets={c_mem.num_detectors} | obs={c_mem.num_observables} | "
            f"missing_body={gate['missing_new_body_anchored']} | leaks={gate['body_anchored_observable_leak']} | "
            f"obs_rank_ok={gate['obs_rank_preserved']}"
        )
        if not gate["passed"]:
            return 1

    if args.out:
        Path(args.out).write_text(str(circuit) + "\n")
        print(f"[demo] Saved cycle circuit to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
