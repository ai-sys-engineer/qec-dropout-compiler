"""Picklable, deterministic 2-worker BP+OSD LER and coset-distance evaluators.

Lives in `qec_lib` (a proper importable package) so `ProcessPoolExecutor` can
pickle worker functions cleanly whether `evaluate.py` runs as `__main__` or via
`importlib.util.spec_from_file_location`.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import stim
from ldpc import BpOsdDecoder
from scipy.sparse import vstack as sp_vstack

from .fair_verifier import dem_to_matrices, pl_to_eps_layer, split_dem_css_channels


def _decode_chunk(args):
    dets_chunk, obs_chunk, ch_specs, bp_kwargs = args
    n = dets_chunk.shape[0]
    failed = np.zeros(n, dtype=bool)
    for det_idx, obs_idx, H_ch, L_ch, pr_ch in ch_specs:
        dec = BpOsdDecoder(H_ch, error_channel=list(pr_ch), **bp_kwargs)
        sub_d = dets_chunk[:, det_idx]
        sub_o = obs_chunk[:, obs_idx]
        active = ~failed
        has_syn = np.any(sub_d, axis=1)
        zero_mask = (~has_syn) & active
        if np.any(zero_mask):
            failed[zero_mask] |= np.any(sub_o[zero_mask], axis=1)
        for idx in np.flatnonzero(has_syn & active):
            corr = dec.decode(sub_d[idx].astype(np.uint8))
            if np.any(((L_ch @ corr) & 1) != sub_o[idx]):
                failed[idx] = True
    return failed


def _coset_chunk(args):
    Hc, Lc, obs_indices, n_trials, osd_method, osd_order, seed_base = args
    n_det, n_err = Hc.shape
    syn = np.zeros(n_det + 1, dtype=np.uint8)
    syn[-1] = 1
    best_w = n_err + 1
    for j in obs_indices:
        rng = np.random.default_rng(int(seed_base) + 997 * int(j))
        H_aug = sp_vstack([Hc, Lc[j : j + 1]], format="csc")
        for t in range(n_trials):
            pr = rng.uniform(0.01, 0.05, size=n_err) if t > 0 else np.full(n_err, 0.02)
            dec = BpOsdDecoder(
                H_aug,
                error_channel=list(pr),
                bp_method="minimum_sum",
                max_iter=20,
                schedule="parallel",
                osd_method=osd_method,
                osd_order=osd_order,
            )
            e = dec.decode(syn)
            if not np.any((Hc @ e) & 1) and ((Lc[j] @ e) & 1)[0]:
                w = int(np.sum(e))
                if 0 < w < best_w:
                    best_w = w
    return best_w if best_w <= n_err else 0


def measure_bposd_ler(
    noisy_circ: stim.Circuit,
    code,
    dead_qubits: Sequence[int],
    mode: str,
    total_layers: int,
    shots: int,
    seed: int,
    osd_method: str = "osd0",
    osd_order: int = 0,
    max_iter: int = 20,
    workers: int = 2,
) -> Dict[str, Any]:
    """Deterministic BP+OSD LER on `noisy_circ`, returning Jeffreys-smoothed per-layer `eps_layer`."""
    dem = noisy_circ.detector_error_model(decompose_errors=False)
    if mode in ("transversal_z", "transversal_x"):
        H_s, L_s, pr_s = dem_to_matrices(dem)
        ch_specs = [
            (list(range(dem.num_detectors)), list(range(dem.num_observables)), H_s, L_s, pr_s)
        ]
    else:
        chs = split_dem_css_channels(
            noisy_circ, dem, code.num_qubits, code.alive_qubits(dead_qubits)
        )
        ch_specs = [(di, oi, Hc, Lc, prc) for _cn, di, oi, Hc, Lc, prc in chs]

    bp_kwargs = dict(
        bp_method="minimum_sum",
        ms_scaling_factor=0.625,
        max_iter=int(max_iter),
        schedule="serial" if osd_order >= 4 else "parallel",
        osd_method=osd_method,
        osd_order=int(osd_order),
    )
    sampler = noisy_circ.compile_detector_sampler(seed=int(seed))
    dets, obs = sampler.sample(int(shots), separate_observables=True)

    use_w = max(1, min(int(workers), 4))
    if use_w == 1 or shots < 40:
        failed = _decode_chunk((dets, obs, ch_specs, bp_kwargs))
    else:
        splits = [s for s in np.array_split(np.arange(shots), use_w) if len(s) > 0]
        tasks = [(dets[sp], obs[sp], ch_specs, bp_kwargs) for sp in splits]
        with ProcessPoolExecutor(max_workers=use_w) as pool:
            parts = list(pool.map(_decode_chunk, tasks))
        failed = np.concatenate(parts)

    n_err = int(np.sum(failed))
    p_raw = n_err / float(shots)
    p_smooth = (n_err + 0.5) / (float(shots) + 1.0)
    eps_raw = pl_to_eps_layer(p_raw, total_layers)
    eps_smooth = pl_to_eps_layer(p_smooth, total_layers)
    return {
        "shots": int(shots),
        "errors": n_err,
        "eps_raw": float(eps_raw),
        "eps_smooth": float(eps_smooth),
        "neg_log10_eps": float(-math.log10(max(eps_smooth, 1e-12))),
    }


def measure_coset_distance(
    noisy_circ: stim.Circuit,
    code,
    dead_qubits: Sequence[int],
    mode: str,
    seed: int,
    n_trials: int,
    osd_method: str,
    osd_order: int,
    workers: int = 2,
) -> int:
    """Deterministic split-channel coset BP+OSD distance upper bound on a fixed-layer circuit."""
    dem = noisy_circ.detector_error_model(decompose_errors=False)
    if mode in ("transversal_z", "transversal_x"):
        H_s, L_s, pr_s = dem_to_matrices(dem)
        channels = [("SINGLE", [], [], H_s, L_s, pr_s)]
    else:
        channels = split_dem_css_channels(
            noisy_circ, dem, code.num_qubits, code.alive_qubits(dead_qubits)
        )

    use_w = max(1, min(int(workers), 4))
    tasks = []
    for c_idx, (_cname, _di, _oi, Hc, Lc, _prc) in enumerate(channels):
        n_obs = Lc.shape[0]
        splits = [list(s) for s in np.array_split(np.arange(n_obs), use_w) if len(s) > 0]
        for s_idx, obs_sub in enumerate(splits):
            tasks.append(
                (Hc, Lc, obs_sub, int(n_trials), osd_method, int(osd_order), int(seed) + 10000 * c_idx)
            )

    if use_w > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=use_w) as pool:
            vals = list(pool.map(_coset_chunk, tasks))
    else:
        vals = [_coset_chunk(t) for t in tasks]

    best_d = 10**9
    for w in vals:
        if 0 < w < best_d:
            best_d = w
    return best_d if best_d < 10**9 else 0


def evaluate_one_map_core(
    circ_str: str,
    entry: Dict[str, Any],
    seed: int,
    hidden: bool,
    cfg: Dict[str, Any],
    workers: int = 1,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Picklable single-map verification + scoring kernel (V1, V1b, V2, completeness gate, V3, V4).

    Runs inside `evaluate_split`'s 2-worker map pool with `workers=1` per map so
    verification and scoring share full 2-CPU parallelism with zero pool-spawn churn.
    """
    import time
    from .bench_generators import get_cleanroom_code
    from .body_completeness import check_body_stabilizer_completeness
    from .detector_completeness_gate import check_detector_completeness
    from .fair_verifier import (
        build_memory_circuit_from_physical_ticks,
        check_v1_hardware_validity,
        split_physical_ticks,
    )

    t0 = time.perf_counter()
    map_id = str(entry["map_id"])
    code = get_cleanroom_code(str(entry["code_name"]))
    dead_q = [int(q) for q in entry["dead_qubits"]]
    dead_c = [[int(u), int(v)] for u, v in entry["dead_couplers"]]
    k_eff = int(entry.get("expected_k", code.expected_k))

    # 1. Parse Stim circuit
    try:
        circ = stim.Circuit(circ_str)
    except Exception as exc:
        return None, f"{map_id}: invalid stim.Circuit syntax: {exc}"

    phys_ticks, n_layers, _cx_ticks = split_physical_ticks(circ, code.num_qubits)
    if n_layers < int(cfg["MIN_LAYERS"]) or n_layers > int(cfg["MAX_LAYERS"]):
        return (
            None,
            f"{map_id}: n_layers={n_layers} outside [{cfg['MIN_LAYERS']}, {cfg['MAX_LAYERS']}]",
        )

    # 2. V1 exact hardware validity
    ok_v1, err_v1, total_2q = check_v1_hardware_validity(phys_ticks, code, dead_q, dead_c)
    if not ok_v1:
        return None, f"{map_id}: {err_v1}"

    # 3. V1b exact bare-body stabilizer-measurement completeness
    body_res = check_body_stabilizer_completeness(circ, code, dead_q)
    if not body_res["passed"]:
        return None, f"{map_id}: {body_res['reason']}"

    # 4. V2 determinism + wrapper detector-completeness gate on fixed T_DIST window
    noise_p = float(cfg["NOISE_P"])
    r_dist = max(1, math.ceil(int(cfg["T_DIST"]) / n_layers))
    modes_check = (
        ("joint_mpp", "uniform"),
        ("transversal_z", "si1000"),
        ("transversal_x", "si1000"),
    )
    wrapped_dist: Dict[str, stim.Circuit] = {}
    for mode, nm in modes_check:
        try:
            c_mem = build_memory_circuit_from_physical_ticks(
                phys_ticks=phys_ticks,
                code=code,
                dead_qubits=dead_q,
                mode=mode,
                noise_model=nm,
                p=noise_p,
                n_repeats=r_dist,
            )
            dem = c_mem.detector_error_model(decompose_errors=False)
        except Exception as exc:
            return None, f"{map_id}: V2 {mode} failed: {exc}"

        exp_obs = 2 * k_eff if mode == "joint_mpp" else k_eff
        if dem.num_observables != exp_obs:
            return (
                None,
                f"{map_id}: V2 {mode} num_observables={dem.num_observables} != expected {exp_obs}",
            )
        wrapped_dist[mode] = c_mem

        if mode in ("transversal_z", "transversal_x") or hidden:
            b42 = check_detector_completeness(
                c_mem, mode=mode, n_phys=code.num_qubits, dead_qubits=dead_q
            )
            if not b42["passed"]:
                return (
                    None,
                    f"{map_id}: detector completeness gate {mode} failed (miss_body={b42['missing_new_body_anchored']}, "
                    f"miss_tot={b42['missing_new_total']}, leak_body={b42['body_anchored_observable_leak']}, "
                    f"obs_ok={b42['obs_rank_preserved']})",
                )

    # 5. V3 fixed-window distance check
    if not hidden:
        d_joint = measure_coset_distance(
            wrapped_dist["joint_mpp"],
            code,
            dead_q,
            "joint_mpp",
            seed,
            n_trials=2,
            osd_method="osd0",
            osd_order=0,
            workers=workers,
        )
        d_val = d_joint
        d_tracks = {"joint_mpp": d_joint}
    else:
        d_tracks = {}
        for m_idx, mode in enumerate(("joint_mpp", "transversal_z", "transversal_x")):
            d_tracks[mode] = measure_coset_distance(
                wrapped_dist[mode],
                code,
                dead_q,
                mode,
                seed + 313 * m_idx,
                n_trials=1,
                osd_method="osd_cs",
                osd_order=2,
                workers=workers,
            )
        d_val = min(d_tracks.values())

    if d_val < int(cfg["D_MIN_FLOOR"]):
        return None, f"{map_id}: V3 distance {d_val} < floor {cfg['D_MIN_FLOOR']} ({d_tracks})"

    # 6. V4 fixed-window p=2.5e-3 BP+OSD LER
    r_ler = max(1, math.ceil(int(cfg["T_LER"]) / n_layers))
    total_ler_layers = r_ler * n_layers
    c_ler_j = build_memory_circuit_from_physical_ticks(
        phys_ticks=phys_ticks,
        code=code,
        dead_qubits=dead_q,
        mode="joint_mpp",
        noise_model="uniform",
        p=noise_p,
        n_repeats=r_ler,
    )
    shots = int(cfg["HIDDEN_LER_SHOTS"] if hidden else cfg["PUBLIC_LER_SHOTS"])
    ler_j = measure_bposd_ler(
        c_ler_j, code, dead_q, "joint_mpp", total_ler_layers, shots=shots, seed=seed + 7, workers=workers
    )

    if not hidden:
        eff_neg_log10 = ler_j["neg_log10_eps"]
        ler_detail = {"joint_mpp": ler_j}
    else:
        c_ler_z = build_memory_circuit_from_physical_ticks(
            phys_ticks=phys_ticks,
            code=code,
            dead_qubits=dead_q,
            mode="transversal_z",
            noise_model="si1000",
            p=noise_p,
            n_repeats=r_ler,
        )
        c_ler_x = build_memory_circuit_from_physical_ticks(
            phys_ticks=phys_ticks,
            code=code,
            dead_qubits=dead_q,
            mode="transversal_x",
            noise_model="si1000",
            p=noise_p,
            n_repeats=r_ler,
        )
        half_shots = max(150, shots // 2)
        ler_z = measure_bposd_ler(
            c_ler_z, code, dead_q, "transversal_z", total_ler_layers, shots=half_shots, seed=seed + 19, workers=workers
        )
        ler_x = measure_bposd_ler(
            c_ler_x, code, dead_q, "transversal_x", total_ler_layers, shots=half_shots, seed=seed + 29, workers=workers
        )
        si_neg_log10 = 0.5 * (ler_z["neg_log10_eps"] + ler_x["neg_log10_eps"])
        eff_neg_log10 = 0.5 * (ler_j["neg_log10_eps"] + si_neg_log10)
        ler_detail = {"joint_mpp": ler_j, "si1000_z": ler_z, "si1000_x": ler_x}

    ticks_per_layer = round(len(phys_ticks) / float(n_layers), 4)
    sc = (
        float(cfg["W_LER"]) * float(eff_neg_log10)
        + float(cfg["W_D"]) * float(min(int(d_val), int(cfg["D_CAP"])))
        - float(cfg["W_L"]) * float(n_layers)
        - float(cfg["W_TPL"]) * float(ticks_per_layer)
    )
    rec = {
        "map_id": map_id,
        "code_name": code.name,
        "regime": entry.get("regime", ""),
        "L": int(n_layers),
        "ticks_round": int(len(phys_ticks)),
        "ticks_per_layer": ticks_per_layer,
        "cx_gates_round": int(total_2q),
        "d": int(d_val),
        "d_tracks": d_tracks,
        "eff_neg_log10_eps": round(eff_neg_log10, 4),
        "eps_joint": round(ler_j["eps_smooth"], 6),
        "errs_joint": f"{ler_j['errors']}/{ler_j['shots']}",
        "ler_detail": ler_detail,
        "score": round(sc, 4),
        "verify_seconds": round(time.perf_counter() - t0, 2),
    }
    return rec, None


def _eval_map_pool_task(args):
    circ_str, entry, seed, hidden, cfg = args
    return str(entry["map_id"]), evaluate_one_map_core(circ_str, entry, seed, hidden, cfg, workers=1)
