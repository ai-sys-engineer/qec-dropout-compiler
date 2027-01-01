"""Independent DEM-rowspace & Stim-flow detector completeness gate.

Clean-room module: ZERO baseline imports or OR-Tools dependencies.
Operates strictly on standard `stim.Circuit` objects and `numpy`.

For any wrapped or native Stim memory circuit, extracts the exact space of
deterministic measurement parities via `stim.Circuit.flow_generators()` and
classifies every undeclared candidate against the **actual noisy DEM rowspace**
`(H_orig, L_orig)` using an aligned probe DEM (so error-mechanism columns are
identically aligned across original detectors, observables, and candidates):
  - `redundant`:        in `span(H_orig)` (adds zero new error information, e.g.
                        noiseless MPP-only parity or duplicate detector).
  - `observable_leak`:  not in `span(H_orig)`, but in `span(H_orig + L_orig)`
                        (reveals a logical observable to the decoder).
  - `new`:              outside `span(H_orig + L_orig)` (genuinely new error
                        information not captured by declared detectors/observables).

For single-basis transversal memory circuits (`transversal_z` / `transversal_x`),
same-basis deterministic parities are further split into:
  - `body_anchored`:    valid flow `1 -> 1 ^ P` even after stripping the initial
                        `R`/`RX` preparation (i.e. holds for *every* input quantum
                        state, including all logical and unmeasured gauge states).
                        Every measured/reset stabilizer or gauge check closed at
                        the final readout belongs here. Hard gate: `0` missing.
  - `init_anchored`:    deterministic only because `R`/`RX` initialized all qubits
                        to `|0>`/`|+>` (e.g. an unmeasured gauge qubit preserved
                        untouched from `t=0` to `t=T`, or a physically disconnected
                        qubit with zero touching gates). Reported explicitly so it
                        is never hidden or confused with a dropped check.

Also runs an explicit soundness check against logical-observable leakage:
  - `obs_rank_preserved`: `rank([H_orig; L_orig]) == rank(H_orig) + num_observables`
    (no linear combination of declared detectors equals any nontrivial observable).
  - Together with `missing_new_body_anchored == 0` and `body_anchored_observable_leak == 0`,
    this catches both direct `L` leaks and `g ^ L` leaks for any `body_anchored`
    parity `g`. Scope boundary: it does **not** catch `u ^ L` or `s_0 ^ L` leaks
    where a detector XORs `L` with an `init_anchored` check (e.g. an unmeasured
    gauge qubit `u` or a round-1 `t=0`-anchored stabilizer `s_0`), nor arbitrary
    `g ^ L` replacements in `joint_mpp`/`native`. In `fair_verifier.py`, such
    leaks are ruled out because the patch only appends `init_dep == 0`
    (`body_anchored`) checks.
  - `declared_all_deterministic`: building the probe DEM succeeds cleanly.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import stim

MEAS_Z = {"M", "MZ", "MR", "MRZ"}
MEAS_X = {"MX", "MRX"}
MEAS_Y = {"MY", "MRY"}
MEAS_ALL = MEAS_Z | MEAS_X | MEAS_Y | {"MPP"}
META_OPS = {"QUBIT_COORDS", "SHIFT_COORDS", "TICK", "DETECTOR", "OBSERVABLE_INCLUDE"}
NOISE_OPS = {
    "DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR", "Y_ERROR", "Z_ERROR",
    "PAULI_CHANNEL_1", "PAULI_CHANNEL_2", "E", "CORRELATED_ERROR", "ELSE_CORRELATED_ERROR",
}


def _gf2_basis(rows: Sequence[int]) -> Dict[int, int]:
    piv: Dict[int, int] = {}
    for r in rows:
        x = int(r)
        while x:
            b = x.bit_length() - 1
            p = piv.get(b)
            if p is None:
                piv[b] = x
                break
            x ^= p
    return piv


def _gf2_in_span(piv: Dict[int, int], r: int) -> bool:
    x = int(r)
    while x:
        b = x.bit_length() - 1
        p = piv.get(b)
        if p is None:
            return False
        x ^= p
    return True


def _gf2_add(piv: Dict[int, int], r: int) -> bool:
    x = int(r)
    while x:
        b = x.bit_length() - 1
        p = piv.get(b)
        if p is None:
            piv[b] = x
            return True
        x ^= p
    return False


def _gf2_nullspace_masks(rows: Sequence[int]) -> List[int]:
    """Return a basis of the left nullspace `{c : XOR_{i in c} rows[i] == 0}` as int bitmasks."""
    piv: Dict[int, Tuple[int, int]] = {}
    null: List[int] = []
    for i, r in enumerate(rows):
        x = int(r)
        comb = 1 << i
        while x:
            b = x.bit_length() - 1
            p = piv.get(b)
            if p is None:
                piv[b] = (x, comb)
                break
            x ^= p[0]
            comb ^= p[1]
        else:
            null.append(comb)
    return null


def _combine_rows(rows: Sequence[int], comb: int) -> int:
    out = 0
    c = int(comb)
    while c:
        lsb = c & -c
        out ^= rows[lsb.bit_length() - 1]
        c ^= lsb
    return out


def _mask_to_indices(mask: int) -> List[int]:
    out: List[int] = []
    m = int(mask)
    while m:
        lsb = m & -m
        out.append(lsb.bit_length() - 1)
        m ^= lsb
    return out


def _extract_detectors_observables_and_ops(
    circ: stim.Circuit,
) -> Tuple[List[int], Dict[int, int], List[str], stim.Circuit]:
    """Parse flat circuit into (det_masks, obs_masks_by_id, meas_ops, clean_body_without_dets_obs)."""
    mc = 0
    det_masks: List[int] = []
    obs_masks: Dict[int, int] = {}
    meas_ops: List[str] = []
    clean = stim.Circuit()
    for inst in circ.flattened():
        if inst.name == "DETECTOR":
            v = 0
            for t in inst.targets_copy():
                if t.is_measurement_record_target:
                    v ^= 1 << (mc + t.value)
            det_masks.append(v)
        elif inst.name == "OBSERVABLE_INCLUDE":
            args = inst.gate_args_copy()
            oid = int(args[0]) if args else 0
            v = obs_masks.get(oid, 0)
            for t in inst.targets_copy():
                if t.is_measurement_record_target:
                    v ^= 1 << (mc + t.value)
            obs_masks[oid] = v
        else:
            k = inst.num_measurements
            if k > 0:
                meas_ops.extend([inst.name] * k)
                mc += k
            clean.append(inst)
    return det_masks, obs_masks, meas_ops, clean


def _guaranteed_parities(
    noiseless_circ: stim.Circuit,
    prepend_reset_qubits: Optional[Sequence[int]] = None,
) -> List[int]:
    """Return all nonzero `1 -> 1 ^ P` measurement-parity bitmasks from `flow_generators()`."""
    if prepend_reset_qubits:
        c = stim.Circuit()
        c.append("R", list(prepend_reset_qubits))
        c += noiseless_circ
    else:
        c = noiseless_circ
    out: List[int] = []
    for f in c.flow_generators():
        if f.input_copy().weight == 0 and f.output_copy().weight == 0:
            v = 0
            for mi in f.measurements_copy():
                v ^= 1 << int(mi)
            if v:
                out.append(v)
    return out


def _restrict_to_allowed_meas(parities: Sequence[int], forbidden_mask: int) -> List[int]:
    """Return a basis of `{P in span(parities) : P & forbidden_mask == 0}`."""
    if not parities:
        return []
    if forbidden_mask == 0:
        return list(parities)
    ns = _gf2_nullspace_masks([p & forbidden_mask for p in parities])
    out: List[int] = []
    for cm in ns:
        v = _combine_rows(parities, cm)
        if v:
            out.append(v)
    return out


def _undeclared_basis(base_masks: Sequence[int], cand_masks: Sequence[int]) -> List[int]:
    """Return an independent subset of `cand_masks` extending `span(base_masks)`."""
    piv = _gf2_basis(base_masks)
    extra: List[int] = []
    for r in cand_masks:
        if _gf2_add(piv, r):
            extra.append(r)
    return extra


def _strip_initial_prep(noiseless_circ: stim.Circuit, init_ops: Set[str]) -> Tuple[stim.Circuit, bool]:
    """Strip leading `t=0` matching transversal reset instruction(s) before body ops/TICK."""
    out = stim.Circuit()
    stripped = False
    seen_body = False
    for inst in noiseless_circ.flattened():
        if not seen_body:
            if inst.name in META_OPS:
                if stripped and inst.name == "TICK":
                    seen_body = True
                out.append(inst)
                continue
            if inst.name in init_ops:
                stripped = True
                continue
            seen_body = True
        out.append(inst)
    return out, stripped


def _classify_against_dem_rowspace(
    noisy_clean: stim.Circuit,
    det_masks: Sequence[int],
    obs_masks_sorted: Sequence[int],
    cand_masks: Sequence[int],
    cand_labels: Sequence[str],
) -> Dict[str, Any]:
    """Classify each candidate parity against `(H_orig, L_orig)` in an aligned probe DEM."""
    nm = noisy_clean.num_measurements
    n_det = len(det_masks)
    n_obs = len(obs_masks_sorted)
    n_cand = len(cand_masks)

    probe = noisy_clean.copy()
    for dm in det_masks:
        probe.append("DETECTOR", [stim.target_rec(i - nm) for i in _mask_to_indices(dm)])
    for cm in cand_masks:
        probe.append("DETECTOR", [stim.target_rec(i - nm) for i in _mask_to_indices(cm)])
    for oi, om in enumerate(obs_masks_sorted):
        probe.append("OBSERVABLE_INCLUDE", [stim.target_rec(i - nm) for i in _mask_to_indices(om)], oi)

    dem = probe.detector_error_model(decompose_errors=False)

    h_rows = [0] * n_det
    c_rows = [0] * n_cand
    l_rows = [0] * n_obs
    col_idx = 0
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        if p <= 0.0:
            continue
        bit = 1 << col_idx
        col_idx += 1
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                did = t.val
                if did < n_det:
                    h_rows[did] ^= bit
                else:
                    c_rows[did - n_det] ^= bit
            elif t.is_logical_observable_id():
                l_rows[t.val] ^= bit

    piv_h = _gf2_basis(h_rows)
    piv_hl = dict(piv_h)
    obs_leaked_in_declared = 0
    for oi, lr in enumerate(l_rows):
        if not _gf2_add(piv_hl, lr):
            obs_leaked_in_declared += 1

    redundant = 0
    observable_leak = 0
    new_independent = 0
    new_by_label: Dict[str, int] = {}
    leak_by_label: Dict[str, int] = {}
    details: List[Dict[str, Any]] = []

    piv_hlc = dict(piv_hl)
    for i, (cr, cm, lbl) in enumerate(zip(c_rows, cand_masks, cand_labels)):
        if _gf2_in_span(piv_h, cr):
            cls = "redundant"
            redundant += 1
        elif _gf2_in_span(piv_hl, cr):
            cls = "observable_leak"
            observable_leak += 1
            leak_by_label[lbl] = leak_by_label.get(lbl, 0) + 1
        else:
            is_indep_new = _gf2_add(piv_hlc, cr)
            cls = "new" if is_indep_new else "new_dep_on_prev_cand"
            if is_indep_new:
                new_independent += 1
                new_by_label[lbl] = new_by_label.get(lbl, 0) + 1
        bits = _mask_to_indices(cm)
        details.append({
            "index": i,
            "label": lbl,
            "classification": cls,
            "meas_weight": len(bits),
            "first_meas": bits[0] if bits else -1,
            "last_meas": bits[-1] if bits else -1,
            "dem_row_weight": cr.bit_count(),
        })

    return {
        "num_dem_cols": col_idx,
        "rank_H": len(piv_h),
        "rank_HL": len(piv_hl),
        "num_observables": n_obs,
        "obs_leaked_in_declared_detectors": obs_leaked_in_declared,
        "obs_rank_preserved": obs_leaked_in_declared == 0,
        "candidate_count": n_cand,
        "redundant": redundant,
        "observable_leak": observable_leak,
        "new": new_independent,
        "new_by_label": new_by_label,
        "leak_by_label": leak_by_label,
        "details": details,
    }


def check_detector_completeness(
    noisy_circ: stim.Circuit,
    mode: str,
    n_phys: int,
    dead_qubits: Optional[Sequence[int]] = None,
    include_details: bool = False,
) -> Dict[str, Any]:
    """Run the exact DEM-rowspace + flow-generator completeness gate on one circuit.

    Parameters:
      - noisy_circ: complete Stim circuit (with noise, DETECTORs, OBSERVABLE_INCLUDEs).
      - mode: one of "transversal_z", "transversal_x", "joint_mpp", "native".
      - n_phys: number of physical qubits in the code (excluding virtual Bell-pair refs).
      - dead_qubits: optional sequence of dead physical qubit IDs.
      - include_details: if True, include per-candidate classification details.

    Gate pass condition (`passed`):
      - `transversal_z` / `transversal_x`:
          `obs_rank_preserved == True` AND `missing_new_body_anchored == 0`
          AND `body_anchored_observable_leak == 0` (plus DEM determinism).
      - `joint_mpp` / `native`:
          `obs_rank_preserved == True` AND `missing_new_total == 0`.
    """
    if mode not in ("transversal_z", "transversal_x", "joint_mpp", "native"):
        raise ValueError(f"Unsupported mode {mode!r}")

    det_masks, obs_map, meas_ops, noisy_clean = _extract_detectors_observables_and_ops(noisy_circ)
    obs_masks_sorted = [obs_map[k] for k in sorted(obs_map)]
    nm = len(meas_ops)
    noiseless = noisy_clean.without_noise()
    dead_set = set(int(q) for q in (dead_qubits or ()))

    # Identify untouched alive qubits (for diagnostic reporting)
    touched: Set[int] = set()
    body_started = False
    body_insts = list(noiseless.flattened())
    last_non_meta_idx = -1
    for idx, inst in enumerate(body_insts):
        if inst.name not in META_OPS:
            last_non_meta_idx = idx
    mode_init_ops = {"R", "RZ"} if mode == "transversal_z" else ({"RX"} if mode == "transversal_x" else set())
    mode_final_ops = {"M", "MZ"} if mode == "transversal_z" else ({"MX"} if mode == "transversal_x" else set())
    for idx, inst in enumerate(body_insts):
        if inst.name in META_OPS:
            continue
        if not body_started:
            body_started = True
            if inst.name in mode_init_ops:
                continue
        if idx == last_non_meta_idx and inst.name in mode_final_ops:
            continue
        for t in inst.targets_copy():
            if t.is_qubit_target:
                touched.add(t.value)
    untouched_alive = sorted(q for q in range(n_phys) if q not in dead_set and q not in touched)

    base_do = list(det_masks) + list(obs_masks_sorted)
    cand_masks: List[int] = []
    cand_labels: List[str] = []

    if mode in ("transversal_z", "transversal_x"):
        init_ops = {"R", "RZ"} if mode == "transversal_z" else {"RX"}
        same_ops = MEAS_Z if mode == "transversal_z" else MEAS_X
        forbidden = 0
        for i, op in enumerate(meas_ops):
            if op not in same_ops:
                forbidden |= 1 << i

        # 1. Body-anchored guaranteed same-basis parities (initial R/RX stripped)
        nl_no_init, stripped = _strip_initial_prep(noiseless, init_ops)
        if not stripped:
            raise ValueError(f"Expected initial {sorted(init_ops)} reset in {mode} circuit")
        f_body_all = _guaranteed_parities(nl_no_init)
        f_body_same = _restrict_to_allowed_meas(f_body_all, forbidden)
        extra_body = _undeclared_basis(det_masks, f_body_same)

        # 2. Additional init-anchored same-basis parities (with initial R/RX present)
        f_full_all = _guaranteed_parities(noiseless)
        f_full_same = _restrict_to_allowed_meas(f_full_all, forbidden)
        extra_init = _undeclared_basis(base_do + extra_body, f_full_same)

        cand_masks.extend(extra_body)
        cand_labels.extend(["body_anchored"] * len(extra_body))
        cand_masks.extend(extra_init)
        cand_labels.extend(["init_anchored"] * len(extra_init))
    else:
        # joint_mpp / native: Stim initializes all qubits in |0> implicitly; prepend explicit R
        # on physical qubits that aren't explicitly reset at t=0 so flow_generators matches Stim's |0>.
        explicit_init: Set[int] = set()
        for inst in noiseless.flattened():
            if inst.name in ("QUBIT_COORDS", "SHIFT_COORDS", "TICK"):
                continue
            if inst.name in ("R", "RZ", "RX", "RY"):
                for t in inst.targets_copy():
                    if t.is_qubit_target:
                        explicit_init.add(t.value)
            else:
                break
        implicit_zero = [q for q in range(n_phys) if q not in explicit_init]
        f_all = _guaranteed_parities(noiseless, prepend_reset_qubits=implicit_zero)
        extra = _undeclared_basis(det_masks, f_all)
        cand_masks.extend(extra)
        cand_labels.extend(["full"] * len(extra))

    dem_res = _classify_against_dem_rowspace(
        noisy_clean=noisy_clean,
        det_masks=det_masks,
        obs_masks_sorted=obs_masks_sorted,
        cand_masks=cand_masks,
        cand_labels=cand_labels,
    )

    new_body = int(dem_res["new_by_label"].get("body_anchored", 0))
    new_init = int(dem_res["new_by_label"].get("init_anchored", 0))
    leak_body = int(dem_res["leak_by_label"].get("body_anchored", 0))
    new_total = int(dem_res["new"])

    if mode in ("transversal_z", "transversal_x"):
        passed = bool(dem_res["obs_rank_preserved"] and new_body == 0 and leak_body == 0)
    else:
        passed = bool(dem_res["obs_rank_preserved"] and new_total == 0)

    out: Dict[str, Any] = {
        "mode": mode,
        "passed": passed,
        "num_measurements": nm,
        "num_detectors": len(det_masks),
        "num_observables": len(obs_masks_sorted),
        "num_dem_cols": dem_res["num_dem_cols"],
        "rank_H": dem_res["rank_H"],
        "rank_HL": dem_res["rank_HL"],
        "obs_rank_preserved": dem_res["obs_rank_preserved"],
        "obs_leaked_in_declared_detectors": dem_res["obs_leaked_in_declared_detectors"],
        "undeclared_candidates": dem_res["candidate_count"],
        "classified_redundant": dem_res["redundant"],
        "classified_observable_leak": dem_res["observable_leak"],
        "body_anchored_observable_leak": leak_body,
        "missing_new_total": new_total,
        "missing_new_body_anchored": new_body,
        "missing_new_init_anchored": new_init,
        "untouched_alive_qubits": untouched_alive,
    }
    if include_details:
        out["details"] = dem_res["details"]
    return out
