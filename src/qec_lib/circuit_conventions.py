"""Exact, deterministic Stim circuit-convention normalizers for QEC memory circuits.

Zero baseline source imports. Operates strictly on standard `stim.Circuit` objects.
Supports two matched physical reset conventions:

  1. `m_only` (Pauli-frame tracking, zero mid-circuit active resets):
     - Strips physical `M/MX; TICK; R/RX` pairs on identical root qubits into `M/MX; TICK`.
     - On native circuits containing `DETECTOR` / `OBSERVABLE_INCLUDE` records (e.g. baseline
       joint-MPP exports), propagates the exact classical Pauli frame (X^{m_i} for dropped RZ,
       Z^{m_i} for dropped RX) through all subsequent Clifford gates and XOR-rewrites every
       DETECTOR and OBSERVABLE_INCLUDE record so 100% of native detectors and observables are
       preserved verbatim without full circuit re-wrapping.
     - On physical-body R=1 circuits (or MR/MRX circuits), converts `MR`->`M`, `MRX`->`MX`,
       and strips matching post-measurement `R/RX` ticks.

  2. `mr_fused` (single-tick fused active reset `MR`/`MRX`):
     - Fuses physical `M/MX; TICK; R/RX` pairs on identical root qubits into single-tick
       `MR/MRX; TICK`, preserving 100% of native detectors and observables verbatim.
     - Promotes physical body `M`/`MZ` -> `MR` and `MX` -> `MRX` on circuits that omitted resets.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Set, Tuple

import stim

TWO_QUBIT_GATES = {
    "CX", "CNOT", "CY", "CZ", "SWAP", "ISWAP", "ISWAP_DAG",
    "SQRT_XX", "SQRT_XX_DAG", "SQRT_YY", "SQRT_YY_DAG", "SQRT_ZZ", "SQRT_ZZ_DAG",
    "XCX", "XCY", "XCZ", "YCX", "YCY", "YCZ", "ZCX", "ZCY", "ZCZ",
}
ONE_QUBIT_GATES = {
    "I", "X", "Y", "Z", "H", "H_XY", "H_XZ", "H_YZ",
    "S", "S_DAG", "SQRT_X", "SQRT_X_DAG", "SQRT_Y", "SQRT_Y_DAG",
    "SQRT_Z", "SQRT_Z_DAG", "C_XYZ", "C_ZYX",
}
MEAS_Z = {"M", "MZ"}
MEAS_X = {"MX"}
MEAS_Y = {"MY"}
MEAS_ALL = MEAS_Z | MEAS_X | MEAS_Y
RESET_Z = {"R", "RZ"}
RESET_X = {"RX"}
RESET_Y = {"RY"}
RESET_ALL = RESET_Z | RESET_X | RESET_Y
MR_Z = {"MR", "MRZ"}
MR_X = {"MRX"}
MR_Y = {"MRY"}
MR_ALL = MR_Z | MR_X | MR_Y
META_OPS = {"QUBIT_COORDS", "SHIFT_COORDS", "DETECTOR", "OBSERVABLE_INCLUDE", "TICK"}
NOISE_OPS = {
    "DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR", "Y_ERROR", "Z_ERROR",
    "PAULI_CHANNEL_1", "PAULI_CHANNEL_2", "E", "ELSE_CORRELATED_ERROR", "CORRELATED_ERROR",
}


def _split_blocks(circ: stim.Circuit) -> List[List[stim.CircuitInstruction]]:
    blocks: List[List[stim.CircuitInstruction]] = []
    cur: List[stim.CircuitInstruction] = []
    for inst in circ.flattened():
        if inst.name == "TICK":
            blocks.append(cur)
            cur = []
        else:
            cur.append(inst)
    if cur:
        blocks.append(cur)
    return blocks


def _is_envelope_block(blk: List[stim.CircuitInstruction], n_phys: int) -> bool:
    for inst in blk:
        if inst.name in META_OPS or inst.name in NOISE_OPS:
            continue
        if inst.name == "MPP":
            return True
        for t in inst.targets_copy():
            if t.is_qubit_target and t.value >= n_phys:
                return True
    return False


def _match_m_then_r_pair(
    blk: List[stim.CircuitInstruction],
    nxt: List[stim.CircuitInstruction],
    n_phys: int,
) -> bool:
    """Return True iff `blk` has physical M/MX and `nxt` has matching physical R/RX on the exact same qubits."""
    m_insts = [x for x in blk if x.name in MEAS_ALL]
    r_insts = [x for x in nxt if x.name in RESET_ALL]
    if not m_insts or not r_insts:
        return False
    allowed_m = MEAS_ALL | {"DETECTOR", "SHIFT_COORDS"}
    allowed_r = RESET_ALL | {"DETECTOR", "SHIFT_COORDS"}
    if any(x.name not in allowed_m for x in blk):
        return False
    if any(x.name not in allowed_r for x in nxt):
        return False
    m_map: Dict[str, List[int]] = {}
    r_map: Dict[str, List[int]] = {}
    for inst in m_insts:
        b = "X" if inst.name in MEAS_X else ("Y" if inst.name in MEAS_Y else "Z")
        m_map.setdefault(b, []).extend(t.value for t in inst.targets_copy() if t.is_qubit_target)
    for inst in r_insts:
        b = "X" if inst.name in RESET_X else ("Y" if inst.name in RESET_Y else "Z")
        r_map.setdefault(b, []).extend(t.value for t in inst.targets_copy() if t.is_qubit_target)
    if set(m_map.keys()) != set(r_map.keys()):
        return False
    for b in m_map:
        if set(m_map[b]) != set(r_map[b]):
            return False
        if any(q >= n_phys for q in r_map[b]):
            return False
    return True


def inspect_circuit_ops(circ: stim.Circuit, n_phys: int) -> Dict[str, Any]:
    """Inspect physical-body tick structure and reset convention directly from Stim ops."""
    blocks = _split_blocks(circ)
    phys_blocks: List[List[stim.CircuitInstruction]] = []
    for blk in blocks:
        phys_insts = [
            inst for inst in blk
            if inst.name not in META_OPS and inst.name not in NOISE_OPS
        ]
        if not phys_insts:
            continue
        if _is_envelope_block(phys_insts, n_phys):
            continue
        phys_blocks.append(phys_insts)

    op_counts: Counter[str] = Counter()
    gate_ops: Set[str] = set()
    meas_ticks = 0
    reset_ticks = 0
    mr_ticks = 0
    cx_ticks = 0
    total_2q_gates = 0
    m_then_r_pairs = 0

    for bi, blk in enumerate(phys_blocks):
        names = {inst.name for inst in blk}
        for inst in blk:
            op_counts[inst.name] += 1
            if inst.name in TWO_QUBIT_GATES:
                gate_ops.add(inst.name)
                qs = [t.value for t in inst.targets_copy() if t.is_qubit_target]
                total_2q_gates += len(qs) // 2
            elif inst.name in ONE_QUBIT_GATES:
                gate_ops.add(inst.name)
        has_m = bool(names & MEAS_ALL)
        has_r = bool(names & RESET_ALL)
        has_mr = bool(names & MR_ALL)
        if has_m:
            meas_ticks += 1
        if has_r:
            reset_ticks += 1
        if has_mr:
            mr_ticks += 1
        if names & TWO_QUBIT_GATES:
            cx_ticks += 1
        if bi + 1 < len(phys_blocks) and _match_m_then_r_pair(blk, phys_blocks[bi + 1], n_phys):
            m_then_r_pairs += 1

    contraction_layers = meas_ticks + mr_ticks
    total_phys_ticks = len(phys_blocks)
    idle_meas_reset_ticks = sum(
        1 for blk in phys_blocks
        if {inst.name for inst in blk} & (MEAS_ALL | RESET_ALL | MR_ALL)
    )

    if contraction_layers == 0:
        mr_class = "empty"
    elif mr_ticks == contraction_layers and meas_ticks == 0 and reset_ticks == 0:
        mr_class = "mr_fused"
    elif meas_ticks == contraction_layers and mr_ticks == 0 and reset_ticks == 0:
        mr_class = "m_only"
    elif m_then_r_pairs == contraction_layers and mr_ticks == 0 and reset_ticks == contraction_layers:
        mr_class = "m_then_r_split"
    else:
        mr_class = "mixed"

    return {
        "total_physical_ticks": total_phys_ticks,
        "contraction_layers": contraction_layers,
        "ticks_per_layer": round(total_phys_ticks / contraction_layers, 6) if contraction_layers else 0.0,
        "cx_ticks": cx_ticks,
        "total_2q_gates": total_2q_gates,
        "meas_ticks": meas_ticks,
        "reset_ticks": reset_ticks,
        "mr_ticks": mr_ticks,
        "m_then_r_pairs": m_then_r_pairs,
        "idle_meas_reset_ticks": idle_meas_reset_ticks,
        "meas_ticks_per_layer": round((meas_ticks + mr_ticks) / contraction_layers, 6) if contraction_layers else 0.0,
        "reset_ticks_per_layer": round(reset_ticks / contraction_layers, 6) if contraction_layers else 0.0,
        "total_idle_meas_ticks_per_layer": round(idle_meas_reset_ticks / contraction_layers, 6) if contraction_layers else 0.0,
        "meas_reset_class": mr_class,
        "gate_ops": sorted(gate_ops),
        "op_counts": dict(sorted(op_counts.items())),
    }


def normalize_to_m_only(circ: stim.Circuit, n_phys: int) -> Tuple[stim.Circuit, Dict[str, Any]]:
    """Convert any noiseless Stim circuit to Pauli-frame `m_only` (zero physical active resets).

    Preserves 100% of native DETECTOR / OBSERVABLE_INCLUDE semantics via exact classical
    Pauli-frame propagation whenever physical `M; TICK; R` or `MR` resets are stripped.
    """
    blocks = _split_blocks(circ)
    new_circ = stim.Circuit()
    fx: Dict[int, int] = {}
    fz: Dict[int, int] = {}
    meas_correction: List[int] = []
    orig_meas_idx = 0

    def record_meas(q: int, basis: str) -> int:
        nonlocal orig_meas_idx
        m_id = orig_meas_idx
        orig_meas_idx += 1
        if basis == "Z":
            corr = fx.get(q, 0)
        elif basis == "X":
            corr = fz.get(q, 0)
        else:
            corr = fx.get(q, 0) ^ fz.get(q, 0)
        meas_correction.append(corr)
        return m_id

    def record_mpp(targets: List[stim.GateTarget]) -> None:
        nonlocal orig_meas_idx
        groups: List[List[stim.GateTarget]] = []
        cur_g: List[stim.GateTarget] = []
        i = 0
        while i < len(targets):
            t = targets[i]
            if t.is_combiner:
                i += 1
                continue
            cur_g.append(t)
            if i + 1 < len(targets) and targets[i + 1].is_combiner:
                i += 2
            else:
                groups.append(cur_g)
                cur_g = []
                i += 1
        for g in groups:
            corr = 0
            for t in g:
                q = t.value
                if t.is_x_target:
                    corr ^= fz.get(q, 0)
                elif t.is_z_target:
                    corr ^= fx.get(q, 0)
                elif t.is_y_target:
                    corr ^= fx.get(q, 0) ^ fz.get(q, 0)
            meas_correction.append(corr)
            orig_meas_idx += 1

    def rewrite_recs(targets: List[stim.GateTarget]) -> List[stim.GateTarget]:
        total = orig_meas_idx
        acc = 0
        for t in targets:
            if not t.is_measurement_record_target:
                raise ValueError(f"Expected measurement record target, got {t}")
            m_id = total + t.value
            if m_id < 0 or m_id >= len(meas_correction):
                raise ValueError(f"Out-of-range record index {m_id} (total={total})")
            acc ^= (1 << m_id) ^ meas_correction[m_id]
        out_t: List[stim.GateTarget] = []
        x = acc
        while x:
            lsb = x & -x
            idx = lsb.bit_length() - 1
            out_t.append(stim.target_rec(idx - total))
            x ^= lsb
        return out_t

    def apply_clifford(name: str, targets: List[stim.GateTarget]) -> None:
        qs = [t.value for t in targets if t.is_qubit_target]
        if name in ("CX", "CNOT", "ZCX"):
            for i in range(0, len(qs), 2):
                c, t = qs[i], qs[i + 1]
                fx[t] = fx.get(t, 0) ^ fx.get(c, 0)
                fz[c] = fz.get(c, 0) ^ fz.get(t, 0)
        elif name in ("CZ", "ZCZ"):
            for i in range(0, len(qs), 2):
                a, b = qs[i], qs[i + 1]
                fz[b] = fz.get(b, 0) ^ fx.get(a, 0)
                fz[a] = fz.get(a, 0) ^ fx.get(b, 0)
        elif name == "SWAP":
            for i in range(0, len(qs), 2):
                a, b = qs[i], qs[i + 1]
                fx[a], fx[b] = fx.get(b, 0), fx.get(a, 0)
                fz[a], fz[b] = fz.get(b, 0), fz.get(a, 0)
        elif name == "H":
            for q in qs:
                fx[q], fz[q] = fz.get(q, 0), fx.get(q, 0)
        elif name in ("S", "S_DAG", "SQRT_Z", "SQRT_Z_DAG"):
            for q in qs:
                fz[q] = fz.get(q, 0) ^ fx.get(q, 0)
        elif name in ("SQRT_X", "SQRT_X_DAG"):
            for q in qs:
                fx[q] = fx.get(q, 0) ^ fz.get(q, 0)
        elif name in RESET_ALL:
            for q in qs:
                fx[q] = 0
                fz[q] = 0
        elif name in ("I", "X", "Y", "Z", "QUBIT_COORDS", "SHIFT_COORDS"):
            pass
        else:
            raise NotImplementedError(f"normalize_to_m_only: unsupported Clifford op {name!r}")

    bi = 0
    stripped_split_resets = 0
    converted_mr = 0
    while bi < len(blocks):
        blk = blocks[bi]
        if bi + 1 < len(blocks) and _match_m_then_r_pair(blk, blocks[bi + 1], n_phys):
            nxt = blocks[bi + 1]
            for inst in blk:
                if inst.name in MEAS_ALL:
                    b = "X" if inst.name in MEAS_X else ("Y" if inst.name in MEAS_Y else "Z")
                    new_circ.append(inst)
                    for t in inst.targets_copy():
                        q = t.value
                        m_id = record_meas(q, b)
                        # Dropping R after M leaves |m_new> = X^{m_new}|0> (for Z) or Z^{m_new}|+> (for X)
                        if b == "Z":
                            fx[q] = 1 << m_id
                            fz[q] = 0
                        elif b == "X":
                            fz[q] = 1 << m_id
                            fx[q] = 0
                        else:
                            fx[q] = 1 << m_id
                            fz[q] = 1 << m_id
                elif inst.name == "DETECTOR":
                    new_circ.append("DETECTOR", rewrite_recs(inst.targets_copy()), inst.gate_args_copy())
                else:
                    new_circ.append(inst)
            for inst in nxt:
                if inst.name in RESET_ALL:
                    continue
                elif inst.name == "DETECTOR":
                    new_circ.append("DETECTOR", rewrite_recs(inst.targets_copy()), inst.gate_args_copy())
                else:
                    new_circ.append(inst)
            if bi + 2 < len(blocks):
                new_circ.append("TICK")
            stripped_split_resets += 1
            bi += 2
            continue

        for inst in blk:
            if inst.name in NOISE_OPS:
                raise ValueError(f"normalize_to_m_only expects a noiseless circuit, found {inst.name}")
            if inst.name in MR_ALL:
                qs = [t.value for t in inst.targets_copy() if t.is_qubit_target]
                if all(q < n_phys for q in qs):
                    b = "X" if inst.name in MR_X else ("Y" if inst.name in MR_Y else "Z")
                    m_op = "MX" if b == "X" else ("MY" if b == "Y" else "M")
                    new_circ.append(m_op, inst.targets_copy())
                    for q in qs:
                        m_id = record_meas(q, b)
                        if b == "Z":
                            fx[q] = 1 << m_id
                            fz[q] = 0
                        elif b == "X":
                            fz[q] = 1 << m_id
                            fx[q] = 0
                        else:
                            fx[q] = 1 << m_id
                            fz[q] = 1 << m_id
                    converted_mr += 1
                else:
                    new_circ.append(inst)
                    b = "X" if inst.name in MR_X else ("Y" if inst.name in MR_Y else "Z")
                    for q in qs:
                        record_meas(q, b)
                        fx[q] = 0
                        fz[q] = 0
            elif inst.name in MEAS_ALL:
                b = "X" if inst.name in MEAS_X else ("Y" if inst.name in MEAS_Y else "Z")
                new_circ.append(inst)
                for t in inst.targets_copy():
                    if t.is_qubit_target:
                        record_meas(t.value, b)
            elif inst.name == "MPP":
                new_circ.append(inst)
                record_mpp(inst.targets_copy())
            elif inst.name == "DETECTOR":
                new_circ.append("DETECTOR", rewrite_recs(inst.targets_copy()), inst.gate_args_copy())
            elif inst.name == "OBSERVABLE_INCLUDE":
                new_circ.append("OBSERVABLE_INCLUDE", rewrite_recs(inst.targets_copy()), inst.gate_args_copy())
            else:
                apply_clifford(inst.name, inst.targets_copy())
                new_circ.append(inst)
        if bi < len(blocks) - 1:
            new_circ.append("TICK")
        bi += 1

    meta = {
        "target_convention": "m_only",
        "stripped_split_resets": stripped_split_resets,
        "converted_mr_to_m": converted_mr,
        "ops_after": inspect_circuit_ops(new_circ, n_phys),
    }
    return new_circ, meta


def normalize_to_fused_mr(circ: stim.Circuit, n_phys: int) -> Tuple[stim.Circuit, Dict[str, Any]]:
    """Convert any noiseless Stim circuit to single-tick fused active reset (`MR`/`MRX`).

    - On baseline circuits (`M/MX; TICK; R/RX`): fuses each matched pair into `MR/MRX; TICK`,
      preserving 100% of native DETECTOR / OBSERVABLE_INCLUDE semantics verbatim.
    - On `m_only` physical circuits (e.g. clean-room `use_mr=False`): promotes physical body
      `M`/`MZ` -> `MR` and `MX` -> `MRX` (identical to `compiler.py(..., use_mr=True)`).
    """
    blocks = _split_blocks(circ)
    out = stim.Circuit()
    fused_pairs = 0
    promoted_m_to_mr = 0

    bi = 0
    while bi < len(blocks):
        blk = blocks[bi]
        if bi + 1 < len(blocks) and _match_m_then_r_pair(blk, blocks[bi + 1], n_phys):
            nxt = blocks[bi + 1]
            for inst in blk:
                if inst.name in MEAS_ALL:
                    new_name = "MRX" if inst.name in MEAS_X else ("MRY" if inst.name in MEAS_Y else "MR")
                    out.append(new_name, inst.targets_copy())
                else:
                    out.append(inst)
            for inst in nxt:
                if inst.name in RESET_ALL:
                    continue
                out.append(inst)
            if bi + 2 < len(blocks):
                out.append("TICK")
            fused_pairs += 1
            bi += 2
            continue

        is_env = _is_envelope_block(blk, n_phys)
        for inst in blk:
            if inst.name in NOISE_OPS:
                raise ValueError(f"normalize_to_fused_mr expects a noiseless circuit, found {inst.name}")
            if not is_env and inst.name in MEAS_ALL:
                qs = [t.value for t in inst.targets_copy() if t.is_qubit_target]
                if all(q < n_phys for q in qs):
                    new_name = "MRX" if inst.name in MEAS_X else ("MRY" if inst.name in MEAS_Y else "MR")
                    out.append(new_name, inst.targets_copy())
                    promoted_m_to_mr += 1
                    continue
            out.append(inst)
        if bi < len(blocks) - 1:
            out.append("TICK")
        bi += 1

    meta = {
        "target_convention": "mr_fused",
        "fused_m_r_pairs": fused_pairs,
        "promoted_m_to_mr": promoted_m_to_mr,
        "ops_after": inspect_circuit_ops(out, n_phys),
    }
    return out, meta


def normalize_circuit(
    circ: stim.Circuit, n_phys: int, convention: str
) -> Tuple[stim.Circuit, Dict[str, Any]]:
    if convention == "m_only":
        return normalize_to_m_only(circ, n_phys)
    elif convention == "mr_fused":
        return normalize_to_fused_mr(circ, n_phys)
    else:
        raise ValueError(f"Unknown reset convention {convention!r}; expected 'm_only' or 'mr_fused'")
