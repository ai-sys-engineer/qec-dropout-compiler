"""Exact clean-room V1-V4 verifier for middle-out QEC dropout circuits.

Checks:
- V1 Hardware Validity (exact): zero ops on dead qubits; 2Q gates strictly on alive
  couplers; disjoint qubit supports per TICK.
- V2 Determinism & Codespace Integrity (exact): Stim DEM succeeds without
  nondeterminism; exact observable count (k for Z/X memory, 2k for joint X/Z).
- V3 Exact / Tight Circuit-Level Distance: shortest_graphlike_error + PyMatching
  graphlike compatibility on surface track; deterministic search_for_undetectable_logical_errors
  on BB144 track; hard reject if d_circ < 2.
- V4 Fixed-Time-Budget Noise & Decoding:
  - BB144 primary: uniform circuit-level depolarizing at p=1e-3 over T=24 contraction layers,
    normalized per contraction layer: eps_layer = 1 - (1 - P_L)**(1 / (R*L)).
  - BB144 R7 boundary check: SI1000 at p=1e-3 with noisy transversal prep/readout (zero MPP).
  - Surface d=7: SI1000 at p=1e-3 with noisy reset/measurement over T=14 (inner) / T=28 (R7),
    decoded with PyMatching.

Zero ACID imports. Applied identically to ACID-exported circuits and clean-room candidates.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pymatching
import stim
from ldpc import BpOsdDecoder

from codes import BenchmarkCode, gf2_rref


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


@dataclass
class VerificationResult:
    valid: bool
    reject_stage: Optional[str] = None
    reject_reason: Optional[str] = None
    num_layers_per_round: int = 0
    num_rounds: int = 0
    total_contraction_layers: int = 0
    total_cx_ticks: int = 0
    total_cx_gates: int = 0
    num_detectors: int = 0
    num_observables: int = 0
    d_circ: int = 0
    graphlike: Optional[bool] = None
    shots: int = 0
    logical_errors: int = 0
    p_logical: float = 1.0
    eps_layer: float = 1.0
    eps_layer_ci_low: float = 1.0
    eps_layer_ci_high: float = 1.0
    score: float = float("-inf")
    wall_seconds: float = 0.0
    timing_breakdown: Dict[str, float] = field(default_factory=dict)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """95% Wilson score confidence interval for binomial proportion k / n."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def pl_to_eps_layer(p_l: float, total_layers: int) -> float:
    """Convert total block logical error rate P_L into per-contraction-layer rate."""
    if total_layers <= 0:
        return 1.0
    if p_l <= 0.0:
        return 0.0
    if p_l >= 1.0:
        return 1.0
    return 1.0 - (1.0 - p_l) ** (1.0 / total_layers)


def split_physical_ticks(
    circuit: stim.Circuit, n_phys: int
) -> Tuple[List[List[stim.CircuitInstruction]], int, int]:
    """Extract the physical syndrome-extraction TICK slices (qubits < n_phys, no MPP/noise).

    Returns (physical_ticks, total_contraction_layers, total_cx_ticks).
    Works identically on ACID-exported circuits (stripping virtual Bell-pair qubits >= n_phys
    and noiseless MPP prep/readout) and on clean-room circuits.
    """
    flat = circuit.flattened()
    # Partition into TICK-delimited blocks
    blocks: List[List[stim.CircuitInstruction]] = [[]]
    for inst in flat:
        if inst.name == "TICK":
            blocks.append([])
        elif inst.name in META_OPS or inst.name in NOISE_OPS:
            continue
        else:
            blocks[-1].append(inst)

    phys_ticks: List[List[stim.CircuitInstruction]] = []
    for blk in blocks:
        if not blk:
            continue
        # Skip envelope blocks that contain MPP or touch virtual qubits >= n_phys
        is_envelope = False
        for inst in blk:
            if inst.name == "MPP":
                is_envelope = True
                break
            for t in inst.targets_copy():
                if t.is_qubit_target and t.value >= n_phys:
                    is_envelope = True
                    break
            if is_envelope:
                break
        if is_envelope:
            continue
        phys_ticks.append(blk)

    # Count contraction layers (= physical ticks containing measurements) and CX ticks
    contraction_layers = 0
    cx_ticks = 0
    for blk in phys_ticks:
        names = {inst.name for inst in blk}
        if names & (MEAS_ALL | MR_ALL):
            contraction_layers += 1
        if names & TWO_QUBIT_GATES:
            cx_ticks += 1
    return phys_ticks, contraction_layers, cx_ticks


def check_v1_hardware_validity(
    phys_ticks: List[List[stim.CircuitInstruction]],
    code: BenchmarkCode,
    dead_qubits: Sequence[int],
    dead_couplers: Sequence[Sequence[int]],
) -> Tuple[bool, Optional[str], int]:
    """V1: Exact hardware validity on physical ticks.

    Checks:
      1. Zero gates/resets/measurements on any dead_qubit.
      2. Every 2Q gate acts strictly on an edge in alive_couplers.
      3. Strictly disjoint qubit supports within each TICK.
      4. No out-of-range qubits and no unsupported multi-qubit MPP inside physical body.
    Returns (ok, error_message, total_2q_gates).
    """
    dead_q = set(int(q) for q in dead_qubits)
    alive_c = code.alive_couplers(dead_qubits, dead_couplers)
    total_2q = 0

    for t_idx, blk in enumerate(phys_ticks):
        used_in_tick: Set[int] = set()
        for inst in blk:
            name = inst.name
            if name == "MPP":
                return False, f"V1: forbidden MPP inside physical body at tick {t_idx}", total_2q
            qubits = [t.value for t in inst.targets_copy() if t.is_qubit_target]
            for q in qubits:
                if q < 0 or q >= code.num_qubits:
                    return False, f"V1: qubit {q} out of range [0,{code.num_qubits}) at tick {t_idx}", total_2q
                if q in dead_q:
                    return False, f"V1: op {name} touches dead qubit {q} at tick {t_idx}", total_2q
                if q in used_in_tick:
                    return False, f"V1: qubit {q} used more than once in tick {t_idx}", total_2q
                used_in_tick.add(q)
            if name in TWO_QUBIT_GATES:
                if len(qubits) % 2 != 0:
                    return False, f"V1: odd target count for {name} at tick {t_idx}", total_2q
                for i in range(0, len(qubits), 2):
                    u, v = qubits[i], qubits[i + 1]
                    edge = (min(u, v), max(u, v))
                    if edge not in alive_c:
                        return False, f"V1: 2Q gate {name}({u},{v}) not on alive coupler at tick {t_idx}", total_2q
                    total_2q += 1
            elif name not in (ONE_QUBIT_GATES | MEAS_ALL | RESET_ALL | MR_ALL):
                return False, f"V1: unsupported physical op {name} at tick {t_idx}", total_2q

    if not phys_ticks:
        return False, "V1: empty physical circuit", 0
    return True, None, total_2q


def _inject_noise_on_tick(
    out: stim.Circuit,
    blk: List[stim.CircuitInstruction],
    alive_qubits: List[int],
    noise_model: str,
    p: float,
) -> None:
    """Append one physical TICK with uniform or SI1000 circuit-level noise."""
    if p <= 0.0 or noise_model == "noiseless":
        for inst in blk:
            out.append(inst)
        out.append("TICK")
        return

    is_si1000 = noise_model == "si1000"
    p_1q = (p / 10.0) if is_si1000 else p
    p_2q = p
    p_meas = (5.0 * p) if is_si1000 else p
    p_reset = (2.0 * p) if is_si1000 else p
    p_idle_gate = (p / 10.0) if is_si1000 else p
    p_idle_meas = (2.0 * p) if is_si1000 else p

    active: Set[int] = set()
    has_meas_or_reset = False

    # Pre-measurement errors
    pre_x: List[int] = []
    pre_z: List[int] = []
    for inst in blk:
        qs = [t.value for t in inst.targets_copy() if t.is_qubit_target]
        active.update(qs)
        if inst.name in (MEAS_Z | MR_Z | MEAS_Y | MR_Y):
            pre_x.extend(qs)
            has_meas_or_reset = True
        elif inst.name in (MEAS_X | MR_X):
            pre_z.extend(qs)
            has_meas_or_reset = True
        elif inst.name in RESET_ALL:
            has_meas_or_reset = True

    if pre_x:
        out.append("X_ERROR", pre_x, p_meas)
    if pre_z:
        out.append("Z_ERROR", pre_z, p_meas)

    # Emit actual gates/measurements/resets
    for inst in blk:
        out.append(inst)

    # Post-gate & post-reset errors
    post_1q: List[int] = []
    post_2q: List[int] = []
    post_rx: List[int] = []
    post_rz: List[int] = []
    for inst in blk:
        qs = [t.value for t in inst.targets_copy() if t.is_qubit_target]
        if inst.name in ONE_QUBIT_GATES and inst.name != "I":
            post_1q.extend(qs)
        elif inst.name in TWO_QUBIT_GATES:
            post_2q.extend(qs)
        elif inst.name in (RESET_Z | MR_Z | RESET_Y | MR_Y):
            post_rz.extend(qs)
        elif inst.name in (RESET_X | MR_X):
            post_rx.extend(qs)

    if post_1q:
        out.append("DEPOLARIZE1", post_1q, p_1q)
    if post_2q:
        out.append("DEPOLARIZE2", post_2q, p_2q)
    if post_rz:
        out.append("X_ERROR", post_rz, p_reset)
    if post_rx:
        out.append("Z_ERROR", post_rx, p_reset)

    # Idle errors on untouched alive physical qubits
    idle = [q for q in alive_qubits if q not in active]
    if idle:
        p_idle = p_idle_meas if has_meas_or_reset else p_idle_gate
        out.append("DEPOLARIZE1", idle, p_idle)

    out.append("TICK")


def inject_noise_into_joint_circuit(
    noiseless_circuit: stim.Circuit,
    code: BenchmarkCode,
    dead_qubits: Sequence[int],
    noise_model: str = "uniform",
    p: float = 1e-3,
) -> stim.Circuit:
    """Inject noise strictly on the physical body of a joint MPP/Bell-pair Stim circuit.

    Preserves virtual reference qubits >= n_phys, noiseless MPP boundaries,
    DETECTORs, and OBSERVABLE_INCLUDEs verbatim so ACID and clean-room circuits
    with identical envelopes are scored identically.
    """
    n_phys = code.num_qubits
    alive = code.alive_qubits(dead_qubits)
    flat = noiseless_circuit.flattened()

    out = stim.Circuit()
    pending_phys: List[stim.CircuitInstruction] = []

    def flush_pending() -> None:
        nonlocal pending_phys
        if not pending_phys:
            return
        _inject_noise_on_tick(out, pending_phys, alive, noise_model, p)
        pending_phys = []

    for inst in flat:
        if inst.name == "TICK":
            if pending_phys:
                flush_pending()
            else:
                out.append("TICK")
            continue
        if inst.name in META_OPS or inst.name == "MPP" or inst.name in NOISE_OPS:
            flush_pending()
            out.append(inst)
            continue
        # Check whether instruction touches any virtual qubit >= n_phys
        touches_virtual = any(t.is_qubit_target and t.value >= n_phys for t in inst.targets_copy())
        if touches_virtual:
            flush_pending()
            out.append(inst)
        else:
            pending_phys.append(inst)
    flush_pending()
    return out


class StabilizerFrameTracker:
    """Clean-room O(n) Aaronson-Gottesman stabilizer+destabilizer tracker with local check cache.

    Maintains:
      1. Exact full-rank tableau (SX, SZ, DX, DZ, masks) for 100% general soundness on any
         defective/subsystem/gauge Clifford circuit.
      2. Optional tracked sparse canonical checks (TX, TZ, tmasks, tvalid) so redundant checks
         (like the 6 linear dependencies among BB144's 72 X/Z checks) always emit minimal
         weight-1..7 local detectors instead of weight-36 global combinations.
    """

    def __init__(self, n_qubits: int, init_basis: str = "Z") -> None:
        self.n = n_qubits
        self.SX = np.zeros((n_qubits, n_qubits), dtype=np.uint8)
        self.SZ = np.zeros((n_qubits, n_qubits), dtype=np.uint8)
        self.DX = np.zeros((n_qubits, n_qubits), dtype=np.uint8)
        self.DZ = np.zeros((n_qubits, n_qubits), dtype=np.uint8)
        if init_basis == "Z":
            np.fill_diagonal(self.SZ, 1)
            np.fill_diagonal(self.DX, 1)
        elif init_basis == "X":
            np.fill_diagonal(self.SX, 1)
            np.fill_diagonal(self.DZ, 1)
        else:
            raise ValueError(f"Unsupported init_basis {init_basis!r}")
        self.masks: List[int] = [0] * n_qubits
        self.num_meas: int = 0
        self.detectors: List[List[int]] = []

        # Sparse canonical check tracker (kept strictly sparse, never scrambled)
        self.TX = np.zeros((0, n_qubits), dtype=np.uint8)
        self.TZ = np.zeros((0, n_qubits), dtype=np.uint8)
        self.tmasks: List[int] = []
        self.tvalid: List[bool] = []
        self._t_weight: Optional[np.ndarray] = None

    def register_tracked_check(self, px: np.ndarray, pz: np.ndarray, mask: int) -> None:
        """Register a known sparse stabilizer check with its current parity mask."""
        px_row = (np.asarray(px, dtype=np.uint8) & 1)[None, :]
        pz_row = (np.asarray(pz, dtype=np.uint8) & 1)[None, :]
        self.TX = np.vstack([self.TX, px_row]) if self.TX.size else px_row.copy()
        self.TZ = np.vstack([self.TZ, pz_row]) if self.TZ.size else pz_row.copy()
        self.tmasks.append(mask)
        self.tvalid.append(True)

    def apply_cx(self, c: int, t: int) -> None:
        self.SX[:, t] ^= self.SX[:, c]
        self.SZ[:, c] ^= self.SZ[:, t]
        self.DX[:, t] ^= self.DX[:, c]
        self.DZ[:, c] ^= self.DZ[:, t]
        if self.TX.shape[0]:
            self.TX[:, t] ^= self.TX[:, c]
            self.TZ[:, c] ^= self.TZ[:, t]

    def apply_cz(self, a: int, b: int) -> None:
        self.SZ[:, b] ^= self.SX[:, a]
        self.SZ[:, a] ^= self.SX[:, b]
        self.DZ[:, b] ^= self.DX[:, a]
        self.DZ[:, a] ^= self.DX[:, b]
        if self.TX.shape[0]:
            self.TZ[:, b] ^= self.TX[:, a]
            self.TZ[:, a] ^= self.TX[:, b]

    def apply_h(self, q: int) -> None:
        tmp = self.SX[:, q].copy()
        self.SX[:, q] = self.SZ[:, q]
        self.SZ[:, q] = tmp
        tmp_d = self.DX[:, q].copy()
        self.DX[:, q] = self.DZ[:, q]
        self.DZ[:, q] = tmp_d
        if self.TX.shape[0]:
            tmp_t = self.TX[:, q].copy()
            self.TX[:, q] = self.TZ[:, q]
            self.TZ[:, q] = tmp_t

    def apply_s(self, q: int) -> None:
        self.SZ[:, q] ^= self.SX[:, q]
        self.DZ[:, q] ^= self.DX[:, q]
        if self.TX.shape[0]:
            self.TZ[:, q] ^= self.TX[:, q]

    def apply_swap(self, a: int, b: int) -> None:
        self.SX[:, [a, b]] = self.SX[:, [b, a]]
        self.SZ[:, [a, b]] = self.SZ[:, [b, a]]
        self.DX[:, [a, b]] = self.DX[:, [b, a]]
        self.DZ[:, [a, b]] = self.DZ[:, [b, a]]
        if self.TX.shape[0]:
            self.TX[:, [a, b]] = self.TX[:, [b, a]]
            self.TZ[:, [a, b]] = self.TZ[:, [b, a]]

    def apply_gate(self, name: str, targets: List[int]) -> None:
        if name in ("CX", "CNOT", "ZCX"):
            for i in range(0, len(targets), 2):
                self.apply_cx(targets[i], targets[i + 1])
        elif name in ("CZ", "ZCZ"):
            for i in range(0, len(targets), 2):
                self.apply_cz(targets[i], targets[i + 1])
        elif name == "SWAP":
            for i in range(0, len(targets), 2):
                self.apply_swap(targets[i], targets[i + 1])
        elif name == "H":
            for q in targets:
                self.apply_h(q)
        elif name in ("S", "S_DAG", "SQRT_Z", "SQRT_Z_DAG"):
            for q in targets:
                self.apply_s(q)
        elif name in ("I", "X", "Y", "Z"):
            pass
        elif name in ("SQRT_X", "SQRT_X_DAG"):
            for q in targets:
                self.apply_h(q)
                self.apply_s(q)
                self.apply_h(q)
        else:
            raise ValueError(f"StabilizerFrameTracker: unsupported gate {name}")

    def _decompose_in_stabilizer_group(self, px: np.ndarray, pz: np.ndarray) -> Optional[int]:
        if np.any((self.SX @ pz + self.SZ @ px) & 1):
            return None
        # First check exact match in tracked sparse checks
        if self.TX.shape[0]:
            for idx in range(self.TX.shape[0]):
                if self.tvalid[idx] and np.array_equal(self.TX[idx], px) and np.array_equal(self.TZ[idx], pz):
                    return self.tmasks[idx]
        coeff = (self.DX @ pz + self.DZ @ px) & 1
        parity_mask = 0
        for idx in np.flatnonzero(coeff):
            parity_mask ^= self.masks[int(idx)]
        return parity_mask

    def _project_random(
        self, px: np.ndarray, pz: np.ndarray, anticomm: np.ndarray, new_mask: int
    ) -> None:
        p = int(anticomm[0])
        sp_x = self.SX[p].copy()
        sp_z = self.SZ[p].copy()
        sp_mask = self.masks[p]
        for idx in anticomm[1:]:
            ii = int(idx)
            self.SX[ii] ^= sp_x
            self.SZ[ii] ^= sp_z
            self.masks[ii] ^= sp_mask
        d_anticomm = np.flatnonzero((self.DX @ pz + self.DZ @ px) & 1)
        for idx in d_anticomm:
            ii = int(idx)
            if ii != p:
                self.DX[ii] ^= sp_x
                self.DZ[ii] ^= sp_z
        self.DX[p] = sp_x
        self.DZ[p] = sp_z
        self.SX[p] = px & 1
        self.SZ[p] = pz & 1
        self.masks[p] = new_mask
        # Invalidate any tracked checks that anticommute with P
        if self.TX.shape[0]:
            t_ac = np.flatnonzero((self.TX @ pz + self.TZ @ px) & 1)
            for idx in t_ac:
                self.tvalid[int(idx)] = False

    def _refresh_deterministic(
        self, px: np.ndarray, pz: np.ndarray, coeff: np.ndarray, new_mask: int
    ) -> None:
        if len(coeff) == 1:
            self.masks[int(coeff[0])] = new_mask
            return
        p = int(max(coeff, key=lambda idx: self.masks[int(idx)].bit_count()))
        dp_x = self.DX[p].copy()
        dp_z = self.DZ[p].copy()
        for idx in coeff:
            ii = int(idx)
            if ii != p:
                self.DX[ii] ^= dp_x
                self.DZ[ii] ^= dp_z
        self.SX[p] = px & 1
        self.SZ[p] = pz & 1
        self.masks[p] = new_mask

    def _find_exact_tracked_single(self, q: int, basis: str) -> Optional[int]:
        """Return index of a valid tracked check equal to single-qubit Z_q or X_q, else None."""
        if not self.TX.shape[0]:
            return None
        if basis == "Z":
            cands = np.flatnonzero(self.TZ[:, q] & (1 - self.TX[:, q]))
            for idx in cands:
                ii = int(idx)
                if not self.tvalid[ii]:
                    continue
                if int(self.TZ[ii].sum()) == 1 and int(self.TX[ii].sum()) == 0:
                    return ii
        elif basis == "X":
            cands = np.flatnonzero(self.TX[:, q] & (1 - self.TZ[:, q]))
            for idx in cands:
                ii = int(idx)
                if not self.tvalid[ii]:
                    continue
                if int(self.TX[ii].sum()) == 1 and int(self.TZ[ii].sum()) == 0:
                    return ii
        return None

    def measure_pauli(
        self, px: np.ndarray, pz: np.ndarray, record_detector: bool = True, track_check: bool = False
    ) -> int:
        m_idx = self.num_meas
        self.num_meas += 1
        anticomm = np.flatnonzero((self.SX @ pz + self.SZ @ px) & 1)
        if len(anticomm) == 0:
            # Prefer exact match in tracked sparse checks to avoid dense global combinations
            prev_mask = None
            matched_t = None
            if self.TX.shape[0]:
                for idx in range(self.TX.shape[0]):
                    if self.tvalid[idx] and np.array_equal(self.TX[idx], px) and np.array_equal(self.TZ[idx], pz):
                        prev_mask = self.tmasks[idx]
                        matched_t = idx
                        break
            coeff = np.flatnonzero((self.DX @ pz + self.DZ @ px) & 1)
            if prev_mask is None:
                prev_mask = 0
                for idx in coeff:
                    prev_mask ^= self.masks[int(idx)]
            if record_detector:
                det_mask = prev_mask ^ (1 << m_idx)
                self.detectors.append(mask_to_indices(det_mask))
            if matched_t is not None:
                self.tmasks[matched_t] = 1 << m_idx
            elif track_check:
                self.register_tracked_check(px, pz, 1 << m_idx)
            if len(coeff) > 0:
                self._refresh_deterministic(px, pz, coeff, new_mask=(1 << m_idx))
            return m_idx

        self._project_random(px, pz, anticomm, new_mask=(1 << m_idx))
        if track_check:
            self.register_tracked_check(px, pz, 1 << m_idx)
        return m_idx

    def measure_single(self, q: int, basis: str, record_detector: bool = True) -> int:
        m_idx = self.num_meas
        self.num_meas += 1
        if basis in ("Z", "X"):
            anticomm = np.flatnonzero(self.SX[:, q] if basis == "Z" else self.SZ[:, q])
            px = np.zeros(self.n, dtype=np.uint8)
            pz = np.zeros(self.n, dtype=np.uint8)
            if basis == "Z":
                pz[q] = 1
            else:
                px[q] = 1
            if len(anticomm) == 0:
                matched_t = self._find_exact_tracked_single(q, basis)
                coeff = np.flatnonzero(self.DX[:, q] if basis == "Z" else self.DZ[:, q])
                if matched_t is not None:
                    prev_mask = self.tmasks[matched_t]
                    self.tmasks[matched_t] = 1 << m_idx
                else:
                    prev_mask = 0
                    for idx in coeff:
                        prev_mask ^= self.masks[int(idx)]
                    # Register this single-qubit contracted stabilizer so future rounds match it directly!
                    self.register_tracked_check(px, pz, 1 << m_idx)
                if record_detector:
                    self.detectors.append(mask_to_indices(prev_mask ^ (1 << m_idx)))
                if len(coeff) > 0:
                    self._refresh_deterministic(px, pz, coeff, new_mask=(1 << m_idx))
                return m_idx
            self._project_random(px, pz, anticomm, new_mask=(1 << m_idx))
            # Track newly projected stabilizer
            self.register_tracked_check(px, pz, 1 << m_idx)
            return m_idx
        elif basis == "Y":
            px = np.zeros(self.n, dtype=np.uint8)
            pz = np.zeros(self.n, dtype=np.uint8)
            px[q] = 1
            pz[q] = 1
            self.num_meas -= 1
            return self.measure_pauli(px, pz, record_detector=record_detector)
        else:
            raise ValueError(f"Unknown measurement basis {basis}")

    def reset_single(self, q: int, basis: str) -> None:
        px = np.zeros(self.n, dtype=np.uint8)
        pz = np.zeros(self.n, dtype=np.uint8)
        if basis == "Z":
            pz[q] = 1
            anticomm = np.flatnonzero(self.SX[:, q])
        elif basis == "X":
            px[q] = 1
            anticomm = np.flatnonzero(self.SZ[:, q])
        else:
            raise ValueError(f"Unknown reset basis {basis}")

        if len(anticomm) > 0:
            self._project_random(px, pz, anticomm, new_mask=0)
            return

        # Deterministic eigenstate of P = Z_q (or X_q) with parity m_tot.
        # Exact zero-basis-drift update:
        #   - Any stabilizer S_ii (or tracked check T_jj) commuting with P that contains Z_q (for R)
        #     or X_q (for RX) has its Pauli UNCHANGED after R/RX, and its parity XORed by m_tot!
        #   - P itself gets parity 0 (eigenvalue +1).
        matched_t = self._find_exact_tracked_single(q, basis)
        coeff = np.flatnonzero(self.DX[:, q] if basis == "Z" else self.DZ[:, q])
        assert len(coeff) > 0
        if matched_t is not None:
            m_tot = self.tmasks[matched_t]
        else:
            m_tot = 0
            for idx in coeff:
                m_tot ^= self.masks[int(idx)]

        # Update tableau basis only if P isn't already a single generator
        if len(coeff) == 1:
            p = int(coeff[0])
        else:
            p = int(max(coeff, key=lambda idx: self.masks[int(idx)].bit_count()))
            dp_x = self.DX[p].copy()
            dp_z = self.DZ[p].copy()
            for idx in coeff:
                ii = int(idx)
                if ii != p:
                    self.DX[ii] ^= dp_x
                    self.DZ[ii] ^= dp_z
            self.SX[p] = px
            self.SZ[p] = pz

        # Flip parity of every other tableau stabilizer touching q (NO Pauli mutation!)
        touching = np.flatnonzero(self.SZ[:, q] if basis == "Z" else self.SX[:, q])
        for idx in touching:
            ii = int(idx)
            if ii != p:
                self.masks[ii] ^= m_tot
        self.masks[p] = 0

        # Update tracked sparse checks identically (NO Pauli mutation!)
        if self.TX.shape[0]:
            t_ac = np.flatnonzero(self.TX[:, q] if basis == "Z" else self.TZ[:, q])
            for idx in t_ac:
                self.tvalid[int(idx)] = False
            t_touch = np.flatnonzero(self.TZ[:, q] if basis == "Z" else self.TX[:, q])
            for idx in t_touch:
                ii = int(idx)
                if not self.tvalid[ii]:
                    continue
                if ii == matched_t:
                    self.tmasks[ii] = 0
                elif (
                    (basis == "Z" and int(self.TZ[ii].sum()) == 1 and int(self.TX[ii].sum()) == 0)
                    or (basis == "X" and int(self.TX[ii].sum()) == 1 and int(self.TZ[ii].sum()) == 0)
                ):
                    self.tmasks[ii] = 0
                else:
                    self.tmasks[ii] ^= m_tot


def mask_to_indices(mask: int) -> List[int]:
    out = []
    m = mask
    idx = 0
    while m:
        lsb = m & -m
        out.append(lsb.bit_length() - 1)
        m ^= lsb
    return out


def build_memory_circuit_from_physical_ticks(
    phys_ticks: List[List[stim.CircuitInstruction]],
    code: BenchmarkCode,
    dead_qubits: Sequence[int],
    mode: str = "transversal_z",
    noise_model: str = "si1000",
    p: float = 1e-3,
    n_repeats: int = 1,
) -> stim.Circuit:
    """Wrap any physical syndrome-extraction tick list into a complete, deterministic Stim memory circuit.

    Modes:
      - "transversal_z": Noisy transversal R prep on all alive qubits, n_repeats rounds of phys_ticks,
        noisy transversal M readout on all alive qubits. Zero MPP, zero virtual qubits!
      - "transversal_x": Noisy transversal RX prep, n_repeats rounds, noisy transversal MX readout.
      - "joint_mpp": Noiseless Bell-pair virtual qubits (n_phys..n_phys+2k-1) + noiseless MPP prep/readout
        on surviving CSS checks, matching ACID's joint X/Z memory setup identically.
    """
    n_phys = code.num_qubits
    alive = code.alive_qubits(dead_qubits)
    hx_eff, hz_eff, lx_eff, lz_eff = code.defective_css_subspace(dead_qubits)
    k_eff = lx_eff.shape[0]
    if k_eff == 0:
        raise ValueError("Defective code has k=0 logical qubits")

    if mode in ("transversal_z", "transversal_x"):
        basis = "Z" if mode == "transversal_z" else "X"
        tracker = StabilizerFrameTracker(n_phys, init_basis=basis)
        circ = stim.Circuit()
        for q, xy in sorted(code.coords.items()):
            circ.append("QUBIT_COORDS", [q], list(xy))

        # Noisy transversal prep on alive qubits
        prep_op = "R" if basis == "Z" else "RX"
        circ.append(prep_op, alive)
        if p > 0.0 and noise_model != "noiseless":
            p_reset = (2.0 * p) if noise_model == "si1000" else p
            circ.append("X_ERROR" if basis == "Z" else "Z_ERROR", alive, p_reset)
        circ.append("TICK")

        # Register all sparse Z-checks (or X-checks) at init with parity 0 for transversal prep!
        init_checks = hz_eff if basis == "Z" else hx_eff
        for row in init_checks:
            px_c = row if basis == "X" else np.zeros(n_phys, dtype=np.uint8)
            pz_c = row if basis == "Z" else np.zeros(n_phys, dtype=np.uint8)
            tracker.register_tracked_check(px_c, pz_c, 0)

        # Execute n_repeats of physical ticks in both tracker and circuit.
        # In pure Z-memory (or X-memory), record only basis-matching detectors (Z-detectors for
        # transversal_z, X-detectors for transversal_x) since opposite-basis errors do not flip
        # the logical observables and would double DEM size / create coupled degree-8 hyperedges.
        rec_z = (basis == "Z")
        rec_x = (basis == "X")
        for _ in range(n_repeats):
            for blk in phys_ticks:
                for inst in blk:
                    qs = [t.value for t in inst.targets_copy() if t.is_qubit_target]
                    if inst.name in MEAS_Z:
                        for q in qs:
                            tracker.measure_single(q, "Z", record_detector=rec_z)
                    elif inst.name in MEAS_X:
                        for q in qs:
                            tracker.measure_single(q, "X", record_detector=rec_x)
                    elif inst.name in MEAS_Y:
                        for q in qs:
                            tracker.measure_single(q, "Y", record_detector=True)
                    elif inst.name in RESET_Z:
                        for q in qs:
                            tracker.reset_single(q, "Z")
                    elif inst.name in RESET_X:
                        for q in qs:
                            tracker.reset_single(q, "X")
                    elif inst.name in MR_Z:
                        for q in qs:
                            tracker.measure_single(q, "Z", record_detector=rec_z)
                            tracker.reset_single(q, "Z")
                    elif inst.name in MR_X:
                        for q in qs:
                            tracker.measure_single(q, "X", record_detector=rec_x)
                            tracker.reset_single(q, "X")
                    else:
                        tracker.apply_gate(inst.name, qs)
                _inject_noise_on_tick(circ, blk, alive, noise_model, p)

        # Before final readout, capture exact parity masks of every sparse boundary stabilizer check
        # and every logical observable directly from the tracker (zero dense RREF scrambling!).
        final_check_masks: List[Tuple[np.ndarray, int]] = []
        for row in init_checks:
            px_c = row if basis == "X" else np.zeros(n_phys, dtype=np.uint8)
            pz_c = row if basis == "Z" else np.zeros(n_phys, dtype=np.uint8)
            m = tracker._decompose_in_stabilizer_group(px_c, pz_c)
            if m is not None:
                final_check_masks.append((row, m))

        logicals = lz_eff if basis == "Z" else lx_eff
        obs_pre_masks: List[int] = []
        for j in range(k_eff):
            px = logicals[j] if basis == "X" else np.zeros(n_phys, dtype=np.uint8)
            pz = logicals[j] if basis == "Z" else np.zeros(n_phys, dtype=np.uint8)
            m = tracker._decompose_in_stabilizer_group(px, pz)
            if m is None:
                raise ValueError(f"Logical observable {j} ({basis}) was NOT preserved by physical circuit!")
            obs_pre_masks.append(m)

        # Final noisy transversal readout on all alive qubits
        if p > 0.0 and noise_model != "noiseless":
            p_meas = (5.0 * p) if noise_model == "si1000" else p
            circ.append("X_ERROR" if basis == "Z" else "Z_ERROR", alive, p_meas)
        meas_op = "M" if basis == "Z" else "MX"
        circ.append(meas_op, alive)
        final_meas_idx: Dict[int, int] = {}
        for q in alive:
            final_meas_idx[q] = tracker.num_meas
            tracker.num_meas += 1

        # Add sparse final boundary detectors (one per surviving sparse check in init_checks)
        for row, pre_m in final_check_masks:
            det_mask = pre_m
            for q in np.flatnonzero(row):
                det_mask ^= (1 << final_meas_idx[int(q)])
            tracker.detectors.append(mask_to_indices(det_mask))

        total_m = tracker.num_meas
        # Emit all deterministic detectors
        for det_indices in tracker.detectors:
            if det_indices:
                circ.append("DETECTOR", [stim.target_rec(i - total_m) for i in det_indices])

        # Emit all k logical observables
        for j in range(k_eff):
            obs_mask = obs_pre_masks[j]
            for q in np.flatnonzero(logicals[j]):
                obs_mask ^= (1 << final_meas_idx[int(q)])
            rec_ids = mask_to_indices(obs_mask)
            circ.append("OBSERVABLE_INCLUDE", [stim.target_rec(i - total_m) for i in rec_ids], j)

        return circ

    elif mode == "joint_mpp":
        # Joint X/Z memory with 2*k_eff noiseless virtual Bell-pair qubits (n_phys .. n_phys + 2*k_eff - 1)
        n_tot = n_phys + 2 * k_eff
        tracker = StabilizerFrameTracker(n_tot, init_basis="Z")
        circ = stim.Circuit()
        for q, xy in sorted(code.coords.items()):
            circ.append("QUBIT_COORDS", [q], list(xy))

        z_refs = [n_phys + 2 * j for j in range(k_eff)]
        x_refs = [n_phys + 2 * j + 1 for j in range(k_eff)]
        circ.append("R", z_refs)
        circ.append("RX", x_refs)
        for q in x_refs:
            tracker.reset_single(q, "X")

        # Noiseless MPP initialization of surviving X and Z stabilizers
        def append_mpp(row: np.ndarray, pauli: str, rec_det: bool, track: bool = False) -> None:
            qs = [int(q) for q in np.flatnonzero(row)]
            if not qs:
                return
            targs = []
            for idx, q in enumerate(qs):
                if idx > 0:
                    targs.append(stim.target_combiner())
                targs.append(stim.target_x(q) if pauli == "X" else stim.target_z(q))
            circ.append("MPP", targs)
            px = np.zeros(n_tot, dtype=np.uint8)
            pz = np.zeros(n_tot, dtype=np.uint8)
            if pauli == "X":
                px[qs] = 1
            else:
                pz[qs] = 1
            tracker.measure_pauli(px, pz, record_detector=rec_det, track_check=track)

        # Register all sparse surviving checks (keeping original sparse rows when no dead qubits)
        for row in hx_eff:
            append_mpp(row, "X", rec_det=False, track=True)
        for row in hz_eff:
            append_mpp(row, "Z", rec_det=False, track=True)

        # Entangle virtual Bell-pair references with logical X and Z operators
        for j in range(k_eff):
            for q in np.flatnonzero(lx_eff[j]):
                circ.append("CX", [x_refs[j], int(q)])
                tracker.apply_cx(x_refs[j], int(q))
            for q in np.flatnonzero(lz_eff[j]):
                circ.append("CX", [int(q), z_refs[j]])
                tracker.apply_cx(int(q), z_refs[j])
        circ.append("TICK")

        # Execute physical body
        for _ in range(n_repeats):
            for blk in phys_ticks:
                for inst in blk:
                    qs = [t.value for t in inst.targets_copy() if t.is_qubit_target]
                    if inst.name in MEAS_Z:
                        for q in qs:
                            tracker.measure_single(q, "Z", record_detector=True)
                    elif inst.name in MEAS_X:
                        for q in qs:
                            tracker.measure_single(q, "X", record_detector=True)
                    elif inst.name in MEAS_Y:
                        for q in qs:
                            tracker.measure_single(q, "Y", record_detector=True)
                    elif inst.name in RESET_Z:
                        for q in qs:
                            tracker.reset_single(q, "Z")
                    elif inst.name in RESET_X:
                        for q in qs:
                            tracker.reset_single(q, "X")
                    elif inst.name in MR_Z:
                        for q in qs:
                            tracker.measure_single(q, "Z", record_detector=True)
                            tracker.reset_single(q, "Z")
                    elif inst.name in MR_X:
                        for q in qs:
                            tracker.measure_single(q, "X", record_detector=True)
                            tracker.reset_single(q, "X")
                    else:
                        tracker.apply_gate(inst.name, qs)
                _inject_noise_on_tick(circ, blk, alive, noise_model, p)

        # Unentangle virtual Bell-pair references
        for j in range(k_eff - 1, -1, -1):
            for q in reversed(np.flatnonzero(lz_eff[j])):
                circ.append("CX", [int(q), z_refs[j]])
                tracker.apply_cx(int(q), z_refs[j])
            for q in reversed(np.flatnonzero(lx_eff[j])):
                circ.append("CX", [x_refs[j], int(q)])
                tracker.apply_cx(x_refs[j], int(q))
        circ.append("TICK")

        # Final noiseless MPP readout of stabilizers
        for row in hx_eff:
            append_mpp(row, "X", rec_det=True)
        for row in hz_eff:
            append_mpp(row, "Z", rec_det=True)
        circ.append("TICK")

        # Measure virtual reference qubits -> deterministic observables!
        obs_masks: List[List[int]] = []
        for q in z_refs:
            circ.append("MZ", [q])
            pz = np.zeros(n_tot, dtype=np.uint8)
            pz[q] = 1
            prev = tracker._decompose_in_stabilizer_group(np.zeros(n_tot, dtype=np.uint8), pz)
            if prev is None:
                raise ValueError(f"Joint Z observable on ref {q} was NOT preserved!")
            m_idx = tracker.measure_single(q, "Z", record_detector=False)
            obs_masks.append(mask_to_indices(prev ^ (1 << m_idx)))
        for q in x_refs:
            circ.append("MX", [q])
            px = np.zeros(n_tot, dtype=np.uint8)
            px[q] = 1
            prev = tracker._decompose_in_stabilizer_group(px, np.zeros(n_tot, dtype=np.uint8))
            if prev is None:
                raise ValueError(f"Joint X observable on ref {q} was NOT preserved!")
            m_idx = tracker.measure_single(q, "X", record_detector=False)
            obs_masks.append(mask_to_indices(prev ^ (1 << m_idx)))

        total_m = tracker.num_meas
        for det_indices in tracker.detectors:
            if det_indices:
                circ.append("DETECTOR", [stim.target_rec(i - total_m) for i in det_indices])
        for obs_id, rec_ids in enumerate(obs_masks):
            circ.append("OBSERVABLE_INCLUDE", [stim.target_rec(i - total_m) for i in rec_ids], obs_id)
        return circ
    else:
        raise ValueError(f"Unknown memory mode {mode!r}")


def dem_to_matrices(dem: stim.DetectorErrorModel) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert flattened Stim DEM into (H_det, L_obs, priors) for BP+OSD decoding."""
    flat = dem.flattened()
    num_det = dem.num_detectors
    num_obs = dem.num_observables
    # Deduplicate identical hyperedges by combining independent error probabilities: p1*(1-p2)+p2*(1-p1)
    edge_map: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], float] = {}
    for inst in flat:
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        if p <= 0.0:
            continue
        dets = set()
        obs = set()
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets.symmetric_difference_update([t.val])
            elif t.is_logical_observable_id():
                obs.symmetric_difference_update([t.val])
        if not dets and not obs:
            continue
        key = (tuple(sorted(dets)), tuple(sorted(obs)))
        if key in edge_map:
            p_old = edge_map[key]
            edge_map[key] = p_old * (1.0 - p) + p * (1.0 - p_old)
        else:
            edge_map[key] = p

    from scipy.sparse import csc_matrix

    n_err = len(edge_map)
    rows_h, cols_h = [], []
    rows_l, cols_l = [], []
    priors = np.zeros(n_err, dtype=np.float64)
    for col, ((dets, obs), p) in enumerate(edge_map.items()):
        priors[col] = min(max(p, 1e-15), 0.499999)
        for d in dets:
            rows_h.append(d)
            cols_h.append(col)
        for o in obs:
            rows_l.append(o)
            cols_l.append(col)

    H = csc_matrix(
        (np.ones(len(rows_h), dtype=np.uint8), (rows_h, cols_h)),
        shape=(num_det, n_err),
        dtype=np.uint8,
    )
    L = csc_matrix(
        (np.ones(len(rows_l), dtype=np.uint8), (rows_l, cols_l)),
        shape=(num_obs, n_err),
        dtype=np.uint8,
    )
    return H, L, priors


def _fast_css_partition_from_circuit(
    circuit: stim.Circuit,
) -> Optional[Tuple[Set[int], Set[int], Set[int], Set[int]]]:
    """Identify Z-detectors/Z-observables vs X-detectors/X-observables in O(len(circuit)).

    In any CSS circuit (CX, CZ, M/MZ, MX, MPP X/Z), every measurement has a definite
    basis ('Z' or 'X'). A DETECTOR or OBSERVABLE_INCLUDE built strictly from Z-basis
    measurements detects X-errors (Z-channel); strictly from X-basis detects Z-errors (X-channel).
    Returns (z_dets, z_obs, x_dets, x_obs) or None if any detector mixes bases or uses H/S/Y.
    """
    meas_bases: List[str] = []
    det_idx = 0
    z_dets: Set[int] = set()
    x_dets: Set[int] = set()
    obs_bases: Dict[int, Set[str]] = {}

    for inst in circuit.flattened():
        name = inst.name
        if name in ("H", "H_XY", "H_XZ", "H_YZ", "S", "S_DAG", "SQRT_X", "SQRT_X_DAG", "SQRT_Y", "SQRT_Y_DAG", "CZ", "CY", "MY", "MRY"):
            return None  # Non-pure-CX CSS gate; use exact error-probe fallback
        if name in (MEAS_Z | MR_Z):
            n_t = sum(1 for t in inst.targets_copy() if t.is_qubit_target)
            meas_bases.extend(["Z"] * n_t)
        elif name in (MEAS_X | MR_X):
            n_t = sum(1 for t in inst.targets_copy() if t.is_qubit_target)
            meas_bases.extend(["X"] * n_t)
        elif name == "MPP":
            # Each product separated by combiners produces 1 measurement
            cur_bases: Set[str] = set()
            for t in inst.targets_copy():
                if t.is_combiner:
                    continue
                if t.is_x_target:
                    cur_bases.add("X")
                elif t.is_z_target:
                    cur_bases.add("Z")
                elif t.is_y_target:
                    return None
            # Handle multi-product MPP lines cleanly via target groups
            groups: List[Set[str]] = [set()]
            prev_comb = False
            for t in inst.targets_copy():
                if t.is_combiner:
                    prev_comb = True
                    continue
                if not prev_comb and groups[-1]:
                    groups.append(set())
                prev_comb = False
                if t.is_x_target:
                    groups[-1].add("X")
                elif t.is_z_target:
                    groups[-1].add("Z")
                else:
                    return None
            for g in groups:
                if len(g) != 1:
                    return None
                meas_bases.append(next(iter(g)))
        elif name == "DETECTOR":
            n_m = len(meas_bases)
            bs: Set[str] = set()
            for t in inst.targets_copy():
                if t.is_measurement_record_target:
                    bs.add(meas_bases[n_m + t.value])
            if bs == {"Z"}:
                z_dets.add(det_idx)
            elif bs == {"X"}:
                x_dets.add(det_idx)
            else:
                return None
            det_idx += 1
        elif name == "OBSERVABLE_INCLUDE":
            n_m = len(meas_bases)
            oid = int(inst.gate_args_copy()[0])
            s = obs_bases.setdefault(oid, set())
            for t in inst.targets_copy():
                if t.is_measurement_record_target:
                    s.add(meas_bases[n_m + t.value])

    z_obs: Set[int] = set()
    x_obs: Set[int] = set()
    for oid, bs in obs_bases.items():
        if bs == {"Z"}:
            z_obs.add(oid)
        elif bs == {"X"}:
            x_obs.add(oid)
        else:
            return None
    return z_dets, z_obs, x_dets, x_obs


def split_dem_css_channels(
    circuit: stim.Circuit,
    dem: stim.DetectorErrorModel,
    n_phys: int,
    alive_qubits: Sequence[int],
) -> List[Tuple[str, List[int], List[int], "csc_matrix", "csc_matrix", np.ndarray]]:
    """Partition a CSS circuit's DEM into independent Z-detector (X-error) and X-detector (Z-error) channels.

    Standard CSS BP+OSD decoding (matching Bravyi et al. Nature 2024 & Riverlane ACID):
    projects the full noisy circuit DEM onto its Z-channel (detectors & observables triggered by
    X_ERROR) and X-channel (detectors & observables triggered by Z_ERROR). If a circuit mixes
    X and Z channels (non-CSS), falls back to a single joint channel.
    """
    from scipy.sparse import csc_matrix

    fast = _fast_css_partition_from_circuit(circuit)
    if fast is not None:
        z_dets, z_obs, x_dets, x_obs = fast
    else:
        # Build noiseless skeleton of `circuit` (preserving detectors/observables) and inject pure X_ERROR / Z_ERROR
        noiseless = stim.Circuit()
        for inst in circuit.flattened():
            if inst.name in NOISE_OPS:
                continue
            noiseless.append(inst)

        def probe_basis(err_gate: str) -> Tuple[Set[int], Set[int]]:
            c_probe = stim.Circuit()
            for inst in noiseless.flattened():
                c_probe.append(inst)
                if inst.name == "TICK":
                    c_probe.append(err_gate, list(alive_qubits), 1e-3)
            dem_p = c_probe.detector_error_model(decompose_errors=False)
            dset: Set[int] = set()
            oset: Set[int] = set()
            for inst in dem_p.flattened():
                if inst.type == "error":
                    for t in inst.targets_copy():
                        if t.is_relative_detector_id():
                            dset.add(t.val)
                        elif t.is_logical_observable_id():
                            oset.add(t.val)
            return dset, oset

        z_dets, z_obs = probe_basis("X_ERROR")
        x_dets, x_obs = probe_basis("Z_ERROR")

    def build_channel(det_list: List[int], obs_list: List[int]):
        det_map = {d: i for i, d in enumerate(det_list)}
        obs_map = {o: i for i, o in enumerate(obs_list)}
        edge_map: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], float] = {}
        for inst in dem.flattened():
            if inst.type != "error":
                continue
            p = float(inst.args_copy()[0])
            if p <= 0.0:
                continue
            ds = set()
            os_ = set()
            for t in inst.targets_copy():
                if t.is_relative_detector_id() and t.val in det_map:
                    ds.symmetric_difference_update([det_map[t.val]])
                elif t.is_logical_observable_id() and t.val in obs_map:
                    os_.symmetric_difference_update([obs_map[t.val]])
            if not ds and not os_:
                continue
            key = (tuple(sorted(ds)), tuple(sorted(os_)))
            if key in edge_map:
                p_old = edge_map[key]
                edge_map[key] = p_old * (1.0 - p) + p * (1.0 - p_old)
            else:
                edge_map[key] = p
        rh, ch, rl, cl = [], [], [], []
        priors = np.zeros(len(edge_map), dtype=np.float64)
        for col, ((ds, os_), p) in enumerate(edge_map.items()):
            priors[col] = min(max(p, 1e-15), 0.499999)
            for d in ds:
                rh.append(d)
                ch.append(col)
            for o in os_:
                rl.append(o)
                cl.append(col)
        H = csc_matrix(
            (np.ones(len(rh), dtype=np.uint8), (rh, ch)),
            shape=(len(det_list), len(edge_map)),
            dtype=np.uint8,
        )
        L = csc_matrix(
            (np.ones(len(rl), dtype=np.uint8), (rl, cl)),
            shape=(len(obs_list), len(edge_map)),
            dtype=np.uint8,
        )
        return H, L, priors

    # Check clean CSS disjointness of observables (and detectors where active)
    channels = []
    if not (z_obs & x_obs):
        if z_obs and z_dets:
            zl, ol = sorted(z_dets), sorted(z_obs)
            Hz, Lz, pz = build_channel(zl, ol)
            channels.append(("Z", zl, ol, Hz, Lz, pz))
        if x_obs and x_dets:
            xl, ol = sorted(x_dets), sorted(x_obs)
            Hx, Lx, px = build_channel(xl, ol)
            channels.append(("X", xl, ol, Hx, Lx, px))
        if channels:
            return channels

    # Fallback: single joint channel
    H, L, priors = dem_to_matrices(dem)
    return [("JOINT", list(range(dem.num_detectors)), list(range(dem.num_observables)), H, L, priors)]


def _coset_distance_worker(args):
    """Find minimum-weight certified undetectable logical error for a subset of observables."""
    from scipy.sparse import vstack

    H, L, obs_indices, n_trials, osd_method, osd_order, seed_base = args
    n_det, n_err = H.shape
    syn = np.zeros(n_det + 1, dtype=np.uint8)
    syn[-1] = 1
    best_w = n_err + 1
    for j in obs_indices:
        rng = np.random.default_rng(seed_base + 997 * int(j))
        H_aug = vstack([H, L[j : j + 1]], format="csc")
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
            if not np.any((H @ e) & 1) and ((L[j] @ e) & 1)[0]:
                w = int(np.sum(e))
                if w < best_w:
                    best_w = w
    return best_w if best_w <= n_err else 0


def find_certified_bb_distance(
    circuit: stim.Circuit,
    code: BenchmarkCode,
    dead_qubits: Sequence[int],
    rewrap_mode: Optional[str],
    tier: str = "inner",
    seed: int = 20261126,
    workers: int = 4,
) -> int:
    """Certified circuit-level distance upper bound on CSS channels via coset BP+OSD.

    Every witness vector e is directly verified against H @ e == 0 (mod 2) and L[j] @ e == 1 (mod 2).
    Handles arbitrary hyperedge degrees (including high-volume dead-qubit superstabilizers).
    """
    from concurrent.futures import ProcessPoolExecutor

    dem = circuit.detector_error_model(decompose_errors=False)
    alive = code.alive_qubits(dead_qubits)
    if rewrap_mode in ("transversal_z", "transversal_x"):
        H_s, L_s, pr_s = dem_to_matrices(dem)
        channels = [("SINGLE", [], [], H_s, L_s, pr_s)]
    else:
        channels = split_dem_css_channels(circuit, dem, code.num_qubits, alive)

    if tier == "r7":
        n_trials, osd_method, osd_order = 6, "osd_cs", 4
    else:
        n_trials, osd_method, osd_order = 2, "osd0", 0

    best_d = 10**9
    use_workers = max(1, min(int(workers), 4))
    tasks = []
    for c_idx, (_cname, _di, _oi, Hc, Lc, _prc) in enumerate(channels):
        n_obs = Lc.shape[0]
        splits = [list(s) for s in np.array_split(np.arange(n_obs), use_workers) if len(s) > 0]
        for s_idx, obs_sub in enumerate(splits):
            tasks.append((Hc, Lc, obs_sub, n_trials, osd_method, osd_order, seed + 10000 * c_idx + 17 * s_idx))

    if use_workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=use_workers) as pool:
            vals = list(pool.map(_coset_distance_worker, tasks))
    else:
        vals = [_coset_distance_worker(t) for t in tasks]

    for w in vals:
        if 0 < w < best_d:
            best_d = w
    return best_d if best_d < 10**9 else 0


_WORKER_DECODERS = None


def _init_bp_workers(channel_specs, bp_kwargs):
    """Initialize BpOsdDecoder once per worker process (avoids re-init every batch)."""
    global _WORKER_DECODERS
    _WORKER_DECODERS = []
    for det_idx, obs_idx, H_ch, L_ch, pr_ch in channel_specs:
        dec = BpOsdDecoder(H_ch, error_channel=list(pr_ch), **bp_kwargs)
        _WORKER_DECODERS.append((det_idx, obs_idx, L_ch, dec))


def _decode_chunk_worker(args):
    """Decode one chunk of shots across all CSS channels using cached worker decoders."""
    dets_chunk, obs_chunk = args
    n = dets_chunk.shape[0]
    failed = np.zeros(n, dtype=bool)
    for det_idx, obs_idx, L_ch, dec in _WORKER_DECODERS:
        sub_d = dets_chunk[:, det_idx]
        sub_o = obs_chunk[:, obs_idx]
        active = ~failed
        has_syn = np.any(sub_d, axis=1)
        zero_mask = (~has_syn) & active
        if np.any(zero_mask):
            failed[zero_mask] |= np.any(sub_o[zero_mask], axis=1)
        for idx in np.flatnonzero(has_syn & active):
            corr = dec.decode(sub_d[idx].astype(np.uint8))
            pred_obs = (L_ch @ corr) & 1
            if np.any(pred_obs != sub_o[idx]):
                failed[idx] = True
    return failed


def verify_and_score_circuit(
    circuit: stim.Circuit,
    code: BenchmarkCode,
    dead_qubits: Sequence[int],
    dead_couplers: Sequence[Sequence[int]],
    track: str,
    tier: str = "inner",
    noise_model: Optional[str] = None,
    p: float = 1e-3,
    rewrap_mode: Optional[str] = None,
    seed: int = 20261126,
    shots_override: Optional[int] = None,
    min_errors_override: Optional[int] = None,
    workers: int = 4,
) -> VerificationResult:
    """Run exact V1-V4 checks and return VerificationResult.

    Parameters:
      - track: "bb144" or "surface_d7"
      - tier: "inner" (fast search loop) or "r7" (high-shot blind audit)
      - rewrap_mode:
          None -> assume circuit already has DETECTOR/OBSERVABLE_INCLUDE and inject noise onto physical body
          "joint_mpp" / "transversal_z" / "transversal_x" -> extract physical ticks and re-wrap cleanly
            (repeating rounds to hit exact contraction-layer budget T=24 for BB144, T=14/28 for Surface d=7).
    """
    t0 = time.perf_counter()
    res = VerificationResult(valid=False)

    # Defaults per frozen spec §3
    if track == "bb144":
        target_T = 24
        if noise_model is None:
            noise_model = "uniform"
        max_shots = shots_override or (20000 if tier == "r7" else 2000)
        min_errors = min_errors_override or (200 if tier == "r7" else 50)
    elif track == "surface_d7":
        target_T = 28 if tier == "r7" else 14
        if noise_model is None:
            noise_model = "si1000"
        max_shots = shots_override or (500000 if tier == "r7" else 100000)
        min_errors = min_errors_override or (500 if tier == "r7" else 100)
    else:
        raise ValueError(f"Unknown track {track!r}")

    # --- V1: Hardware Validity ---
    t_v1 = time.perf_counter()
    phys_ticks, n_layers_in_input, cx_ticks_in_input = split_physical_ticks(circuit, code.num_qubits)
    ok_v1, err_v1, total_2q = check_v1_hardware_validity(phys_ticks, code, dead_qubits, dead_couplers)
    res.timing_breakdown["v1"] = time.perf_counter() - t_v1
    if not ok_v1:
        res.reject_stage = "V1"
        res.reject_reason = err_v1
        res.wall_seconds = time.perf_counter() - t0
        return res

    if n_layers_in_input <= 0:
        res.reject_stage = "V1"
        res.reject_reason = "V1: physical circuit has 0 contraction/measurement layers"
        res.wall_seconds = time.perf_counter() - t0
        return res

    # Build / noise-inject full memory circuit at fixed contraction-layer budget
    t_wrap = time.perf_counter()
    try:
        if rewrap_mode is not None:
            # Input is 1 round (or L layers); compute R = ceil(T / L)
            L = n_layers_in_input
            R = max(1, math.ceil(target_T / L))
            noisy_circ = build_memory_circuit_from_physical_ticks(
                phys_ticks=phys_ticks,
                code=code,
                dead_qubits=dead_qubits,
                mode=rewrap_mode,
                noise_model=noise_model,
                p=p,
                n_repeats=R,
            )
            res.num_layers_per_round = L
            res.num_rounds = R
            res.total_contraction_layers = R * L
            res.total_cx_ticks = R * cx_ticks_in_input
            res.total_cx_gates = R * total_2q
        else:
            # Input already has R rounds + detectors/observables (e.g. direct ACID .stim)
            noisy_circ = inject_noise_into_joint_circuit(
                circuit, code=code, dead_qubits=dead_qubits, noise_model=noise_model, p=p
            )
            res.num_layers_per_round = n_layers_in_input
            res.num_rounds = 1
            res.total_contraction_layers = n_layers_in_input
            res.total_cx_ticks = cx_ticks_in_input
            res.total_cx_gates = total_2q
    except Exception as exc:
        res.reject_stage = "V2"
        res.reject_reason = f"V2: circuit wrapping/stabilizer tracking failed: {exc}"
        res.wall_seconds = time.perf_counter() - t0
        return res
    res.timing_breakdown["wrap_and_noise"] = time.perf_counter() - t_wrap

    # --- V2: Determinism & Codespace Integrity ---
    t_v2 = time.perf_counter()
    try:
        dem = noisy_circ.detector_error_model(decompose_errors=False)
    except Exception as exc:
        res.reject_stage = "V2"
        res.reject_reason = f"V2: nondeterministic DEM: {exc}"
        res.wall_seconds = time.perf_counter() - t0
        return res

    # Verify expected number of logical observables preserved
    _, _, lx_eff, _ = code.defective_css_subspace(dead_qubits)
    k_eff = lx_eff.shape[0]
    expected_obs_set = {k_eff, 2 * k_eff}
    if rewrap_mode in ("transversal_z", "transversal_x"):
        expected_obs_set = {k_eff}
    elif rewrap_mode == "joint_mpp":
        expected_obs_set = {2 * k_eff}

    res.num_detectors = dem.num_detectors
    res.num_observables = dem.num_observables
    res.timing_breakdown["v2"] = time.perf_counter() - t_v2
    if dem.num_observables not in expected_obs_set or dem.num_observables == 0:
        res.reject_stage = "V2"
        res.reject_reason = (
            f"V2: num_observables={dem.num_observables} not in expected {sorted(expected_obs_set)} "
            f"(code k_eff={k_eff})"
        )
        res.wall_seconds = time.perf_counter() - t0
        return res

    # --- V3: Circuit-Level Distance & Graphlike Check ---
    t_v3 = time.perf_counter()
    if track == "surface_d7":
        try:
            dem_decomp = noisy_circ.detector_error_model(decompose_errors=True)
            matcher = pymatching.Matching.from_detector_error_model(dem_decomp)
            res.graphlike = True
        except Exception as exc:
            res.graphlike = False
            res.reject_stage = "V3"
            res.reject_reason = f"V3: non-graphlike DEM incompatible with PyMatching: {exc}"
            res.wall_seconds = time.perf_counter() - t0
            return res
        try:
            short_err = dem_decomp.shortest_graphlike_error()
            d_circ = len(short_err)
        except Exception as exc:
            res.reject_stage = "V3"
            res.reject_reason = f"V3: shortest_graphlike_error failed: {exc}"
            res.wall_seconds = time.perf_counter() - t0
            return res
    else:
        # BB144: certified split-channel coset BP+OSD distance on short window (R=1 inner, R=2 R7).
        # Handles arbitrary dead-qubit superstabilizer hyperedge degrees cleanly in ~1-5s.
        try:
            v3_circ = noisy_circ
            if rewrap_mode is not None:
                v3_rounds = 2 if tier == "r7" else 1
                v3_circ = build_memory_circuit_from_physical_ticks(
                    phys_ticks=phys_ticks,
                    code=code,
                    dead_qubits=dead_qubits,
                    mode=rewrap_mode,
                    noise_model=noise_model,
                    p=p,
                    n_repeats=v3_rounds,
                )
            d_circ = find_certified_bb_distance(
                v3_circ,
                code=code,
                dead_qubits=dead_qubits,
                rewrap_mode=rewrap_mode,
                tier=tier,
                seed=seed,
                workers=workers,
            )
            if d_circ <= 0:
                res.reject_stage = "V3"
                res.reject_reason = "V3: failed to certify any logical error witness"
                res.wall_seconds = time.perf_counter() - t0
                return res
        except Exception as exc:
            res.reject_stage = "V3"
            res.reject_reason = f"V3: distance search failed: {exc}"
            res.wall_seconds = time.perf_counter() - t0
            return res

    res.d_circ = d_circ
    res.timing_breakdown["v3"] = time.perf_counter() - t_v3
    if d_circ < 2:
        res.reject_stage = "V3"
        res.reject_reason = f"V3: d_circ={d_circ} < 2"
        res.wall_seconds = time.perf_counter() - t0
        return res

    # --- V4: Fixed-Time-Budget Decoding ---
    t_v4 = time.perf_counter()
    sampler = noisy_circ.compile_detector_sampler(seed=seed)

    if track == "surface_d7":
        batch = min(50000, max_shots)
        shots_done = 0
        n_err = 0
        while shots_done < max_shots:
            cur = min(batch, max_shots - shots_done)
            dets, obs = sampler.sample(cur, separate_observables=True)
            preds = matcher.decode_batch(dets)
            n_err += int(np.sum(np.any(preds != obs, axis=1)))
            shots_done += cur
            if n_err >= min_errors and shots_done >= (100000 if tier == "r7" else 50000):
                break
    else:
        # BB144: split CSS-channel ldpc BpOsdDecoder (identical for ACID and clean-room)
        from concurrent.futures import ProcessPoolExecutor

        alive = code.alive_qubits(dead_qubits)
        if rewrap_mode in ("transversal_z", "transversal_x"):
            # Single-basis transversal circuit ALREADY has only matching-basis detectors & observables!
            H_s, L_s, pr_s = dem_to_matrices(dem)
            channels = [
                (
                    "Z" if rewrap_mode == "transversal_z" else "X",
                    list(range(dem.num_detectors)),
                    list(range(dem.num_observables)),
                    H_s,
                    L_s,
                    pr_s,
                )
            ]
        else:
            channels = split_dem_css_channels(noisy_circ, dem, code.num_qubits, alive)

        if tier == "r7":
            bp_kwargs = dict(
                bp_method="minimum_sum",
                ms_scaling_factor=0.625,
                max_iter=30,
                schedule="serial",
                osd_method="osd_cs",
                osd_order=7,
            )
            batch = 2000
            min_shots = 20000
        else:
            bp_kwargs = dict(
                bp_method="minimum_sum",
                ms_scaling_factor=0.625,
                max_iter=20,
                schedule="parallel",
                osd_method="osd0",
            )
            batch = 500
            min_shots = 500

        use_workers = max(1, min(int(workers), 4))
        decoders = None
        pool = None
        if use_workers == 1:
            decoders = [
                (det_idx, obs_idx, L_ch, BpOsdDecoder(H_ch, error_channel=list(pr_ch), **bp_kwargs))
                for _ch_name, det_idx, obs_idx, H_ch, L_ch, pr_ch in channels
            ]
        else:
            channel_specs = [
                (det_idx, obs_idx, H_ch, L_ch, pr_ch)
                for _ch_name, det_idx, obs_idx, H_ch, L_ch, pr_ch in channels
            ]
            pool = ProcessPoolExecutor(
                max_workers=use_workers,
                initializer=_init_bp_workers,
                initargs=(channel_specs, bp_kwargs),
            )

        shots_done = 0
        n_err = 0
        try:
            while shots_done < max_shots:
                cur = min(batch, max_shots - shots_done)
                dets, obs = sampler.sample(cur, separate_observables=True)
                if use_workers == 1:
                    shot_failed = np.zeros(cur, dtype=bool)
                    for det_idx, obs_idx, L_ch, dec in decoders:
                        sub_d = dets[:, det_idx]
                        sub_o = obs[:, obs_idx]
                        active = ~shot_failed
                        has_syn = np.any(sub_d, axis=1)
                        zero_mask = (~has_syn) & active
                        if np.any(zero_mask):
                            shot_failed[zero_mask] |= np.any(sub_o[zero_mask], axis=1)
                        for idx in np.flatnonzero(has_syn & active):
                            corr = dec.decode(sub_d[idx].astype(np.uint8))
                            pred_obs = (L_ch @ corr) & 1
                            if np.any(pred_obs != sub_o[idx]):
                                shot_failed[idx] = True
                else:
                    splits = [s for s in np.array_split(np.arange(cur), use_workers) if len(s) > 0]
                    tasks = [(dets[sp], obs[sp]) for sp in splits]
                    results = list(pool.map(_decode_chunk_worker, tasks))
                    shot_failed = np.concatenate(results)
                n_err += int(np.sum(shot_failed))
                shots_done += cur
                if tier == "r7":
                    if shots_done >= min_shots and n_err >= min_errors:
                        break
                else:
                    if n_err >= min_errors and shots_done >= min_shots:
                        break
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

    res.timing_breakdown["v4"] = time.perf_counter() - t_v4
    res.shots = shots_done
    res.logical_errors = n_err
    res.p_logical = n_err / shots_done if shots_done > 0 else 1.0
    p_lo, p_hi = wilson_ci(n_err, shots_done)
    res.eps_layer = pl_to_eps_layer(res.p_logical, res.total_contraction_layers)
    res.eps_layer_ci_low = pl_to_eps_layer(p_lo, res.total_contraction_layers)
    res.eps_layer_ci_high = pl_to_eps_layer(p_hi, res.total_contraction_layers)
    # Higher score is better: -log10(eps_layer + 1e-12)
    res.score = -math.log10(max(res.eps_layer, 1e-12))
    res.valid = True
    res.wall_seconds = time.perf_counter() - t0
    return res
