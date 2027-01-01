"""Memory-circuit wrapper and V1-V4 verifier used for the reported evaluation.

Wraps a compiled syndrome-extraction cycle (its physical ticks) into a multi-round memory
experiment with detectors, logical observables, and circuit-level noise, then runs V1-V4
verification checks. It extends `verifier.py` (which `compiler.py` imports unchanged).
External circuits and circuits from `compiler.py` are treated identically, with zero
external compiler imports.

Noise models: `uniform`, `si1000`, and `riverlane_no_idle` (zero idle noise, as in
arXiv:2512.01943 §C).

Extensions relative to `verifier.py`:
  - Dressed-coset logical observables: in `transversal_z` / `transversal_x`, logical
    observables are resolved against the full dressed logical coset via exact GF(2)
    instead of a single bare representative, avoiding false rejections of valid circuits.
  - Sparse frame tracking for multi-round `StabilizerFrameTracker` detectors (applied
    identically to every compiler):
      1. Age-and-weight-aware `(age + 16*w, w)` selection between tracked checks (`TX/TZ`)
         and the current tableau (`DX/DZ`), min-cost pivot in `_project_random`, and
         max-cost eviction in `_refresh_deterministic` / `reset_single`.
      2. Exact virtual-MR Pauli-frame tracking for measurement-only (`m_only`) bodies:
         body `M`/`MX` are promoted to `MR`/`MRX` only inside the noiseless tracker build,
         rewritten back with `normalize_to_m_only`, and `m_only` noise is then added with
         zero reset gates and zero reset noise.
      3. Exact chronological lower-triangular GF(2) reduction of heavy detectors
         (`bit_count > 10`), preserving the detector parity subspace and every
         light/graphlike detector.
  - Single-circuit native exports (`n_repeats=1`) are supported across all tracks
    (`rewrap_mode=None`, `joint_mpp`, `transversal_z`, `transversal_x`) without doubling
    V3 distance rounds when `R == 1`.
  - `eps_layer` is the primary logical-error metric; `ticks_per_layer` and
    `total_physical_ticks` are reported as the speed cost; `eps_tick` is never computed
    or reported under `riverlane_no_idle`.
  - Matched `surface_decoder="bposd"` (`osd_cs-7`) and `shot_cap_hit` reporting.
  - Final-boundary completion in `transversal_z` / `transversal_x` only
    (`track_init_dep=True`; `joint_mpp` output is unchanged). The wrapper tracks which
    stabilizers depend on the initial `R`/`RX` preparation. Before the final transversal
    `M`/`MX` readout, it appends a minimal-weight sparse basis of the remaining pure-basis
    stabilizers that do not depend on that preparation. Because these hold for every input
    state, they cannot leak a logical observable or turn an unmeasured gauge or isolated
    idle qubit into a full-history detector. See PROVENANCE.md for the SI1000 wrapper
    update history.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pymatching
import stim
from ldpc import BpOsdDecoder

from circuit_conventions import normalize_to_m_only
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
    total_physical_ticks: int = 0
    ticks_per_layer: float = 0.0
    total_cx_ticks: int = 0
    total_cx_gates: int = 0
    num_detectors: int = 0
    num_observables: int = 0
    d_circ: int = 0
    graphlike: Optional[bool] = None
    shots: int = 0
    logical_errors: int = 0
    shot_cap_hit: bool = False
    p_logical: float = 1.0
    eps_layer: float = 1.0
    eps_layer_ci_low: float = 1.0
    eps_layer_ci_high: float = 1.0
    eps_tick: Optional[float] = None
    eps_tick_ci_low: Optional[float] = None
    eps_tick_ci_high: Optional[float] = None
    score: float = float("-inf")
    noise_model_used: str = ""
    p_used: float = 0.0
    surface_decoder_used: str = ""
    coset_fallback_used: bool = False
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
    """Append one physical TICK with uniform, SI1000, or riverlane_no_idle circuit-level noise."""
    if p <= 0.0 or noise_model == "noiseless":
        for inst in blk:
            out.append(inst)
        out.append("TICK")
        return

    if noise_model == "si1000":
        p_1q = p / 10.0
        p_2q = p
        p_meas = 5.0 * p
        p_reset = 2.0 * p
        p_idle_gate = p / 10.0
        p_idle_meas = 2.0 * p
    elif noise_model == "uniform":
        p_1q = p
        p_2q = p
        p_meas = p
        p_reset = p
        p_idle_gate = p
        p_idle_meas = p
    elif noise_model == "riverlane_no_idle":
        # Exact arXiv:2512.01943 §C paper noise model: 1Q/2Q gate depolarizing + reset/meas flip at p,
        # strictly ZERO idle depolarizing on untouched qubits.
        p_1q = p
        p_2q = p
        p_meas = p
        p_reset = p
        p_idle_gate = 0.0
        p_idle_meas = 0.0
    else:
        raise ValueError(
            f"Unknown noise_model {noise_model!r}; expected 'uniform', 'si1000', 'riverlane_no_idle', or 'noiseless'"
        )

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

    # Idle errors on untouched alive physical qubits (strictly omitted when p_idle == 0.0)
    idle = [q for q in alive_qubits if q not in active]
    p_idle = p_idle_meas if has_meas_or_reset else p_idle_gate
    if idle and p_idle > 0.0:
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

    def __init__(self, n_qubits: int, init_basis: str = "Z", track_init_dep: bool = False) -> None:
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
        self.track_init_dep: bool = bool(track_init_dep)
        self.init_deps: List[int] = [1 << q for q in range(n_qubits)] if self.track_init_dep else []
        self.init_det_deps: List[Tuple[int, int]] = []
        self.num_meas: int = 0
        self.detectors: List[List[int]] = []

        # Sparse canonical check tracker (kept strictly sparse, never scrambled)
        self.TX = np.zeros((0, n_qubits), dtype=np.uint8)
        self.TZ = np.zeros((0, n_qubits), dtype=np.uint8)
        self.tmasks: List[int] = []
        self.tinit_deps: List[int] = []
        self.tvalid: List[bool] = []
        self._t_weight: Optional[np.ndarray] = None

    def register_tracked_check(self, px: np.ndarray, pz: np.ndarray, mask: int, init_dep: int = 0) -> None:
        """Register a known sparse stabilizer check with its current parity mask."""
        px_row = (np.asarray(px, dtype=np.uint8) & 1)[None, :]
        pz_row = (np.asarray(pz, dtype=np.uint8) & 1)[None, :]
        self.TX = np.vstack([self.TX, px_row]) if self.TX.size else px_row.copy()
        self.TZ = np.vstack([self.TZ, pz_row]) if self.TZ.size else pz_row.copy()
        self.tmasks.append(mask)
        if self.track_init_dep:
            self.tinit_deps.append(int(init_dep))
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

    @staticmethod
    def _mask_cost(mask: int, cur_m: int) -> Tuple[int, int]:
        """Score a candidate detector parity mask by recency (age from earliest bit) + Hamming weight.

        A zero mask (no measurement bits) traces back to t = 0 init/reset (age = cur_m), preventing
        t = 0 references from beating fresh single-round tracked checks while still letting fresh
        reset/current-round tableau decompositions beat stale multi-round accumulated masks.
        """
        if mask == 0:
            return (cur_m, 0)
        lo = (mask & -mask).bit_length() - 1
        age = max(0, cur_m - lo)
        w = mask.bit_count()
        return (age + 64 * w, w)

    def _decompose_in_stabilizer_group(self, px: np.ndarray, pz: np.ndarray) -> Optional[int]:
        if np.any((self.SX @ pz + self.SZ @ px) & 1):
            return None
        cur_m = self.num_meas
        tx_m: Optional[int] = None
        if self.TX.shape[0]:
            for idx in range(self.TX.shape[0]):
                if self.tvalid[idx] and np.array_equal(self.TX[idx], px) and np.array_equal(self.TZ[idx], pz):
                    cand = self.tmasks[idx]
                    if tx_m is None or self._mask_cost(cand, cur_m) < self._mask_cost(tx_m, cur_m):
                        tx_m = cand
        coeff = (self.DX @ pz + self.DZ @ px) & 1
        dx_m = 0
        for idx in np.flatnonzero(coeff):
            dx_m ^= self.masks[int(idx)]
        if tx_m is None:
            return dx_m
        return tx_m if self._mask_cost(tx_m, cur_m) <= self._mask_cost(dx_m, cur_m) else dx_m

    def _decompose_in_stabilizer_group_with_dep(
        self, px: np.ndarray, pz: np.ndarray, prefer_zero_dep: bool = False
    ) -> Optional[Tuple[int, int]]:
        if not self.track_init_dep:
            m = self._decompose_in_stabilizer_group(px, pz)
            return None if m is None else (m, 0)
        if np.any((self.SX @ pz + self.SZ @ px) & 1):
            return None
        cur_m = self.num_meas
        tx_m: Optional[int] = None
        tx_d: int = 0
        tx_m0: Optional[int] = None
        if self.TX.shape[0]:
            for idx in range(self.TX.shape[0]):
                if self.tvalid[idx] and np.array_equal(self.TX[idx], px) and np.array_equal(self.TZ[idx], pz):
                    cand = self.tmasks[idx]
                    cdep = self.tinit_deps[idx]
                    if tx_m is None or self._mask_cost(cand, cur_m) < self._mask_cost(tx_m, cur_m):
                        tx_m = cand
                        tx_d = cdep
                    if cdep == 0 and (tx_m0 is None or self._mask_cost(cand, cur_m) < self._mask_cost(tx_m0, cur_m)):
                        tx_m0 = cand
        coeff = (self.DX @ pz + self.DZ @ px) & 1
        dx_m = 0
        dx_d = 0
        for idx in np.flatnonzero(coeff):
            ii = int(idx)
            dx_m ^= self.masks[ii]
            dx_d ^= self.init_deps[ii]
        if prefer_zero_dep:
            if tx_m0 is not None and dx_d == 0:
                return (tx_m0, 0) if self._mask_cost(tx_m0, cur_m) <= self._mask_cost(dx_m, cur_m) else (dx_m, 0)
            if tx_m0 is not None:
                return (tx_m0, 0)
            if dx_d == 0:
                return (dx_m, 0)
        if tx_m is None:
            return (dx_m, dx_d)
        return (tx_m, tx_d) if self._mask_cost(tx_m, cur_m) <= self._mask_cost(dx_m, cur_m) else (dx_m, dx_d)

    def _project_random(
        self, px: np.ndarray, pz: np.ndarray, anticomm: np.ndarray, new_mask: int
    ) -> None:
        p = int(
            min(
                anticomm,
                key=lambda idx: (
                    self.masks[int(idx)].bit_count(),
                    int(self.SX[int(idx)].sum() + self.SZ[int(idx)].sum()),
                ),
            )
        )
        sp_x = self.SX[p].copy()
        sp_z = self.SZ[p].copy()
        sp_mask = self.masks[p]
        sp_dep = self.init_deps[p] if self.track_init_dep else 0
        for idx in anticomm:
            ii = int(idx)
            if ii == p:
                continue
            self.SX[ii] ^= sp_x
            self.SZ[ii] ^= sp_z
            self.masks[ii] ^= sp_mask
            if self.track_init_dep:
                self.init_deps[ii] ^= sp_dep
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
        if self.track_init_dep:
            self.init_deps[p] = 0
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
            if self.track_init_dep:
                self.init_deps[int(coeff[0])] = 0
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
        if self.track_init_dep:
            self.init_deps[p] = 0

    def _find_exact_tracked_single(self, q: int, basis: str) -> Optional[int]:
        """Return index of the sparsest/freshest valid tracked check equal to Z_q or X_q, else None."""
        if not self.TX.shape[0]:
            return None
        cur_m = self.num_meas
        best_ii: Optional[int] = None
        best_cost: Optional[Tuple[int, int]] = None
        if basis == "Z":
            cands = np.flatnonzero(self.TZ[:, q] & (1 - self.TX[:, q]))
            for idx in cands:
                ii = int(idx)
                if not self.tvalid[ii]:
                    continue
                if int(self.TZ[ii].sum()) == 1 and int(self.TX[ii].sum()) == 0:
                    c = self._mask_cost(self.tmasks[ii], cur_m)
                    if best_cost is None or c < best_cost:
                        best_cost = c
                        best_ii = ii
        elif basis == "X":
            cands = np.flatnonzero(self.TX[:, q] & (1 - self.TZ[:, q]))
            for idx in cands:
                ii = int(idx)
                if not self.tvalid[ii]:
                    continue
                if int(self.TX[ii].sum()) == 1 and int(self.TZ[ii].sum()) == 0:
                    c = self._mask_cost(self.tmasks[ii], cur_m)
                    if best_cost is None or c < best_cost:
                        best_cost = c
                        best_ii = ii
        return best_ii

    def measure_pauli(
        self, px: np.ndarray, pz: np.ndarray, record_detector: bool = True, track_check: bool = False
    ) -> int:
        m_idx = self.num_meas
        self.num_meas += 1
        anticomm = np.flatnonzero((self.SX @ pz + self.SZ @ px) & 1)
        if len(anticomm) == 0:
            # Compare sparsest/freshest tracked check against current tableau decomposition
            tx_m: Optional[int] = None
            matched_t: Optional[int] = None
            if self.TX.shape[0]:
                for idx in range(self.TX.shape[0]):
                    if self.tvalid[idx] and np.array_equal(self.TX[idx], px) and np.array_equal(self.TZ[idx], pz):
                        cand = self.tmasks[idx]
                        if tx_m is None or self._mask_cost(cand, m_idx) < self._mask_cost(tx_m, m_idx):
                            tx_m = cand
                            matched_t = idx
            coeff = np.flatnonzero((self.DX @ pz + self.DZ @ px) & 1)
            dx_m = 0
            dx_d = 0
            for idx in coeff:
                ii = int(idx)
                dx_m ^= self.masks[ii]
                if self.track_init_dep:
                    dx_d ^= self.init_deps[ii]
            if tx_m is not None and self._mask_cost(tx_m, m_idx) <= self._mask_cost(dx_m, m_idx):
                prev_mask = tx_m
                prev_dep = self.tinit_deps[matched_t] if (self.track_init_dep and matched_t is not None) else 0
            else:
                prev_mask = dx_m
                prev_dep = dx_d
            if record_detector:
                det_mask = prev_mask ^ (1 << m_idx)
                self.detectors.append(mask_to_indices(det_mask))
                if self.track_init_dep and prev_dep:
                    self.init_det_deps.append((prev_dep, det_mask))
            if matched_t is not None:
                self.tmasks[matched_t] = 1 << m_idx
                if self.track_init_dep:
                    self.tinit_deps[matched_t] = 0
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
                dx_m = 0
                dx_d = 0
                for idx in coeff:
                    ii = int(idx)
                    dx_m ^= self.masks[ii]
                    if self.track_init_dep:
                        dx_d ^= self.init_deps[ii]
                if matched_t is not None:
                    tx_m = self.tmasks[matched_t]
                    if tx_m.bit_count() <= 4 or self._mask_cost(tx_m, m_idx) <= self._mask_cost(dx_m, m_idx):
                        prev_mask = tx_m
                        prev_dep = self.tinit_deps[matched_t] if self.track_init_dep else 0
                    else:
                        prev_mask = dx_m
                        prev_dep = dx_d
                    self.tmasks[matched_t] = 1 << m_idx
                    if self.track_init_dep:
                        self.tinit_deps[matched_t] = 0
                else:
                    prev_mask = dx_m
                    prev_dep = dx_d
                    # Register this single-qubit contracted stabilizer so future rounds match it directly!
                    self.register_tracked_check(px, pz, 1 << m_idx)
                if record_detector:
                    det_mask = prev_mask ^ (1 << m_idx)
                    self.detectors.append(mask_to_indices(det_mask))
                    if self.track_init_dep and prev_dep:
                        self.init_det_deps.append((prev_dep, det_mask))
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
        dx_m = 0
        dx_d = 0
        for idx in coeff:
            ii = int(idx)
            dx_m ^= self.masks[ii]
            if self.track_init_dep:
                dx_d ^= self.init_deps[ii]
        if matched_t is not None:
            tx_m = self.tmasks[matched_t]
            if tx_m.bit_count() <= 4 or self._mask_cost(tx_m, self.num_meas) <= self._mask_cost(dx_m, self.num_meas):
                m_tot = tx_m
                dep_tot = self.tinit_deps[matched_t] if self.track_init_dep else 0
            else:
                m_tot = dx_m
                dep_tot = dx_d
        else:
            m_tot = dx_m
            dep_tot = dx_d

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
                if self.track_init_dep:
                    self.init_deps[ii] ^= dep_tot
        self.masks[p] = 0
        if self.track_init_dep:
            self.init_deps[p] = 0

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
                    if self.track_init_dep:
                        self.tinit_deps[ii] = 0
                elif (
                    (basis == "Z" and int(self.TZ[ii].sum()) == 1 and int(self.TX[ii].sum()) == 0)
                    or (basis == "X" and int(self.TX[ii].sum()) == 1 and int(self.TZ[ii].sum()) == 0)
                ):
                    self.tmasks[ii] = 0
                    if self.track_init_dep:
                        self.tinit_deps[ii] = 0
                else:
                    self.tmasks[ii] ^= m_tot
                    if self.track_init_dep:
                        self.tinit_deps[ii] ^= dep_tot


def mask_to_indices(mask: int) -> List[int]:
    out = []
    m = mask
    idx = 0
    while m:
        lsb = m & -m
        out.append(lsb.bit_length() - 1)
        m ^= lsb
    return out


def _resolve_transversal_coset_observables(
    tracker: StabilizerFrameTracker,
    basis: str,
    hx_eff: np.ndarray,
    hz_eff: np.ndarray,
    lx_eff: np.ndarray,
    lz_eff: np.ndarray,
) -> Tuple[np.ndarray, List[int], bool]:
    """Resolve k_eff deterministic pure-basis logical observables via exact dressed-coset GF(2).

    Fast path: tries bare logical representatives `lz_eff` (for Z) or `lx_eff` (for X) first.
    Exact dressed-coset path (when a circuit leaves gauge/split checks stabilized that
    anticommute with an arbitrary bare representative, e.g. ACID on 9 BB144 SI1000 maps):
      1. Extracts the complete pure-basis instantaneous stabilizer subgroup + parity masks
         via exact GF(2) row elimination of the opposite-basis block of `(SX, SZ)`.
      2. Restricts to the exact subspace commuting with all surviving opposite-basis
         stabilizers `opp_checks` (`hx_eff` for Z, `hz_eff` for X).
      3. Solves `A = (C_vecs @ opp_logicals.T) & 1` via exact GF(2) RREF carrying `(C_vecs, C_masks)`
         so the top `k_eff` rows have symplectic signature `I_{k_eff}` against `opp_logicals`.
      4. Greedily reduces Hamming weight of each dressed logical against the nullspace rows
         (pure-basis stabilizers/gauges commuting with all checks and logicals) to keep final
         readout support sparse.
      5. Hard-raises ValueError if `rank(A) < k_eff` (preserving 100% soundness against true
         logical-qubit loss).
    """
    n_phys = tracker.n
    logicals = lz_eff if basis == "Z" else lx_eff
    opp_logicals = lx_eff if basis == "Z" else lz_eff
    opp_checks = hx_eff if basis == "Z" else hz_eff
    k_eff = logicals.shape[0]

    # Fast path: bare representatives directly stabilized
    bare_masks: List[int] = []
    all_bare_ok = True
    for j in range(k_eff):
        px = logicals[j] if basis == "X" else np.zeros(n_phys, dtype=np.uint8)
        pz = logicals[j] if basis == "Z" else np.zeros(n_phys, dtype=np.uint8)
        m = tracker._decompose_in_stabilizer_group(px, pz)
        if m is None:
            all_bare_ok = False
            break
        bare_masks.append(m)
    if all_bare_ok:
        return logicals, bare_masks, False

    # Step 1: Extract complete pure-basis instantaneous stabilizer subgroup via GF(2) RREF
    opp_mat = (tracker.SX if basis == "Z" else tracker.SZ).copy()
    same_mat = (tracker.SZ if basis == "Z" else tracker.SX).copy()
    row_masks = list(tracker.masks)

    n_rows, n_cols = opp_mat.shape
    piv = 0
    for col in range(n_cols):
        found = -1
        for r in range(piv, n_rows):
            if opp_mat[r, col]:
                found = r
                break
        if found < 0:
            continue
        if found != piv:
            opp_mat[[piv, found]] = opp_mat[[found, piv]]
            same_mat[[piv, found]] = same_mat[[found, piv]]
            row_masks[piv], row_masks[found] = row_masks[found], row_masks[piv]
        for r in range(n_rows):
            if r != piv and opp_mat[r, col]:
                opp_mat[r] ^= opp_mat[piv]
                same_mat[r] ^= same_mat[piv]
                row_masks[r] ^= row_masks[piv]
        piv += 1

    pure_rows = [r for r in range(n_rows) if not np.any(opp_mat[r]) and np.any(same_mat[r])]
    if not pure_rows:
        raise ValueError(f"No pure-{basis} instantaneous stabilizers found (0/{k_eff} logicals preserved)")
    p_vecs = same_mat[pure_rows].copy()
    p_masks = [row_masks[r] for r in pure_rows]

    # Step 2: Intersect with ker(opp_checks) via GF(2) row elimination on S_comm = (p_vecs @ opp_checks.T) & 1
    if opp_checks.shape[0] > 0:
        s_comm = (p_vecs @ opp_checks.T) & 1
        m_p, n_chk = s_comm.shape
        piv = 0
        for col in range(n_chk):
            found = -1
            for r in range(piv, m_p):
                if s_comm[r, col]:
                    found = r
                    break
            if found < 0:
                continue
            if found != piv:
                s_comm[[piv, found]] = s_comm[[found, piv]]
                p_vecs[[piv, found]] = p_vecs[[found, piv]]
                p_masks[piv], p_masks[found] = p_masks[found], p_masks[piv]
            for r in range(m_p):
                if r != piv and s_comm[r, col]:
                    s_comm[r] ^= s_comm[piv]
                    p_vecs[r] ^= p_vecs[piv]
                    p_masks[r] ^= p_masks[piv]
            piv += 1
        comm_rows = [r for r in range(m_p) if not np.any(s_comm[r]) and np.any(p_vecs[r])]
    else:
        comm_rows = list(range(p_vecs.shape[0]))

    if len(comm_rows) < k_eff:
        raise ValueError(
            f"Only {len(comm_rows)} pure-{basis} commuting stabilizers found (< k_eff={k_eff})"
        )
    c_vecs = p_vecs[comm_rows].copy()
    c_masks = [p_masks[r] for r in comm_rows]

    # Step 3: Solve A = (c_vecs @ opp_logicals.T) & 1 via GF(2) RREF so top k_eff rows equal I_{k_eff}
    a_mat = (c_vecs @ opp_logicals.T) & 1
    m_c = a_mat.shape[0]
    piv = 0
    piv_cols: List[int] = []
    for col in range(k_eff):
        found = -1
        for r in range(piv, m_c):
            if a_mat[r, col]:
                found = r
                break
        if found < 0:
            continue
        if found != piv:
            a_mat[[piv, found]] = a_mat[[found, piv]]
            c_vecs[[piv, found]] = c_vecs[[found, piv]]
            c_masks[piv], c_masks[found] = c_masks[found], c_masks[piv]
        for r in range(m_c):
            if r != piv and a_mat[r, col]:
                a_mat[r] ^= a_mat[piv]
                c_vecs[r] ^= c_vecs[piv]
                c_masks[r] ^= c_masks[piv]
        piv_cols.append(col)
        piv += 1

    if len(piv_cols) < k_eff:
        missing = sorted(set(range(k_eff)) - set(piv_cols))
        raise ValueError(
            f"Logical coset rank {len(piv_cols)}/{k_eff} ({basis}); missing logical indices {missing}"
        )

    dressed_vecs = c_vecs[:k_eff].copy()
    dressed_masks = list(c_masks[:k_eff])
    null_vecs = c_vecs[k_eff:]
    null_masks = c_masks[k_eff:]

    # Step 4: Greedy Hamming-weight reduction against pure-basis stabilizer/gauge nullspace
    if null_vecs.shape[0] > 0:
        for j in range(k_eff):
            improved = True
            while improved:
                improved = False
                cur_w = int(dressed_vecs[j].sum())
                best_idx = -1
                best_w = cur_w
                for ni in range(null_vecs.shape[0]):
                    cand_w = int(np.bitwise_xor(dressed_vecs[j], null_vecs[ni]).sum())
                    if cand_w < best_w:
                        best_w = cand_w
                        best_idx = ni
                if best_idx >= 0:
                    dressed_vecs[j] ^= null_vecs[best_idx]
                    dressed_masks[j] ^= null_masks[best_idx]
                    improved = True

    # Final algebraic sanity assertion (commutes with all opp_checks, exact I_{k_eff} with opp_logicals)
    if opp_checks.shape[0] > 0 and np.any((dressed_vecs @ opp_checks.T) & 1):
        raise AssertionError("Internal error: dressed logical anticommutes with opposite stabilizer")
    if not np.array_equal((dressed_vecs @ opp_logicals.T) & 1, np.eye(k_eff, dtype=np.uint8)):
        raise AssertionError("Internal error: dressed logicals failed symplectic duality check")

    return dressed_vecs, dressed_masks, True


def _reduce_heavy_detectors_chronological_gf2(
    detectors: List[List[int]],
    min_weight_to_reduce: int = 10,
) -> List[List[int]]:
    """Exact lower-triangular chronological GF(2) reduction on heavy outlier detectors.

    Operates strictly on detectors with Hamming weight > `min_weight_to_reduce`, applying
    invertible row operations `D_i <- D_i ^ D_j` (strictly `j < i` in chronological latest-bit order)
    only when both Hamming weight strictly decreases and measurement-index span does not increase.
    Leaves all light/graphlike detectors (weight <= 10), physical gates, noise, observables, and
    the exact F_2 detector parity subspace 100% invariant.
    """
    non_empty = [d for d in detectors if d]
    if not non_empty:
        return non_empty
    masks: List[int] = []
    for d in non_empty:
        m = 0
        for idx in d:
            m ^= 1 << int(idx)
        if m:
            masks.append(m)
    # Sort chronologically by latest measurement index
    masks.sort(key=lambda m: (m.bit_length(), m))

    def _span(m: int) -> int:
        return (m.bit_length() - 1) - ((m & -m).bit_length() - 1) if m else 0

    for i in range(len(masks)):
        mi = masks[i]
        wi = mi.bit_count()
        if wi <= min_weight_to_reduce:
            continue
        sp_i = _span(mi)
        while wi > min_weight_to_reduce:
            best_j = -1
            best_w = wi
            best_sp = sp_i
            for j in range(i):
                mj = masks[j]
                if not (mi & mj):
                    continue
                cand = mi ^ mj
                if cand == 0:
                    continue
                cw = cand.bit_count()
                if cw < best_w:
                    csp = _span(cand)
                    if csp <= sp_i:
                        best_w = cw
                        best_sp = csp
                        best_j = j
            if best_j >= 0:
                mi ^= masks[best_j]
                wi = best_w
                sp_i = best_sp
            else:
                break
        masks[i] = mi

    return [mask_to_indices(m) for m in masks]


def _complete_transversal_final_boundary_b42(
    tracker: StabilizerFrameTracker,
    basis: str,
    alive: Sequence[int],
    final_check_masks: List[Tuple[np.ndarray, int]],
    obs_logicals: np.ndarray,
) -> Dict[str, Any]:
    """Append a sparse basis of any remaining body-anchored pure-basis final-boundary stabilizers.

    A pure-basis stabilizer `(v, mask)` (supported strictly on `alive`) is **body-anchored** iff
    it holds as a valid flow `1 -> P_basis(v) ^ mask` independent of the initial `t=0` `R`/`RX`
    preparation (i.e. `init_dep == 0` modulo recorded `t=0` detector dependencies `init_det_deps`).
    This guarantees:
      1. Zero logical-observable leakage (no `L_Z` or `g ^ L_Z` can ever be emitted).
      2. Unmeasured gauge qubits (e.g. `B_superstab_steiner` gauge qubits or `r8_19`'s unfixed
         gauge qubit) and physically disconnected untouched qubits remain excluded rather than
         becoming dense full-history detectors.
      3. Every measured/reset single-qubit or multi-qubit gauge/stabilizer check surviving to
         the final readout is declared, ordered sparsest-first across 4 tiers:
           Tier 0: single-qubit `Z_q` / `X_q` (`q in alive`) with `init_dep == 0`.
           Tier 1: valid tracked pure-basis checks (`TX/TZ`) with `tinit_dep == 0`.
           Tier 2: raw pure-basis tableau rows (`SX/SZ`) with `init_dep == 0`.
           Tier 3: exact GF(2) RREF pure-basis subgroup intersected with `init_dep in span(init_det_deps)`.
    Applied identically to ACID and clean-room circuits.
    """
    n_phys = tracker.n
    alive_set = set(int(q) for q in alive)
    dead_mask = 0
    for q in range(n_phys):
        if q not in alive_set:
            dead_mask |= 1 << q

    def _row_to_int(row: np.ndarray) -> int:
        v = 0
        for q in np.flatnonzero(row):
            v |= 1 << int(q)
        return v

    def _int_to_row(v: int) -> np.ndarray:
        row = np.zeros(n_phys, dtype=np.uint8)
        m = v
        while m:
            lsb = m & -m
            row[lsb.bit_length() - 1] = 1
            m ^= lsb
        return row

    def _basis_add(piv: Dict[int, int], x: int) -> bool:
        while x:
            b = x.bit_length() - 1
            p = piv.get(b)
            if p is None:
                piv[b] = x
                return True
            x ^= p
        return False

    covered: Dict[int, int] = {}
    zero_dep_reducers: List[Tuple[int, int]] = []
    for row, pre_m in final_check_masks:
        vi = _row_to_int(row)
        _basis_add(covered, vi)
        px = row if basis == "X" else np.zeros(n_phys, dtype=np.uint8)
        pz = row if basis == "Z" else np.zeros(n_phys, dtype=np.uint8)
        dec = tracker._decompose_in_stabilizer_group_with_dep(px, pz, prefer_zero_dep=True)
        if dec is not None and dec[1] == 0:
            zero_dep_reducers.append((vi, dec[0]))
    for j in range(obs_logicals.shape[0]):
        _basis_add(covered, _row_to_int(obs_logicals[j]))

    # Collect sparse Tiers 0-2 (strictly init_dep == 0)
    # Sort key: (tier, supp_weight + mask_weight, supp_weight, mask_weight, vec_int) for full determinism
    cands: List[Tuple[int, int, int, int, int, int]] = []
    seen_vec: Dict[int, Tuple[int, int, int]] = {}  # vec_int -> (tier, mask_w, mask)

    def _offer(tier: int, vi: int, mask: int) -> None:
        if vi == 0 or (vi & dead_mask):
            return
        mw = mask.bit_count()
        prev = seen_vec.get(vi)
        if prev is None or (tier, mw) < (prev[0], prev[1]):
            seen_vec[vi] = (tier, mw, mask)

    # Tier 0: single-qubit stabilized checks on alive qubits
    for q in alive:
        px = np.zeros(n_phys, dtype=np.uint8)
        pz = np.zeros(n_phys, dtype=np.uint8)
        if basis == "Z":
            pz[q] = 1
        else:
            px[q] = 1
        dec = tracker._decompose_in_stabilizer_group_with_dep(px, pz, prefer_zero_dep=True)
        if dec is not None and dec[1] == 0:
            _offer(0, 1 << int(q), dec[0])

    # Tier 1: valid tracked pure-basis checks with tinit_dep == 0
    if tracker.TX.shape[0]:
        opp_t = tracker.TX if basis == "Z" else tracker.TZ
        same_t = tracker.TZ if basis == "Z" else tracker.TX
        for idx in range(tracker.TX.shape[0]):
            if not tracker.tvalid[idx] or tracker.tinit_deps[idx] != 0:
                continue
            if not np.any(opp_t[idx]) and np.any(same_t[idx]):
                _offer(1, _row_to_int(same_t[idx]), tracker.tmasks[idx])

    # Tier 2: raw pure-basis tableau rows with init_dep == 0
    opp_s = tracker.SX if basis == "Z" else tracker.SZ
    same_s = tracker.SZ if basis == "Z" else tracker.SX
    for idx in range(n_phys):
        if tracker.init_deps[idx] != 0:
            continue
        if not np.any(opp_s[idx]) and np.any(same_s[idx]):
            _offer(2, _row_to_int(same_s[idx]), tracker.masks[idx])

    for vi, (tier, mw, mask) in seen_vec.items():
        sw = vi.bit_count()
        cands.append((tier, sw + mw, sw, mw, vi, mask))
    cands.sort()

    tier_counts: Dict[str, int] = {"0": 0, "1": 0, "2": 0, "3": 0}
    added_count = 0
    for tier, _, _, _, vi, mask in cands:
        if _basis_add(covered, vi):
            final_check_masks.append((_int_to_row(vi), mask))
            zero_dep_reducers.append((vi, mask))
            tier_counts[str(tier)] += 1
            added_count += 1

    # Tier 3: exact GF(2) RREF over full pure-basis subgroup (supported on alive)
    # intersected with `init_dep in span(tracker.init_det_deps)` for 100% completeness.
    opp_mat = [_row_to_int(opp_s[i]) for i in range(n_phys)]
    same_mat = [_row_to_int(same_s[i]) for i in range(n_phys)]
    row_masks = list(tracker.masks)
    row_deps = list(tracker.init_deps)

    # Eliminate opposite-basis support AND dead-qubit same-basis support simultaneously
    # so surviving zero-key rows are strictly pure-basis and supported strictly on `alive`.
    elim_piv: Dict[int, Tuple[int, int, int, int]] = {}
    pure_alive: List[Tuple[int, int, int]] = []  # (vec_int, mask, dep)
    for i in range(n_phys):
        key = (opp_mat[i] << n_phys) | (same_mat[i] & dead_mask)
        vi = same_mat[i]
        mk = row_masks[i]
        dp = row_deps[i]
        while key:
            b = key.bit_length() - 1
            p = elim_piv.get(b)
            if p is None:
                elim_piv[b] = (key, vi, mk, dp)
                break
            key ^= p[0]
            vi ^= p[1]
            mk ^= p[2]
            dp ^= p[3]
        else:
            if vi:
                pure_alive.append((vi, mk, dp))

    # Build basis of recorded t=0 detector dependencies `Z(dep) -> 1 ^ det_mask`
    det_dep_piv: Dict[int, Tuple[int, int]] = {}
    for d_dep, d_mask in tracker.init_det_deps:
        x = d_dep
        dm = d_mask
        while x:
            b = x.bit_length() - 1
            p = det_dep_piv.get(b)
            if p is None:
                det_dep_piv[b] = (x, dm)
                break
            x ^= p[0]
            dm ^= p[1]

    # Reduce each pure_alive row's `dep` modulo `det_dep_piv`, then take left nullspace of residual `dep`
    dep_piv: Dict[int, Tuple[int, int, int]] = {}
    tier3_raw: List[Tuple[int, int]] = []
    for vi, mk, dp in pure_alive:
        x = dp
        while x:
            b = x.bit_length() - 1
            p = det_dep_piv.get(b)
            if p is not None:
                x ^= p[0]
                mk ^= p[1]
                continue
            q_p = dep_piv.get(b)
            if q_p is None:
                dep_piv[b] = (x, vi, mk)
                break
            x ^= q_p[0]
            vi ^= q_p[1]
            mk ^= q_p[2]
        else:
            if vi:
                # Greedy weight reduction strictly against zero-dep stabilizers (never obs_logicals!)
                for _ in range(4):
                    improved = False
                    cur_cost = vi.bit_count() + mk.bit_count()
                    for rv, rm in zero_dep_reducers:
                        cv = vi ^ rv
                        cm = mk ^ rm
                        if cv and (cv.bit_count() + cm.bit_count()) < cur_cost:
                            vi, mk = cv, cm
                            cur_cost = vi.bit_count() + mk.bit_count()
                            improved = True
                    if not improved:
                        break
                tier3_raw.append((vi, mk))

    tier3_raw.sort(key=lambda item: (item[0].bit_count() + item[1].bit_count(), item[0].bit_count(), item[0]))
    for vi, mk in tier3_raw:
        if _basis_add(covered, vi):
            final_check_masks.append((_int_to_row(vi), mk))
            zero_dep_reducers.append((vi, mk))
            tier_counts["3"] += 1
            added_count += 1

    # Invertible strict-subset reduction among final_check_masks (only when final-boundary
    # completion added >= 1 check). When a newly restored atomic
    # check (e.g. Z_q or a split weight-2/3 gauge piece) sits strictly inside a composite boundary
    # stabilizer (e.g. a weight-6 superstabilizer), XORing it out factors the composite into disjoint
    # local pieces without changing the exact F_2 detector parity subspace, avoiding artificial
    # degree->=3 boundary hyperedges in PyMatching and keeping BB144 boundary detectors sparse.
    if added_count > 0:
        f_items: List[Tuple[int, int]] = [(_row_to_int(r), mk) for r, mk in final_check_masks]
        for _ in range(4):
            changed = False
            order = sorted(range(len(f_items)), key=lambda i: (f_items[i][0].bit_count(), f_items[i][1].bit_count(), f_items[i][0]))
            for i in order:
                vi, mi = f_items[i]
                if vi == 0:
                    continue
                for j in range(len(f_items)):
                    if i == j:
                        continue
                    vj, mj = f_items[j]
                    if vj != vi and (vi & vj) == vi:
                        new_m = mj ^ mi
                        if new_m.bit_count() <= mj.bit_count():
                            f_items[j] = (vj ^ vi, new_m)
                            changed = True
            if not changed:
                break
        final_check_masks[:] = [(_int_to_row(v), mk) for v, mk in f_items if v != 0]

    return {"b42_added_count": added_count, "b42_added_tiers": tier_counts}


def build_memory_circuit_from_physical_ticks(
    phys_ticks: List[List[stim.CircuitInstruction]],
    code: BenchmarkCode,
    dead_qubits: Sequence[int],
    mode: str = "transversal_z",
    noise_model: str = "si1000",
    p: float = 1e-3,
    n_repeats: int = 1,
    diagnostics: Optional[Dict[str, object]] = None,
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

    # Exact Virtual-MR Pauli-Frame Tracking for pure `m_only` physical bodies
    # (applied identically to EVERY competitor with zero competitor-specific branching):
    # Promote physical body M/MX -> MR/MRX strictly inside a noiseless tracker pass so tableau
    # masks stay sparse across all rounds, rewrite back to exact `m_only` via `normalize_to_m_only`,
    # then build the exact noisy `m_only` circuit (zero mid-circuit resets, zero reset noise) and
    # attach the rewritten deterministic detectors and observables.
    body_ops = {inst.name for blk in phys_ticks for inst in blk}
    is_pure_m_only = bool(body_ops & MEAS_ALL) and not bool(body_ops & (RESET_ALL | MR_ALL))
    if is_pure_m_only:
        mr_ticks: List[List[stim.CircuitInstruction]] = []
        for blk in phys_ticks:
            nblk: List[stim.CircuitInstruction] = []
            for inst in blk:
                if inst.name in MEAS_Z:
                    nblk.append(stim.CircuitInstruction("MR", inst.targets_copy()))
                elif inst.name in MEAS_X:
                    nblk.append(stim.CircuitInstruction("MRX", inst.targets_copy()))
                elif inst.name in MEAS_Y:
                    nblk.append(stim.CircuitInstruction("MRY", inst.targets_copy()))
                else:
                    nblk.append(inst)
            mr_ticks.append(nblk)

        c_mr_nl = build_memory_circuit_from_physical_ticks(
            phys_ticks=mr_ticks,
            code=code,
            dead_qubits=dead_qubits,
            mode=mode,
            noise_model="noiseless",
            p=0.0,
            n_repeats=n_repeats,
            diagnostics=diagnostics,
        )
        c_m_nl, _ = normalize_to_m_only(c_mr_nl, n_phys)
        if p <= 0.0 or noise_model == "noiseless":
            return c_m_nl

        dets_and_obs = [
            inst for inst in c_m_nl.flattened() if inst.name in ("DETECTOR", "OBSERVABLE_INCLUDE")
        ]
        circ = stim.Circuit()
        for q, xy in sorted(code.coords.items()):
            circ.append("QUBIT_COORDS", [q], list(xy))

        if mode in ("transversal_z", "transversal_x"):
            basis = "Z" if mode == "transversal_z" else "X"
            circ.append("R" if basis == "Z" else "RX", alive)
            p_reset = (2.0 * p) if noise_model == "si1000" else p
            circ.append("X_ERROR" if basis == "Z" else "Z_ERROR", alive, p_reset)
            circ.append("TICK")
            for _ in range(n_repeats):
                for blk in phys_ticks:
                    _inject_noise_on_tick(circ, blk, alive, noise_model, p)
            p_meas = (5.0 * p) if noise_model == "si1000" else p
            circ.append("X_ERROR" if basis == "Z" else "Z_ERROR", alive, p_meas)
            circ.append("M" if basis == "Z" else "MX", alive)
        elif mode == "joint_mpp":
            z_refs = [n_phys + 2 * j for j in range(k_eff)]
            x_refs = [n_phys + 2 * j + 1 for j in range(k_eff)]
            circ.append("R", z_refs)
            circ.append("RX", x_refs)

            def _emit_mpp(row: np.ndarray, pauli: str) -> None:
                qs = [int(q) for q in np.flatnonzero(row)]
                if not qs:
                    return
                targs = []
                for idx, q in enumerate(qs):
                    if idx > 0:
                        targs.append(stim.target_combiner())
                    targs.append(stim.target_x(q) if pauli == "X" else stim.target_z(q))
                circ.append("MPP", targs)

            for row in hx_eff:
                _emit_mpp(row, "X")
            for row in hz_eff:
                _emit_mpp(row, "Z")
            for j in range(k_eff):
                for q in np.flatnonzero(lx_eff[j]):
                    circ.append("CX", [x_refs[j], int(q)])
                for q in np.flatnonzero(lz_eff[j]):
                    circ.append("CX", [int(q), z_refs[j]])
            circ.append("TICK")
            for _ in range(n_repeats):
                for blk in phys_ticks:
                    _inject_noise_on_tick(circ, blk, alive, noise_model, p)
            for j in range(k_eff - 1, -1, -1):
                for q in reversed(np.flatnonzero(lz_eff[j])):
                    circ.append("CX", [int(q), z_refs[j]])
                for q in reversed(np.flatnonzero(lx_eff[j])):
                    circ.append("CX", [x_refs[j], int(q)])
            circ.append("TICK")
            for row in hx_eff:
                _emit_mpp(row, "X")
            for row in hz_eff:
                _emit_mpp(row, "Z")
            circ.append("TICK")
            for q in z_refs:
                circ.append("MZ", [q])
            for q in x_refs:
                circ.append("MX", [q])
        else:
            raise ValueError(f"Unknown memory mode {mode!r}")

        if circ.num_measurements != c_m_nl.num_measurements:
            raise AssertionError(
                f"Virtual-MR measurement count mismatch: {circ.num_measurements} != {c_m_nl.num_measurements}"
            )
        for inst in dets_and_obs:
            circ.append(inst)
        return circ

    if mode in ("transversal_z", "transversal_x"):
        basis = "Z" if mode == "transversal_z" else "X"
        tracker = StabilizerFrameTracker(n_phys, init_basis=basis, track_init_dep=True)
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
            row_dep = 0
            for q in np.flatnonzero(row):
                row_dep |= 1 << int(q)
            tracker.register_tracked_check(px_c, pz_c, 0, init_dep=row_dep)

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
        skipped_init_rows: List[np.ndarray] = []
        for row in init_checks:
            px_c = row if basis == "X" else np.zeros(n_phys, dtype=np.uint8)
            pz_c = row if basis == "Z" else np.zeros(n_phys, dtype=np.uint8)
            m = tracker._decompose_in_stabilizer_group(px_c, pz_c)
            if m is not None:
                final_check_masks.append((row, m))
            else:
                skipped_init_rows.append(row.copy())

        # Dressed-coset boundary completion: when active opposite-basis gauge checks cause >=2 init_checks
        # to individually anticommute (e.g. ACID on surface_d7_r7_08), their commuting linear
        # combinations ARE stabilized and MUST emit final boundary detectors to avoid fake d=1!
        if len(skipped_init_rows) >= 2:
            s_mat = np.vstack(skipped_init_rows).astype(np.uint8)
            opp_tab = tracker.SX if basis == "Z" else tracker.SZ
            ac_mat = (s_mat @ opp_tab.T) & 1
            n_s, n_cols_ac = ac_mat.shape
            piv = 0
            for col in range(n_cols_ac):
                found = -1
                for r in range(piv, n_s):
                    if ac_mat[r, col]:
                        found = r
                        break
                if found < 0:
                    continue
                if found != piv:
                    ac_mat[[piv, found]] = ac_mat[[found, piv]]
                    s_mat[[piv, found]] = s_mat[[found, piv]]
                for r in range(n_s):
                    if r != piv and ac_mat[r, col]:
                        ac_mat[r] ^= ac_mat[piv]
                        s_mat[r] ^= s_mat[piv]
                piv += 1
            for r in range(n_s):
                if not np.any(ac_mat[r]) and np.any(s_mat[r]):
                    merged_row = s_mat[r]
                    px_c = merged_row if basis == "X" else np.zeros(n_phys, dtype=np.uint8)
                    pz_c = merged_row if basis == "Z" else np.zeros(n_phys, dtype=np.uint8)
                    m_merged = tracker._decompose_in_stabilizer_group(px_c, pz_c)
                    if m_merged is not None:
                        final_check_masks.append((merged_row, m_merged))

        obs_logicals, obs_pre_masks, coset_used = _resolve_transversal_coset_observables(
            tracker=tracker,
            basis=basis,
            hx_eff=hx_eff,
            hz_eff=hz_eff,
            lx_eff=lx_eff,
            lz_eff=lz_eff,
        )
        if diagnostics is not None:
            diagnostics["coset_fallback_used"] = coset_used

        # Final-boundary completion: emit a sparse basis of any remaining body-anchored
        # pure-basis instantaneous stabilizers (e.g. recently measured/reset ancilla qubits or
        # local gauge checks) without leaking logical observables or unmeasured gauge qubits.
        b42_info = _complete_transversal_final_boundary_b42(
            tracker=tracker,
            basis=basis,
            alive=alive,
            final_check_masks=final_check_masks,
            obs_logicals=obs_logicals,
        )
        if diagnostics is not None:
            diagnostics.update(b42_info)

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
        reduced_dets = _reduce_heavy_detectors_chronological_gf2(tracker.detectors)
        # Emit all deterministic detectors
        for det_indices in reduced_dets:
            if det_indices:
                circ.append("DETECTOR", [stim.target_rec(i - total_m) for i in det_indices])

        # Emit all k logical observables (using resolved bare or dressed pure-basis representatives)
        for j in range(k_eff):
            obs_mask = obs_pre_masks[j]
            for q in np.flatnonzero(obs_logicals[j]):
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
        reduced_dets = _reduce_heavy_detectors_chronological_gf2(tracker.detectors)
        for det_indices in reduced_dets:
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
    min_shots_override: Optional[int] = None,
    surface_decoder: str = "pymatching",
    workers: int = 4,
) -> VerificationResult:
    """Run exact V1-V4 checks and return VerificationResult (with dressed-coset observable resolution).

    Parameters:
      - track: "bb144" or "surface_d7"
      - tier: "inner" (fast search loop) or "r7" (high-shot blind audit)
      - noise_model: "uniform", "si1000", or "riverlane_no_idle"
      - rewrap_mode:
          None -> assume circuit already has DETECTOR/OBSERVABLE_INCLUDE and inject noise onto physical body
          "joint_mpp" / "transversal_z" / "transversal_x" -> extract physical ticks and re-wrap cleanly
      - surface_decoder:
          "pymatching" (default; non-graphlike DEMs are rejected at V3)
          "bposd" (hypergraph fallback reporting ACID's true LER on non-graphlike surface maps)
      - min_shots_override: optional minimum shots before early-stop on min_errors triggers.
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

    res.noise_model_used = noise_model
    res.p_used = float(p)
    if track == "surface_d7":
        res.surface_decoder_used = (
            "bposd_ms_i30_osdcs7"
            if (surface_decoder == "bposd" and tier == "r7")
            else ("bposd_osd0" if surface_decoder == "bposd" else surface_decoder)
        )
    else:
        res.surface_decoder_used = "bposd_ms_i30_osdcs7" if tier == "r7" else "bposd_osd0"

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
    wrap_diag: Dict[str, object] = {}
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
                diagnostics=wrap_diag,
            )
            res.num_layers_per_round = L
            res.num_rounds = R
            res.total_contraction_layers = R * L
            res.total_physical_ticks = R * len(phys_ticks)
            res.ticks_per_layer = round(res.total_physical_ticks / res.total_contraction_layers, 6)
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
            res.total_physical_ticks = len(phys_ticks)
            res.ticks_per_layer = round(res.total_physical_ticks / res.total_contraction_layers, 6)
            res.total_cx_ticks = cx_ticks_in_input
            res.total_cx_gates = total_2q
    except Exception as exc:
        res.reject_stage = "V2"
        res.reject_reason = f"V2: circuit wrapping/stabilizer tracking failed: {exc}"
        res.wall_seconds = time.perf_counter() - t0
        return res
    res.coset_fallback_used = bool(wrap_diag.get("coset_fallback_used", False))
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
    matcher = None
    if track == "surface_d7":
        try:
            dem_decomp = noisy_circ.detector_error_model(decompose_errors=True)
            matcher = pymatching.Matching.from_detector_error_model(dem_decomp)
            res.graphlike = True
        except Exception as exc:
            res.graphlike = False
            if surface_decoder == "pymatching":
                res.reject_stage = "V3"
                res.reject_reason = f"V3: non-graphlike DEM incompatible with PyMatching: {exc}"
                res.wall_seconds = time.perf_counter() - t0
                return res
            dem_decomp = None

        if res.graphlike and dem_decomp is not None:
            try:
                short_err = dem_decomp.shortest_graphlike_error()
                d_circ = len(short_err)
            except Exception as exc:
                res.reject_stage = "V3"
                res.reject_reason = f"V3: shortest_graphlike_error failed: {exc}"
                res.wall_seconds = time.perf_counter() - t0
                return res
        else:
            # Hypergraph fallback (surface_decoder == "bposd"): certify distance via coset BP+OSD
            try:
                d_circ = find_certified_bb_distance(
                    noisy_circ,
                    code=code,
                    dead_qubits=dead_qubits,
                    rewrap_mode=rewrap_mode,
                    tier=tier,
                    seed=seed,
                    workers=workers,
                )
            except Exception as exc:
                res.reject_stage = "V3"
                res.reject_reason = f"V3: hypergraph surface distance search failed: {exc}"
                res.wall_seconds = time.perf_counter() - t0
                return res
    else:
        # BB144: certified split-channel coset BP+OSD distance on short window (R=1 inner, R=2 R7).
        # Handles arbitrary dead-qubit superstabilizer hyperedge degrees cleanly in ~1-5s.
        try:
            v3_circ = noisy_circ
            if rewrap_mode is not None and R > 1:
                v3_rounds = min(R, 2 if tier == "r7" else 1)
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

    if track == "surface_d7" and surface_decoder == "pymatching":
        batch = min(50000, max_shots)
        shots_done = 0
        n_err = 0
        min_surf_shots = min_shots_override if min_shots_override is not None else (100000 if tier == "r7" else 50000)
        while shots_done < max_shots:
            cur = min(batch, max_shots - shots_done)
            dets, obs = sampler.sample(cur, separate_observables=True)
            preds = matcher.decode_batch(dets)
            n_err += int(np.sum(np.any(preds != obs, axis=1)))
            shots_done += cur
            if n_err >= min_errors and shots_done >= min_surf_shots:
                break
    else:
        # BB144 or Surface hypergraph BP+OSD fallback: split CSS-channel ldpc BpOsdDecoder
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
            min_shots = min_shots_override if min_shots_override is not None else min(20000, max_shots)
        else:
            bp_kwargs = dict(
                bp_method="minimum_sum",
                ms_scaling_factor=0.625,
                max_iter=20,
                schedule="parallel",
                osd_method="osd0",
            )
            batch = 500
            min_shots = min_shots_override if min_shots_override is not None else min(500, max_shots)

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
                if shots_done >= min_shots and n_err >= min_errors:
                    break
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

    res.timing_breakdown["v4"] = time.perf_counter() - t_v4
    res.shots = shots_done
    res.logical_errors = n_err
    res.shot_cap_hit = bool(shots_done >= max_shots and n_err < min_errors)
    res.p_logical = n_err / shots_done if shots_done > 0 else 1.0
    p_lo, p_hi = wilson_ci(n_err, shots_done)
    res.eps_layer = pl_to_eps_layer(res.p_logical, res.total_contraction_layers)
    res.eps_layer_ci_low = pl_to_eps_layer(p_lo, res.total_contraction_layers)
    res.eps_layer_ci_high = pl_to_eps_layer(p_hi, res.total_contraction_layers)
    if noise_model == "riverlane_no_idle":
        # eps_tick is not computed or reported under zero-idle noise.
        res.eps_tick = None
        res.eps_tick_ci_low = None
        res.eps_tick_ci_high = None
    else:
        # Secondary JSON diagnostic only (`eps_layer` is the primary metric).
        res.eps_tick = pl_to_eps_layer(res.p_logical, res.total_physical_ticks)
        res.eps_tick_ci_low = pl_to_eps_layer(p_lo, res.total_physical_ticks)
        res.eps_tick_ci_high = pl_to_eps_layer(p_hi, res.total_physical_ticks)
    # Higher score is better: -log10(eps_layer + 1e-12)
    res.score = -math.log10(max(res.eps_layer, 1e-12))
    res.valid = True
    res.wall_seconds = time.perf_counter() - t0
    return res
