"""CSS code and hardware-graph definitions.

Zero baseline imports. Loads pure mathematical benchmark JSONs (num_qubits, edges,
x_checks, z_checks, coords) and computes exact GF(2) CSS parity matrices and
canonical symplectic logical pairs (L_X, L_Z) from scratch.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = Path(os.environ.get("QEC_BENCH_DIR", str(REPO_ROOT / "benchmarks")))


def gf2_rref(mat: np.ndarray) -> Tuple[np.ndarray, List[int]]:
    """Reduced row echelon form over GF(2). Returns (rref_matrix, pivot_cols)."""
    M = (np.asarray(mat, dtype=np.uint8) & 1).copy()
    if M.ndim != 2 or M.shape[0] == 0:
        return M, []
    rows, cols = M.shape
    pivots: List[int] = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        piv = None
        for i in range(r, rows):
            if M[i, c]:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            M[[r, piv]] = M[[piv, r]]
        # Eliminate column c in all other rows
        mask = M[:, c].astype(bool)
        mask[r] = False
        if np.any(mask):
            M[mask] ^= M[r]
        pivots.append(c)
        r += 1
    return M[: len(pivots)], pivots


def gf2_rank(mat: np.ndarray) -> int:
    _, pivs = gf2_rref(mat)
    return len(pivs)


def gf2_nullspace(mat: np.ndarray) -> np.ndarray:
    """Return a basis (rows) for ker(mat) over GF(2)."""
    M = np.asarray(mat, dtype=np.uint8) & 1
    cols = M.shape[1]
    R, pivs = gf2_rref(M)
    piv_set = set(pivs)
    free_cols = [c for c in range(cols) if c not in piv_set]
    basis = np.zeros((len(free_cols), cols), dtype=np.uint8)
    for idx, fc in enumerate(free_cols):
        basis[idx, fc] = 1
        for r_idx, pc in enumerate(pivs):
            if R[r_idx, fc]:
                basis[idx, pc] = 1
    return basis


def gf2_rowspace_contains(basis_rref: np.ndarray, pivs: List[int], vec: np.ndarray) -> bool:
    v = (np.asarray(vec, dtype=np.uint8) & 1).copy()
    for r_idx, pc in enumerate(pivs):
        if v[pc]:
            v ^= basis_rref[r_idx]
    return not np.any(v)


def compute_css_logicals(
    hx: np.ndarray, hz: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute canonical CSS logical pairs (lx, lz) over GF(2).

    Satisfies:
      hz @ lx.T == 0 (mod 2)
      hx @ lz.T == 0 (mod 2)
      lx @ lz.T == I_k (mod 2)
    """
    n = hx.shape[1]
    hx_rref, hx_pivs = gf2_rref(hx)
    hz_rref, hz_pivs = gf2_rref(hz)
    k = n - len(hx_pivs) - len(hz_pivs)
    if k <= 0:
        return np.zeros((0, n), dtype=np.uint8), np.zeros((0, n), dtype=np.uint8)

    # Candidate X logicals: ker(hz) modulo rowspace(hx)
    ker_hz = gf2_nullspace(hz)
    lx_list: List[np.ndarray] = []
    cur_x = hx_rref.copy()
    cur_x_pivs = list(hx_pivs)
    for row in ker_hz:
        if not gf2_rowspace_contains(cur_x, cur_x_pivs, row):
            lx_list.append(row.copy())
            cur_x = np.vstack([cur_x, row[None, :]]) if cur_x.size else row[None, :]
            cur_x, cur_x_pivs = gf2_rref(cur_x)
            if len(lx_list) == k:
                break

    # Candidate Z logicals: ker(hx) modulo rowspace(hz)
    ker_hx = gf2_nullspace(hx)
    lz_list: List[np.ndarray] = []
    cur_z = hz_rref.copy()
    cur_z_pivs = list(hz_pivs)
    for row in ker_hx:
        if not gf2_rowspace_contains(cur_z, cur_z_pivs, row):
            lz_list.append(row.copy())
            cur_z = np.vstack([cur_z, row[None, :]]) if cur_z.size else row[None, :]
            cur_z, cur_z_pivs = gf2_rref(cur_z)
            if len(lz_list) == k:
                break

    assert len(lx_list) == k and len(lz_list) == k, f"Logical basis mismatch: {len(lx_list)}, {len(lz_list)} vs k={k}"
    lx = np.array(lx_list, dtype=np.uint8)
    lz = np.array(lz_list, dtype=np.uint8)

    # Gram-Schmidt / symplectic pairing so lx @ lz.T == I_k (mod 2)
    M = (lx @ lz.T) & 1
    # Invert M over GF(2) and replace lz <- M^{-1}^T @ lz (so lx @ lz_new.T = M @ M^{-1} = I)
    aug = np.hstack([M, np.eye(k, dtype=np.uint8)])
    aug_rref, aug_pivs = gf2_rref(aug)
    assert len(aug_pivs) == k and aug_pivs == list(range(k)), "Logical pairing matrix is singular!"
    m_inv = aug_rref[:, k:]
    lz_paired = (m_inv.T @ lz) & 1
    assert np.array_equal((lx @ lz_paired.T) & 1, np.eye(k, dtype=np.uint8))
    assert not np.any((hz @ lx.T) & 1)
    assert not np.any((hx @ lz_paired.T) & 1)
    return lx, lz_paired


@dataclass(frozen=True)
class BenchmarkCode:
    name: str
    num_qubits: int
    expected_k: int
    edges: Tuple[Tuple[int, int], ...]
    x_checks: Tuple[Tuple[int, ...], ...]
    z_checks: Tuple[Tuple[int, ...], ...]
    x_labels: Tuple[str, ...]
    z_labels: Tuple[str, ...]
    coords: Dict[int, Tuple[float, ...]]
    hx: np.ndarray
    hz: np.ndarray
    lx: np.ndarray
    lz: np.ndarray
    numbering_scheme: str = "external_benchmark_json"

    def alive_qubits(self, dead_qubits: Sequence[int]) -> List[int]:
        dead = set(dead_qubits)
        return [q for q in range(self.num_qubits) if q not in dead]

    def alive_couplers(
        self, dead_qubits: Sequence[int], dead_couplers: Sequence[Sequence[int]]
    ) -> Set[Tuple[int, int]]:
        dead_q = set(dead_qubits)
        dead_c = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in dead_couplers}
        return {
            (u, v)
            for (u, v) in self.edges
            if u not in dead_q and v not in dead_q and (u, v) not in dead_c
        }

    def defective_css_subspace(
        self, dead_qubits: Sequence[int]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute exact subsystem-code stabilizers (S_X, S_Z) and bare logicals (L_X, L_Z).

        When dead qubits are removed from the chip:
          - Gauge groups G_X, G_Z are the original checks restricted to alive qubits.
          - Pure stabilizers S_X, S_Z are the GF(2) combinations of original checks
            with zero support on dead qubits (automatically commuting on alive qubits).
          - Bare logicals are L_X = ker(G_Z) / S_X and L_Z = ker(G_X) / S_Z,
            symplectically paired so L_X @ L_Z.T == I_k (mod 2), excluding the gauge
            qubits created at the defects.
        """
        dead = sorted(set(int(q) for q in dead_qubits))
        if not dead:
            return self.hx.copy(), self.hz.copy(), self.lx.copy(), self.lz.copy()

        def merge_checks(H: np.ndarray) -> np.ndarray:
            """Preserve all intact checks untouched (sparse!) and merge only broken checks locally."""
            touches_dead = np.any(H[:, dead], axis=1)
            intact = H[~touches_dead]
            broken = H[touches_dead]
            parts = []
            if intact.shape[0] > 0:
                parts.append(intact.copy())
            if broken.shape[0] > 0:
                comb = gf2_nullspace(broken[:, dead].T)
                if comb.shape[0] > 0:
                    # Keep minimal-weight sparse combinations of broken checks
                    merged_b = (comb @ broken) & 1
                    # Keep only non-zero unique rows
                    nonzero = [row for row in merged_b if np.any(row)]
                    if nonzero:
                        parts.append(np.array(nonzero, dtype=np.uint8))
            if not parts:
                return np.zeros((0, self.num_qubits), dtype=np.uint8)
            return np.vstack(parts)

        sx_full = merge_checks(self.hx)
        sz_full = merge_checks(self.hz)
        if sx_full.size:
            assert not np.any(sx_full[:, dead])
        if sz_full.size:
            assert not np.any(sz_full[:, dead])
        if sx_full.size and sz_full.size:
            assert not np.any((sx_full @ sz_full.T) & 1)

        alive = self.alive_qubits(dead)
        n_alive = len(alive)
        sx_sub, sx_pivs = gf2_rref(sx_full[:, alive]) if sx_full.size else (np.zeros((0, n_alive), dtype=np.uint8), [])
        sz_sub, sz_pivs = gf2_rref(sz_full[:, alive]) if sz_full.size else (np.zeros((0, n_alive), dtype=np.uint8), [])
        gx_sub, _ = gf2_rref(self.hx[:, alive])
        gz_sub, _ = gf2_rref(self.hz[:, alive])

        # Bare X logicals: ker(G_Z) modulo S_X
        ker_gz = gf2_nullspace(gz_sub)
        lx_list: List[np.ndarray] = []
        cur_x = sx_sub.copy()
        cur_x_pivs = list(sx_pivs)
        for row in ker_gz:
            if not gf2_rowspace_contains(cur_x, cur_x_pivs, row):
                lx_list.append(row.copy())
                cur_x = np.vstack([cur_x, row[None, :]]) if cur_x.size else row[None, :]
                cur_x, cur_x_pivs = gf2_rref(cur_x)

        # Bare Z logicals: ker(G_X) modulo S_Z
        ker_gx = gf2_nullspace(gx_sub)
        lz_list: List[np.ndarray] = []
        cur_z = sz_sub.copy()
        cur_z_pivs = list(sz_pivs)
        for row in ker_gx:
            if not gf2_rowspace_contains(cur_z, cur_z_pivs, row):
                lz_list.append(row.copy())
                cur_z = np.vstack([cur_z, row[None, :]]) if cur_z.size else row[None, :]
                cur_z, cur_z_pivs = gf2_rref(cur_z)

        k_eff = min(len(lx_list), len(lz_list))
        lx_full = np.zeros((0, self.num_qubits), dtype=np.uint8)
        lz_full = np.zeros((0, self.num_qubits), dtype=np.uint8)
        if k_eff == 0:
            return sx_full, sz_full, lx_full, lz_full

        lx_mat = np.array(lx_list, dtype=np.uint8)
        lz_mat = np.array(lz_list, dtype=np.uint8)
        # Symplectic pairing: find maximal invertible sub-block of M = lx_mat @ lz_mat.T
        M = (lx_mat @ lz_mat.T) & 1
        # Greedy symplectic Gram-Schmidt pairing over GF(2)
        paired_x: List[np.ndarray] = []
        paired_z: List[np.ndarray] = []
        rem_x = [row.copy() for row in lx_mat]
        rem_z = [row.copy() for row in lz_mat]
        while rem_x and rem_z:
            found = None
            for i, rx in enumerate(rem_x):
                for j, rz in enumerate(rem_z):
                    if int(np.dot(rx, rz)) & 1:
                        found = (i, j)
                        break
                if found is not None:
                    break
            if found is None:
                break
            i, j = found
            vx = rem_x.pop(i)
            vz = rem_z.pop(j)
            paired_x.append(vx)
            paired_z.append(vz)
            # Orthogonalize remaining candidates against (vx, vz)
            for idx in range(len(rem_x)):
                if int(np.dot(rem_x[idx], vz)) & 1:
                    rem_x[idx] ^= vx
            for idx in range(len(rem_z)):
                if int(np.dot(vx, rem_z[idx])) & 1:
                    rem_z[idx] ^= vz

        k_paired = len(paired_x)
        lx_full = np.zeros((k_paired, self.num_qubits), dtype=np.uint8)
        lz_full = np.zeros((k_paired, self.num_qubits), dtype=np.uint8)
        if k_paired > 0:
            lx_full[:, alive] = np.array(paired_x, dtype=np.uint8)
            lz_full[:, alive] = np.array(paired_z, dtype=np.uint8)
            assert np.array_equal((lx_full @ lz_full.T) & 1, np.eye(k_paired, dtype=np.uint8))
            assert not np.any((sx_full @ lz_full.T) & 1)
            assert not np.any((sz_full @ lx_full.T) & 1)
        return sx_full, sz_full, lx_full, lz_full


_CACHE: Dict[str, BenchmarkCode] = {}


def build_benchmark_code(
    *,
    name: str,
    num_qubits: int,
    expected_k: int,
    edges: Sequence[Sequence[int]],
    x_checks: Sequence[Sequence[int]],
    z_checks: Sequence[Sequence[int]],
    x_labels: Optional[Sequence[str]] = None,
    z_labels: Optional[Sequence[str]] = None,
    coords: Optional[Dict[int, Sequence[float]]] = None,
    numbering_scheme: str = "external_benchmark_json",
) -> BenchmarkCode:
    """Build a verified BenchmarkCode directly from pure mathematical graph & check data."""
    n = int(num_qubits)
    edges_t = tuple(sorted((min(int(u), int(v)), max(int(u), int(v))) for u, v in edges))
    xc_t = tuple(tuple(sorted(int(q) for q in c)) for c in x_checks)
    zc_t = tuple(tuple(sorted(int(q) for q in c)) for c in z_checks)
    xl_t = tuple(str(x) for x in x_labels) if x_labels is not None else tuple(f"X{i}" for i in range(len(xc_t)))
    zl_t = tuple(str(z) for z in z_labels) if z_labels is not None else tuple(f"Z{i}" for i in range(len(zc_t)))
    coords_d = (
        {int(k): tuple(float(x) for x in v) for k, v in coords.items()}
        if coords is not None
        else {q: (float(q), 0.0) for q in range(n)}
    )

    hx = np.zeros((len(xc_t), n), dtype=np.uint8)
    for i, qs in enumerate(xc_t):
        hx[i, list(qs)] = 1
    hz = np.zeros((len(zc_t), n), dtype=np.uint8)
    for i, qs in enumerate(zc_t):
        hz[i, list(qs)] = 1

    assert not np.any((hx @ hz.T) & 1), f"Non-commuting CSS checks in {name}!"
    lx, lz = compute_css_logicals(hx, hz)
    exp_k = int(expected_k)
    assert lx.shape[0] == exp_k, f"{name}: computed k={lx.shape[0]} != expected {exp_k}"

    return BenchmarkCode(
        name=name,
        num_qubits=n,
        expected_k=exp_k,
        edges=edges_t,
        x_checks=xc_t,
        z_checks=zc_t,
        x_labels=xl_t,
        z_labels=zl_t,
        coords=coords_d,
        hx=hx,
        hz=hz,
        lx=lx,
        lz=lz,
        numbering_scheme=numbering_scheme,
    )


def validate_defect_map_compatibility(code: BenchmarkCode, map_rec: Dict[str, Any]) -> None:
    """Guard against pairing archived R7/R8/train defect-ID maps with a different qubit numbering."""
    map_id = str(map_rec.get("map_id", ""))
    is_archived_study_map = any(tok in map_id for tok in ("_r7_", "_r8_", "_train_"))
    if is_archived_study_map and code.numbering_scheme != "external_benchmark_json":
        raise ValueError(
            f"Refusing to apply archived study defect map {map_id!r} to code {code.name!r} "
            f"(numbering_scheme={code.numbering_scheme!r}). Archived R7/R8/train integer qubit IDs "
            f"correspond to the external benchmark JSON layout described in REPRODUCING_BENCHMARKS.md; "
            f"for standalone demos with bench_generators.py, pass explicit defect IDs or sample fresh maps."
        )


def load_code(name: str, bench_dir: Path = BENCH_DIR) -> BenchmarkCode:
    if name in _CACHE and bench_dir == BENCH_DIR:
        return _CACHE[name]
    json_path = Path(bench_dir) / f"{name}.json"
    if not json_path.exists():
        raise FileNotFoundError(
            f"Benchmark JSON not found: {json_path}. External benchmark JSONs are intentionally excluded "
            f"from this MIT repository; use bench_generators.make_bb144_gross_demo() for standalone demos "
            f"or see REPRODUCING_BENCHMARKS.md to generate matching benchmark JSONs locally."
        )
    data = json.loads(json_path.read_text())
    code = build_benchmark_code(
        name=name,
        num_qubits=int(data["num_qubits"]),
        expected_k=int(data["expected_k"]),
        edges=data["edges"],
        x_checks=[c["qubits"] for c in data["x_checks"]],
        z_checks=[c["qubits"] for c in data["z_checks"]],
        x_labels=[str(c.get("label", f"X{i}")) for i, c in enumerate(data["x_checks"])],
        z_labels=[str(c.get("label", f"Z{i}")) for i, c in enumerate(data["z_checks"])],
        coords=data["coords"],
        numbering_scheme="external_benchmark_json",
    )
    if bench_dir == BENCH_DIR:
        _CACHE[name] = code
    return code
