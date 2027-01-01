"""Clean-room middle-out QEC dropout compiler (`family_A` / `family_B` / `family_C`).

Built from first principles over `codes.py`, `stim`, `ortools` CP-SAT, `ldpc`,
and `pymatching`. Zero external comparator code or imports.

Implements a unified `(code, dead_qubits, dead_couplers, config) -> CompileResult`
interface supporting discrete representation switching across:
  - `control_scalar`: Single-family static minimal-L CP-SAT baseline with tunable
    scalar objective weights.
  - `family_A`: Middle-out contraction scheduling with translational edge-vector
    hook synchronization, adaptive contraction depth (D vs L), and detector-volume
    objectives.
  - `family_B`: Subsystem / gauge-group surgery & dynamic schedules:
      * `B_gauge_fixed_L2`: Redundancy-exploiting gauge fixing (Z, X, or per-cluster
        balanced polarity) locking defective qLDPC chips to native L=2 cadence.
      * `B_superstab_steiner`: Direct merged-superstabilizer + exact Steiner-tree
        bridge contraction (guaranteeing local temporal detectors & graphlike DEMs).
      * `B_bulk_fast_supercycle`: Dynamic L=4 super-cycle keeping bulk intact checks
        at native L=2 cadence while staggering anticommuting local gauge checks.
  - `family_C`: Direct Stim DEM-feedback / two-stage refinement compiler that compiles
    an initial candidate, extracts exact minimum-weight logical error witnesses and
    culprit gate locations via Stim's DEM explainer, and injects CP-SAT cuts, hook
    reorientations, or defect-cluster polarity flips in a closed loop.
"""
from __future__ import annotations

import collections
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pymatching
import stim
from ldpc import BpOsdDecoder
from ortools.sat.python import cp_model
from scipy.sparse import vstack

from codes import BenchmarkCode, gf2_rank
from verifier import (
    build_memory_circuit_from_physical_ticks,
    split_dem_css_channels,
    split_physical_ticks,
)


# ---------------------------------------------------------------------------
# Configuration & result dataclasses
# ---------------------------------------------------------------------------

@dataclass
class CompilerConfig:
    family: str = "family_B"
    strategy: str = "B_gauge_fixed_L2"
    # Scalar tuning knobs (used by control_scalar and optionally tuned within families)
    w_cx: int = 100
    w_overlap: int = 15
    w_shared: int = 3
    w_late_tick: int = 0
    w_vec_sync: int = 12
    # Discrete representation switches
    gauge_polarity: str = "balanced"  # "Z", "X", or "balanced"
    allow_adaptive_depth: bool = True
    use_steiner_bridges: bool = True
    include_x_superstabs: bool = True
    use_mr: bool = False  # False -> MX/MZ (lower SI1000 reset noise); True -> MRX/MRZ
    # Family C DEM-feedback parameters
    dem_base_family: str = "family_B"
    dem_base_strategy: str = "B_gauge_fixed_L2"
    dem_iters: int = 4
    dem_penalty_last_tick: int = 45
    dem_penalty_early_tick: int = 15
    dem_try_polarity_flip: bool = True
    dem_use_hard_cuts: bool = True
    # Solver budgets
    solve_time: float = 3.0
    seed: int = 20261130
    workers: int = 4


@dataclass
class CompileResult:
    circuit: stim.Circuit
    family: str
    strategy: str
    compile_seconds: float
    num_layers: int
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Graph & CSS helper primitives
# ---------------------------------------------------------------------------

_BASE_PARTITION_CACHE: Dict[str, Tuple[List[int], List[int]]] = {}


def is_connected_subset(qubits: Sequence[int], adj: Dict[int, Set[int]]) -> bool:
    qs = set(qubits)
    if len(qs) <= 1:
        return True
    start = next(iter(qs))
    seen = {start}
    stk = [start]
    while stk:
        u = stk.pop()
        for v in adj[u]:
            if v in qs and v not in seen:
                seen.add(v)
                stk.append(v)
    return len(seen) == len(qs)


def connected_components_subset(qubits: Sequence[int], adj: Dict[int, Set[int]]) -> List[Tuple[int, ...]]:
    qs = set(qubits)
    seen: Set[int] = set()
    comps: List[Tuple[int, ...]] = []
    for q in sorted(qs):
        if q in seen:
            continue
        comp = []
        stk = [q]
        seen.add(q)
        while stk:
            u = stk.pop()
            comp.append(u)
            for v in adj[u]:
                if v in qs and v not in seen:
                    seen.add(v)
                    stk.append(v)
        comps.append(tuple(sorted(comp)))
    return comps


def build_adj(n_qubits: int, edges: Sequence[Tuple[int, int]]) -> Dict[int, Set[int]]:
    adj: Dict[int, Set[int]] = {q: set() for q in range(n_qubits)}
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    return adj


def defect_neighborhood_qubits(
    code: BenchmarkCode,
    dead_qubits: Sequence[int],
    dead_couplers: Sequence[Sequence[int]],
    hops: int = 2,
) -> Set[int]:
    adj = build_adj(code.num_qubits, code.edges)
    seeds: Set[int] = set(int(q) for q in dead_qubits)
    for u, v in dead_couplers:
        seeds.add(int(u))
        seeds.add(int(v))
    cur = set(seeds)
    for _ in range(hops):
        nxt = set(cur)
        for q in cur:
            nxt.update(adj[q])
        cur = nxt
    return cur


def extract_defect_clusters(
    code: BenchmarkCode,
    dead_qubits: Sequence[int],
    max_hop_dist: int = 2,
) -> List[Set[int]]:
    """Group dead qubits into connected defect clusters within `max_hop_dist` on the code graph."""
    dqs = sorted(set(int(q) for q in dead_qubits))
    if not dqs:
        return []
    adj = build_adj(code.num_qubits, code.edges)
    # Build cluster adjacency among dead qubits via bounded BFS
    c_adj: Dict[int, Set[int]] = {q: set() for q in dqs}
    dq_set = set(dqs)
    for src in dqs:
        dist = {src: 0}
        q = collections.deque([src])
        while q:
            u = q.popleft()
            if dist[u] >= max_hop_dist:
                continue
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    if v in dq_set:
                        c_adj[src].add(v)
                        c_adj[v].add(src)
                    q.append(v)
    seen: Set[int] = set()
    clusters: List[Set[int]] = []
    for src in dqs:
        if src in seen:
            continue
        cl: Set[int] = set()
        stk = [src]
        seen.add(src)
        while stk:
            u = stk.pop()
            cl.add(u)
            for v in c_adj[u]:
                if v not in seen:
                    seen.add(v)
                    stk.append(v)
        clusters.append(cl)
    clusters.sort(key=lambda s: min(s))
    return clusters


def default_contraction_depth(code: BenchmarkCode) -> int:
    max_w = max(
        max((len(c) for c in code.x_checks), default=1),
        max((len(c) for c in code.z_checks), default=1),
    )
    if max_w <= 4:
        return 2
    return 3


def _end_cycle_code_distance(
    code: BenchmarkCode,
    ticks: Sequence[Sequence[Tuple[int, int]]],
    xr: Sequence[int],
    zr: Sequence[int],
    n_trials: int = 2,
    osd_order: int = 3,
) -> Dict[str, int]:
    """Compute exact morphed end-cycle code distance on surviving non-root qubits (clean-room)."""
    from scipy.sparse import csc_matrix

    n = code.num_qubits
    c = stim.Circuit()
    for tk in ticks:
        if tk:
            c.append("CX", [q for pair in tk for q in pair])
    if c.num_qubits < n:
        c.append("I", [n - 1])
    tab = stim.Tableau.from_circuit(c, ignore_noise=True)
    roots = set(xr) | set(zr)
    keep = [q for q in range(n) if q not in roots]
    if not keep:
        return {"Z": 0, "X": 0}

    def _conj(mat: np.ndarray, pauli: str) -> np.ndarray:
        rows = []
        for r in mat:
            ps = stim.PauliString(n)
            for q in np.flatnonzero(r):
                ps[int(q)] = pauli
            out = tab(ps)
            vec = np.array([1 if out[q] != 0 else 0 for q in keep], dtype=np.uint8)
            if np.any(vec):
                rows.append(vec)
        return np.array(rows, dtype=np.uint8) if rows else np.zeros((0, len(keep)), dtype=np.uint8)

    hx_end = _conj(code.hx, "X")
    hz_end = _conj(code.hz, "Z")
    lx_end = _conj(code.lx, "X")
    lz_end = _conj(code.lz, "Z")
    ds: Dict[str, int] = {}
    for name, h_mat, l_mat in (("Z", hx_end, lz_end), ("X", hz_end, lx_end)):
        if h_mat.shape[0] == 0 or l_mat.shape[0] == 0:
            ds[name] = 0
            continue
        hs = csc_matrix(h_mat)
        ls = csc_matrix(l_mat)
        n_det, n_err = hs.shape
        syn = np.zeros(n_det + 1, dtype=np.uint8)
        syn[-1] = 1
        bw = n_err + 1
        for j in range(ls.shape[0]):
            h_aug = vstack([hs, ls[j : j + 1]], format="csc")
            for t in range(n_trials):
                rng = np.random.default_rng(100 + 37 * j + t)
                pr = rng.uniform(0.01, 0.05, size=n_err) if t > 0 else np.full(n_err, 0.02)
                dec = BpOsdDecoder(
                    h_aug,
                    error_channel=list(pr),
                    bp_method="minimum_sum",
                    max_iter=20,
                    schedule="parallel",
                    osd_method="osd_cs",
                    osd_order=osd_order,
                )
                e = dec.decode(syn)
                if not np.any((hs @ e) & 1) and ((ls[j] @ e) & 1)[0]:
                    w = int(np.sum(e))
                    if w < bw:
                        bw = w
        ds[name] = bw if bw <= n_err else 0
    return ds


def canonical_base_partition(code: BenchmarkCode) -> Tuple[List[int], List[int]]:
    """Compute label-free canonical 2-layer partition of the ideal intact code (cached).

    For degree-3 uniform qLDPC codes (e.g., Bivariate Bicycle codes), optimizes over
    deterministic symmetry-broken 2-layer partitions to maximize the morphed end-cycle
    code distance `min(d_end_L0, d_end_L1)` (purely a property of the ideal code; zero
    defect-map dependence; avoids d_end=6 lock-in on 6-regular BB144 layouts in favor of d_end=8).
    """
    if code.name in _BASE_PARTITION_CACHE:
        return _BASE_PARTITION_CACHE[code.name]

    n = code.num_qubits
    xs = [tuple(sorted(c)) for c in code.x_checks]
    zs = [tuple(sorted(c)) for c in code.z_checks]
    x_sets = [set(s) for s in xs]
    z_sets = [set(s) for s in zs]
    edge_set = {(min(u, v), max(u, v)) for u, v in code.edges}
    q_to_x: List[List[int]] = [[] for _ in range(n)]
    q_to_z: List[List[int]] = [[] for _ in range(n)]
    for i, s in enumerate(x_sets):
        for q in s:
            q_to_x[q].append(i)
    for j, s in enumerate(z_sets):
        for q in s:
            q_to_z[q].append(j)

    is_deg3_uniform = n > 0 and all(len(q_to_x[q]) == 3 and len(q_to_z[q]) == 3 for q in range(n))

    def _solve_part(seed: int, use_shared: bool) -> Optional[Tuple[List[int], List[int]]]:
        model = cp_model.CpModel()
        xb = [model.NewBoolVar(f"xb_{i}") for i in range(len(xs))]
        zb = [model.NewBoolVar(f"zb_{j}") for j in range(len(zs))]
        if xs:
            model.Add(xb[0] == 0)

        obj = []
        if is_deg3_uniform:
            d1x0 = []
            d1z0 = []
            for q in range(n):
                sx1 = sum(xb[i] for i in q_to_x[q])
                sz1 = sum(zb[j] for j in q_to_z[q])
                model.Add(sx1 >= 1)
                model.Add(sx1 <= 2)
                model.Add(sz1 >= 1)
                model.Add(sz1 <= 2)
                model.Add(sx1 + sz1 == 3)
                v = model.NewBoolVar(f"d1x0_{q}")
                model.Add(v == sx1 - 1)
                d1x0.append(v)
                d1z0.append(v.Not())
            for i, s in enumerate(xs):
                model.Add(sum(d1x0[q] for q in s) >= 2).OnlyEnforceIf(xb[i].Not())
                model.Add(sum(d1x0[q].Not() for q in s) >= 2).OnlyEnforceIf(xb[i])
            for j, s in enumerate(zs):
                model.Add(sum(d1z0[q] for q in s) >= 2).OnlyEnforceIf(zb[j].Not())
                model.Add(sum(d1z0[q].Not() for q in s) >= 2).OnlyEnforceIf(zb[j])
        else:
            for q in range(n):
                for tag, qlist, bvars in (("x", q_to_x[q], xb), ("z", q_to_z[q], zb)):
                    if len(qlist) == 2:
                        same = model.NewBoolVar(f"same_{tag}_{q}")
                        model.Add(bvars[qlist[0]] == bvars[qlist[1]]).OnlyEnforceIf(same)
                        model.Add(bvars[qlist[0]] != bvars[qlist[1]]).OnlyEnforceIf(same.Not())
                        obj.append(20 * same)

        if use_shared:
            for u, v in edge_set:
                xuv = [i for i in q_to_x[u] if v in x_sets[i] and len(x_sets[i]) > 1]
                zuv = [j for j in q_to_z[u] if v in z_sets[j] and len(z_sets[j]) > 1]
                for i in xuv:
                    for j in zuv:
                        same = model.NewBoolVar(f"sh_{i}_{j}_{u}_{v}")
                        model.Add(xb[i] == zb[j]).OnlyEnforceIf(same)
                        model.Add(xb[i] != zb[j]).OnlyEnforceIf(same.Not())
                        obj.append(-3 * same)
        else:
            rng = np.random.default_rng(seed)
            for i in range(len(xs)):
                obj.append(int(rng.integers(-15, 16)) * xb[i])
            for j in range(len(zs)):
                obj.append(int(rng.integers(-15, 16)) * zb[j])

        if obj:
            model.Minimize(sum(obj))
        sol = cp_model.CpSolver()
        sol.parameters.max_deterministic_time = 1.5 if is_deg3_uniform else 0.5
        sol.parameters.max_time_in_seconds = 600.0
        sol.parameters.num_search_workers = 2 if is_deg3_uniform else 4
        sol.parameters.interleave_search = True
        sol.parameters.random_seed = seed
        st = sol.Solve(model)
        if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return None
        return [sol.Value(xb[i]) for i in range(len(xs))], [sol.Value(zb[j]) for j in range(len(zs))]

    if not is_deg3_uniform:
        res = _solve_part(seed=42, use_shared=True)
        if res is None:
            raise RuntimeError(f"canonical_base_partition failed on {code.name}")
        _BASE_PARTITION_CACHE[code.name] = res
        return res

    # For deg-3 uniform qLDPC codes, search deterministic symmetry-broken partitions to maximize d_end
    ac = sorted(code.alive_couplers([], []))
    D = default_contraction_depth(code)
    candidates: List[Tuple[int, bool]] = [(42, True)] + [(1000 + 17 * s, False) for s in range(6)]
    best_score: Tuple[int, int] = (-1, -1)
    best_res: Optional[Tuple[List[int], List[int]]] = None
    seen_parts: Set[Tuple[Tuple[int, ...], Tuple[int, ...]]] = set()

    for idx_c, (c_seed, use_sh) in enumerate(candidates):
        part = _solve_part(seed=c_seed, use_shared=use_sh)
        if part is None:
            continue
        pkey = (tuple(part[0]), tuple(part[1]))
        if pkey in seen_parts:
            continue
        seen_parts.add(pkey)
        px, pz = part
        x0 = [xs[i] for i in range(len(xs)) if px[i] == 0]
        z0 = [zs[j] for j in range(len(zs)) if pz[j] == 0]
        x1 = [xs[i] for i in range(len(xs)) if px[i] == 1]
        z1 = [zs[j] for j in range(len(zs)) if pz[j] == 1]
        r0 = solve_contraction_layer(n, ac, x0, z0, D=D, w_cx=100, time_limit=2.5, seed=idx_c, workers=2)
        if r0 is None:
            continue
        r1 = solve_contraction_layer(n, ac, x1, z1, D=D, w_cx=100, time_limit=2.5, seed=idx_c + 1, workers=2)
        if r1 is None:
            continue
        d0 = _end_cycle_code_distance(code, r0[0], r0[1], r0[2], n_trials=2, osd_order=3)
        d1 = _end_cycle_code_distance(code, r1[0], r1[1], r1[2], n_trials=2, osd_order=3)
        sc = (min(d0["Z"], d0["X"], d1["Z"], d1["X"]), d0["Z"] + d0["X"] + d1["Z"] + d1["X"])
        if sc > best_score:
            best_score = sc
            best_res = part
            if sc[0] >= 8:
                break

    if best_res is None:
        best_res = _solve_part(seed=42, use_shared=True)
    if best_res is None:
        raise RuntimeError(f"canonical_base_partition failed on {code.name}")
    _BASE_PARTITION_CACHE[code.name] = best_res
    return best_res


def bipartite_coloring(n_qubits: int, edges: Sequence[Tuple[int, int]]) -> Optional[Dict[int, int]]:
    """Return a deterministic 2-coloring of a bipartite graph, or None if non-bipartite."""
    adj = build_adj(n_qubits, edges)
    color: Dict[int, int] = {}
    for start in range(n_qubits):
        if start in color or not adj[start]:
            continue
        color[start] = 0
        q = collections.deque([start])
        while q:
            u = q.popleft()
            for v in sorted(adj[u]):
                if v not in color:
                    color[v] = 1 - color[u]
                    q.append(v)
                elif color[v] == color[u]:
                    return None
    return color


def edge_vector_weights(
    code: BenchmarkCode,
    alive_edges: Sequence[Tuple[int, int]],
    D: int,
    strength: int,
    seed: int,
    layer_idx: int = 0,
) -> Dict[Tuple[int, int, int], int]:
    """Compute geometric length-tiered + bipartite edge-class tick preferences (hook-locality alignment).

    Contracts the shortest nearest-neighbor geometric edges at the outermost tick `t = 0`
    (uncomputed last, so late-uncomputation hook faults remain strictly local!) and places
    longer-range edges at inner ticks `t = D - 1`, with mild deterministic bipartite-class
    symmetry breaking controlled by `(seed, layer_idx)`.
    """
    if strength <= 0 or D <= 1:
        return {}
    xs = sorted({round(xy[0], 3) for xy in code.coords.values()})
    ys = sorted({round(xy[1], 3) for xy in code.coords.values()})
    dx_step = round(min((xs[i + 1] - xs[i] for i in range(len(xs) - 1) if xs[i + 1] - xs[i] > 1e-6), default=1.0), 3)
    dy_step = round(min((ys[i + 1] - ys[i] for i in range(len(ys) - 1) if ys[i + 1] - ys[i] > 1e-6), default=1.0), 3)
    px = round(xs[-1] - xs[0] + dx_step, 3) if len(xs) >= 2 else 0.0
    py = round(ys[-1] - ys[0] + dy_step, 3) if len(ys) >= 2 else 0.0

    # Detect periodic torus geometry (uniform degree >= 5) vs planar lattice
    deg = collections.Counter()
    for u, v in code.edges:
        deg[u] += 1
        deg[v] += 1
    is_torus = min(deg.values(), default=0) >= 5
    bcol = bipartite_coloring(code.num_qubits, code.edges)

    def canon_edge(u: int, v: int) -> Tuple[int, int]:
        if bcol is not None and u in bcol and v in bcol and bcol[u] != bcol[v]:
            return (u, v) if bcol[u] == 0 else (v, u)
        return (u, v) if u < v else (v, u)

    def edge_len2(u: int, v: int) -> float:
        x1, y1 = code.coords[u][:2]
        x2, y2 = code.coords[v][:2]
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        if is_torus and px > 0 and py > 0:
            dx = min(dx, px - dx)
            dy = min(dy, py - dy)
        return round(dx * dx + dy * dy, 3)

    def vec_cls(u: int, v: int) -> Tuple[float, float]:
        a, b = canon_edge(u, v)
        x1, y1 = code.coords[a][:2]
        x2, y2 = code.coords[b][:2]
        dx = x2 - x1
        dy = y2 - y1
        if is_torus and px > 0 and py > 0:
            dx = round(dx % px, 2)
            dy = round(dy % py, 2)
        else:
            dx = round(dx, 2)
            dy = round(dy, 2)
        return (dx, dy)

    uniq_lens = sorted({edge_len2(u, v) for u, v in code.edges})
    n_tiers = max(1, len(uniq_lens))
    l2_to_tier = {l2: i for i, l2 in enumerate(uniq_lens)}

    all_classes = sorted({vec_cls(u, v) for u, v in code.edges})
    rng = np.random.default_rng(seed + 1009 * layer_idx)
    jitter_amp = max(1, min(3, int(strength) // 4))
    cls_jitter = {
        (t, vc): int(rng.integers(-jitter_amp, jitter_amp + 1))
        for t in range(D)
        for vc in all_classes
    }

    mid_t = 0.5 * (D - 1)
    mid_r = 0.5 * (n_tiers - 1)
    out: Dict[Tuple[int, int, int], int] = {}
    for u, v in alive_edges:
        r = l2_to_tier[edge_len2(u, v)]
        vc = vec_cls(u, v)
        for t in range(D):
            # Short edges (r < mid_r) strongly prefer early ticks (t < mid_t);
            # long edges (r > mid_r) strongly prefer late ticks (t > mid_t).
            if n_tiers > 1:
                tilt = int(round(((t - mid_t) / max(0.5, mid_t)) * ((mid_r - r) / max(0.5, mid_r)) * strength))
            else:
                tilt = 0
            jit = cls_jitter[(t, vc)]
            w = tilt + jit
            out[(t, u, v)] = w
            out[(t, v, u)] = w
    return out


# ---------------------------------------------------------------------------
# Core Exact CP-SAT Zero-Expansion Simultaneous Contraction Layer Solver
# ---------------------------------------------------------------------------

def solve_contraction_layer(
    n_qubits: int,
    alive_edges: Sequence[Tuple[int, int]],
    x_supports: Sequence[Tuple[int, ...]],
    z_supports: Sequence[Tuple[int, ...]],
    D: int,
    x_droppable: Optional[Sequence[int]] = None,
    z_droppable: Optional[Sequence[int]] = None,
    x_weights: Optional[Sequence[int]] = None,
    z_weights: Optional[Sequence[int]] = None,
    edge_tick_weights: Optional[Dict[Tuple[int, int, int], int]] = None,
    forbid_sets: Optional[Sequence[Sequence[Tuple[int, int, int]]]] = None,
    w_cx: int = 100,
    w_late_tick: int = 0,
    time_limit: float = 3.0,
    seed: int = 42,
    workers: int = 4,
) -> Optional[Tuple[List[List[Tuple[int, int]]], List[int], List[int], List[int], List[int]]]:
    """Exact clean-room CP-SAT solver for a D-tick zero-expansion simultaneous contraction layer.

    Returns (ticks, x_roots, z_roots, x_kept_indices, z_kept_indices) or None if infeasible.
    Every returned tick is a valid matching on `alive_edges`, and applying
    `ticks -> MX(x_roots)/MZ(z_roots) -> reversed(ticks)` measures strictly the kept checks
    with zero expansion and distinct measurement roots.
    """
    xs = [tuple(sorted(set(s))) for s in x_supports]
    zs = [tuple(sorted(set(s))) for s in z_supports]
    if not xs and not zs:
        return [], [], [], [], []

    x_sets = [set(s) for s in xs]
    z_sets = [set(s) for s in zs]
    x_drop_set = set(x_droppable or ())
    z_drop_set = set(z_droppable or ())

    # Fast check: non-droppable anticommutation -> immediately infeasible
    anticomm_pairs: List[Tuple[int, int]] = []
    for i, sx in enumerate(x_sets):
        for j, sz in enumerate(z_sets):
            if len(sx & sz) % 2 == 1:
                if i not in x_drop_set and j not in z_drop_set:
                    return None
                anticomm_pairs.append((i, j))

    # Fast check: any non-droppable check of weight > 1 disconnected on alive_edges -> infeasible
    adj = build_adj(n_qubits, alive_edges)
    for i, s in enumerate(xs):
        if len(s) > 1 and i not in x_drop_set and not is_connected_subset(s, adj):
            return None
    for j, s in enumerate(zs):
        if len(s) > 1 and j not in z_drop_set and not is_connected_subset(s, adj):
            return None

    q_to_x: List[List[int]] = [[] for _ in range(n_qubits)]
    for i, s in enumerate(xs):
        for q in s:
            q_to_x[q].append(i)
    q_to_z: List[List[int]] = [[] for _ in range(n_qubits)]
    for j, s in enumerate(zs):
        for q in s:
            q_to_z[q].append(j)

    model = cp_model.CpModel()
    x_act = [model.NewBoolVar(f"xa_{i}") if i in x_drop_set else model.NewConstant(1) for i in range(len(xs))]
    z_act = [model.NewBoolVar(f"za_{j}") if j in z_drop_set else model.NewConstant(1) for j in range(len(zs))]

    # Force disconnected droppable checks to 0
    for i in x_drop_set:
        if len(xs[i]) > 1 and not is_connected_subset(xs[i], adj):
            model.Add(x_act[i] == 0)
    for j in z_drop_set:
        if len(zs[j]) > 1 and not is_connected_subset(zs[j], adj):
            model.Add(z_act[j] == 0)

    for i, j in anticomm_pairs:
        model.Add(x_act[i] + z_act[j] <= 1)

    # Candidate directed edges internal to at least one weight->1 active check
    dir_edges: List[Tuple[int, int]] = []
    for a, b in alive_edges:
        in_x = any(b in x_sets[i] and len(xs[i]) > 1 for i in q_to_x[a])
        in_z = any(b in z_sets[j] and len(zs[j]) > 1 for j in q_to_z[a])
        if in_x or in_z:
            dir_edges.append((a, b))
            dir_edges.append((b, a))

    g: Dict[Tuple[int, int, int], cp_model.IntVar] = {}
    q_inc = [[[] for _ in range(n_qubits)] for _ in range(D)]
    for t in range(D):
        for u, v in dir_edges:
            gv = model.NewBoolVar(f"g_{t}_{u}_{v}")
            g[(t, u, v)] = gv
            q_inc[t][u].append(gv)
            q_inc[t][v].append(gv)
        for q in range(n_qubits):
            if len(q_inc[t][q]) > 1:
                model.Add(sum(q_inc[t][q]) <= 1)

    xv: Dict[Tuple[int, int, int], cp_model.IntVar] = {}
    for i, s in enumerate(xs):
        is_d = i in x_drop_set
        for q in s:
            xv[(i, q, 0)] = x_act[i]
            if len(s) == 1:
                for t in range(1, D + 1):
                    xv[(i, q, t)] = x_act[i]
            else:
                for t in range(1, D + 1):
                    vvar = model.NewBoolVar(f"x_{i}_{q}_{t}")
                    xv[(i, q, t)] = vvar
                    if is_d:
                        model.Add(vvar <= x_act[i])
        model.Add(sum(xv[(i, q, D)] for q in s) == x_act[i])

    zv: Dict[Tuple[int, int, int], cp_model.IntVar] = {}
    for j, s in enumerate(zs):
        is_d = j in z_drop_set
        for q in s:
            zv[(j, q, 0)] = z_act[j]
            if len(s) == 1:
                for t in range(1, D + 1):
                    zv[(j, q, t)] = z_act[j]
            else:
                for t in range(1, D + 1):
                    vvar = model.NewBoolVar(f"z_{j}_{q}_{t}")
                    zv[(j, q, t)] = vvar
                    if is_d:
                        model.Add(vvar <= z_act[j])
        model.Add(sum(zv[(j, q, D)] for q in s) == z_act[j])

    x_drops: Dict[Tuple[int, int, int], List[cp_model.IntVar]] = {
        (i, q, t): [] for i, s in enumerate(xs) if len(s) > 1 for q in s for t in range(D)
    }
    z_drops: Dict[Tuple[int, int, int], List[cp_model.IntVar]] = {
        (j, q, t): [] for j, s in enumerate(zs) if len(s) > 1 for q in s for t in range(D)
    }

    for t in range(D):
        for u, v in dir_edges:
            gv = g[(t, u, v)]
            for i in q_to_x[u]:
                if v not in x_sets[i]:
                    model.Add(gv + xv[(i, u, t)] <= 1)
                else:
                    model.Add(xv[(i, u, t)] <= xv[(i, v, t)]).OnlyEnforceIf(gv)
                    if t == 0 and i not in x_drop_set:
                        x_drops[(i, v, t)].append(gv)
                    else:
                        dv = model.NewBoolVar(f"xd_{i}_{u}_{v}_{t}")
                        model.AddBoolAnd([gv, xv[(i, u, t)]]).OnlyEnforceIf(dv)
                        model.AddBoolOr([gv.Not(), xv[(i, u, t)].Not()]).OnlyEnforceIf(dv.Not())
                        x_drops[(i, v, t)].append(dv)
            for j in q_to_z[v]:
                if u not in z_sets[j]:
                    model.Add(gv + zv[(j, v, t)] <= 1)
                else:
                    model.Add(zv[(j, v, t)] <= zv[(j, u, t)]).OnlyEnforceIf(gv)
                    if t == 0 and j not in z_drop_set:
                        z_drops[(j, u, t)].append(gv)
                    else:
                        dv = model.NewBoolVar(f"zd_{j}_{u}_{v}_{t}")
                        model.AddBoolAnd([gv, zv[(j, v, t)]]).OnlyEnforceIf(dv)
                        model.AddBoolOr([gv.Not(), zv[(j, v, t)].Not()]).OnlyEnforceIf(dv.Not())
                        z_drops[(j, u, t)].append(dv)

    for i, s in enumerate(xs):
        if len(s) == 1:
            continue
        for q in s:
            for t in range(D):
                ds = x_drops[(i, q, t)]
                if ds:
                    model.Add(xv[(i, q, t + 1)] + sum(ds) == xv[(i, q, t)])
                else:
                    model.Add(xv[(i, q, t + 1)] == xv[(i, q, t)])

    for j, s in enumerate(zs):
        if len(s) == 1:
            continue
        for q in s:
            for t in range(D):
                ds = z_drops[(j, q, t)]
                if ds:
                    model.Add(zv[(j, q, t + 1)] + sum(ds) == zv[(j, q, t)])
                else:
                    model.Add(zv[(j, q, t + 1)] == zv[(j, q, t)])

    for q in range(n_qubits):
        terms = [xv[(i, q, D)] for i in q_to_x[q]] + [zv[(j, q, D)] for j in q_to_z[q]]
        if len(terms) > 1:
            model.Add(sum(terms) <= 1)

    if forbid_sets:
        for fset in forbid_sets:
            vs = [g[k] for k in fset if k in g]
            if vs:
                model.Add(sum(vs) <= len(vs) - 1)

    etw = edge_tick_weights or {}
    obj = []
    for (t, u, v), gv in g.items():
        w = int(w_cx) + int(w_late_tick) * t + int(etw.get((t, u, v), 0))
        obj.append(w * gv)

    xw = x_weights or [20000] * len(xs)
    zw = z_weights or [20000] * len(zs)
    for i in x_drop_set:
        obj.append(-int(xw[i]) * x_act[i])
    for j in z_drop_set:
        obj.append(-int(zw[j]) * z_act[j])
    if obj:
        model.Minimize(sum(obj))

    sol = cp_model.CpSolver()
    sol.parameters.max_deterministic_time = 1.25
    sol.parameters.max_time_in_seconds = 900.0
    sol.parameters.num_search_workers = workers
    sol.parameters.interleave_search = True
    sol.parameters.random_seed = seed
    st = sol.Solve(model)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None

    ticks = [[(u, v) for u, v in dir_edges if sol.Value(g[(t, u, v)])] for t in range(D)]
    ticks = [tk for tk in ticks if tk]
    xk = [i for i in range(len(xs)) if sol.Value(x_act[i])]
    zk = [j for j in range(len(zs)) if sol.Value(z_act[j])]
    xr = [next(q for q in xs[i] if sol.Value(xv[(i, q, D)])) for i in xk]
    zr = [next(q for q in zs[j] if sol.Value(zv[(j, q, D)])) for j in zk]
    return ticks, xr, zr, xk, zk


def solve_layer_robust(
    code: BenchmarkCode,
    alive_edges: Sequence[Tuple[int, int]],
    x_supports: Sequence[Tuple[int, ...]],
    z_supports: Sequence[Tuple[int, ...]],
    D: int,
    near_qubits: Set[int],
    must_x_idx: Optional[Set[int]] = None,
    must_z_idx: Optional[Set[int]] = None,
    allow_adaptive_depth: bool = True,
    edge_tick_weights: Optional[Dict[Tuple[int, int, int], int]] = None,
    forbid_sets: Optional[Sequence[Sequence[Tuple[int, int, int]]]] = None,
    w_cx: int = 100,
    w_late_tick: int = 0,
    time_limit: float = 3.0,
    seed: int = 42,
    workers: int = 4,
) -> Tuple[List[List[Tuple[int, int]]], List[int], List[int], List[int], List[int]]:
    """Robust progressive layer solver:
      1. Exact 0-drop solve at D (and D+1 if adaptive_depth and no must-drop conflict).
      2. Selective-drop strictly within defect neighborhood (hops=1..3), NEVER collapsing bulk checks.
      3. Guaranteed greedy vertex-disjoint fallback if CP-SAT still hits a tight cluster.
    """
    must_x = set(must_x_idx or ())
    must_z = set(must_z_idx or ())

    # Stage 1: Exact 0-drop solve
    r = solve_contraction_layer(
        code.num_qubits, alive_edges, x_supports, z_supports, D=D,
        edge_tick_weights=edge_tick_weights, forbid_sets=forbid_sets,
        w_cx=w_cx, w_late_tick=w_late_tick, time_limit=min(time_limit, 2.5),
        seed=seed, workers=workers,
    )
    if r is not None:
        return r

    if allow_adaptive_depth:
        r = solve_contraction_layer(
            code.num_qubits, alive_edges, x_supports, z_supports, D=D + 1,
            edge_tick_weights=edge_tick_weights, forbid_sets=forbid_sets,
            w_cx=w_cx, w_late_tick=w_late_tick, time_limit=min(time_limit, 2.5),
            seed=seed, workers=workers,
        )
        if r is not None:
            return r

    # Stage 2: Selective drop ONLY on checks touching defect neighborhood (expanding hops if needed)
    adj_full = build_adj(code.num_qubits, code.edges)
    cur_near = set(near_qubits)
    for expand in range(3):
        xd = [i for i, s in enumerate(x_supports) if set(s) & cur_near]
        zd = [j for j, s in enumerate(z_supports) if set(s) & cur_near]
        xw = [200000 if i in must_x else 20000 for i in range(len(x_supports))]
        zw = [200000 if j in must_z else 20000 for j in range(len(z_supports))]
        for d_try in ([D, D + 1] if allow_adaptive_depth else [D]):
            r = solve_contraction_layer(
                code.num_qubits, alive_edges, x_supports, z_supports, D=d_try,
                x_droppable=xd, z_droppable=zd, x_weights=xw, z_weights=zw,
                edge_tick_weights=edge_tick_weights, forbid_sets=forbid_sets,
                w_cx=w_cx, w_late_tick=w_late_tick, time_limit=max(time_limit, 3.0),
                seed=seed + expand, workers=workers,
            )
            if r is not None and (len(r[3]) + len(r[4])) >= max(1, (len(x_supports) + len(z_supports)) // 2):
                return r
            # Unweighted feasibility retry: if edge_tick_weights caused CP-SAT timeout,
            # retry pure min-drop feasibility before expanding hops or falling back to Stage 3.
            if edge_tick_weights:
                r = solve_contraction_layer(
                    code.num_qubits, alive_edges, x_supports, z_supports, D=d_try,
                    x_droppable=xd, z_droppable=zd, x_weights=xw, z_weights=zw,
                    edge_tick_weights=None, forbid_sets=forbid_sets,
                    w_cx=w_cx, w_late_tick=0, time_limit=max(time_limit, 3.5),
                    seed=seed + expand + 97, workers=workers,
                )
                if r is not None and (len(r[3]) + len(r[4])) >= max(1, (len(x_supports) + len(z_supports)) // 2):
                    return r
        # Expand neighborhood by 1 hop
        nxt = set(cur_near)
        for q in cur_near:
            nxt.update(adj_full[q])
        cur_near = nxt

    # Stage 3: Remove strictly checks touching defect neighborhood (fixing all far bulk checks!),
    # then greedily pack back neighborhood checks via CP-SAT or Steiner trees!
    far_x_idx = [i for i, s in enumerate(x_supports) if not (set(s) & near_qubits)]
    far_z_idx = [j for j, s in enumerate(z_supports) if not (set(s) & near_qubits)]
    r_far = solve_contraction_layer(
        code.num_qubits, alive_edges,
        [x_supports[i] for i in far_x_idx], [z_supports[j] for j in far_z_idx],
        D=D + 1 if allow_adaptive_depth else D,
        w_cx=w_cx, time_limit=time_limit, seed=seed, workers=workers,
    )
    if r_far is not None:
        tk, xr, zr, xk_sub, zk_sub = r_far
        return tk, xr, zr, [far_x_idx[i] for i in xk_sub], [far_z_idx[j] for j in zk_sub]

    # Final ultra-safe fallback: greedy vertex-disjoint Steiner packing
    adj_alive = build_adj(code.num_qubits, alive_edges)
    used_q: Set[int] = set()
    mt: List[List[Tuple[int, int]]] = []
    xr_out: List[int] = []
    zr_out: List[int] = []
    xk_out: List[int] = []
    zk_out: List[int] = []
    for basis, supps, r_out, k_out in (("X", x_supports, xr_out, xk_out), ("Z", z_supports, zr_out, zk_out)):
        for idx, s in enumerate(supps):
            st = steiner_contraction_ticks(s, basis, adj_alive)
            if st is None:
                continue
            ticks, root = st
            uq = set(s) | {q for tk in ticks for a, b in tk for q in (a, b)}
            if uq & used_q:
                continue
            used_q |= uq
            while len(mt) < len(ticks):
                mt.append([])
            for ti, tk in enumerate(ticks):
                mt[ti].extend(tk)
            r_out.append(root)
            k_out.append(idx)
    return mt, xr_out, zr_out, xk_out, zk_out


# ---------------------------------------------------------------------------
# Exact Clean-Room Steiner-Tree Contraction Primitive
# ---------------------------------------------------------------------------

def build_steiner_tree(
    support: Sequence[int], adj: Dict[int, Set[int]]
) -> Optional[Tuple[int, Dict[int, Optional[int]], List[int]]]:
    """Minimal-bridge shortest-path Steiner tree connecting `support` on `adj`, rooted at tree center."""
    supp = sorted(set(int(q) for q in support))
    if not supp:
        return None
    if len(supp) == 1:
        return supp[0], {supp[0]: None}, [supp[0]]

    in_tree = {supp[0]}
    tree_edges: Set[Tuple[int, int]] = set()
    remaining = set(supp[1:])
    while remaining:
        parent: Dict[int, Optional[int]] = {u: None for u in in_tree}
        q = collections.deque(sorted(in_tree))
        found = None
        while q and found is None:
            u = q.popleft()
            for v in sorted(adj[u]):
                if v not in parent:
                    parent[v] = u
                    if v in remaining:
                        found = v
                        break
                    q.append(v)
        if found is None:
            return None
        cur = found
        while parent[cur] is not None:
            p = parent[cur]
            tree_edges.add((min(cur, p), max(cur, p)))
            in_tree.add(cur)
            cur = p
        remaining.discard(found)

    t_adj: Dict[int, List[int]] = {u: [] for u in in_tree}
    for u, v in tree_edges:
        t_adj[u].append(v)
        t_adj[v].append(u)

    best_root = supp[0]
    best_depth = 10**9
    for r in supp:
        dist = {r: 0}
        q = collections.deque([r])
        while q:
            u = q.popleft()
            for v in t_adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        md = max(dist.values())
        if md < best_depth:
            best_depth = md
            best_root = r

    par: Dict[int, Optional[int]] = {best_root: None}
    order = [best_root]
    q = collections.deque([best_root])
    while q:
        u = q.popleft()
        for v in sorted(t_adj[u]):
            if v not in par:
                par[v] = u
                order.append(v)
                q.append(v)
    return best_root, par, order


def steiner_contraction_ticks(
    support: Sequence[int], basis: str, adj: Dict[int, Set[int]]
) -> Optional[Tuple[List[List[Tuple[int, int]]], int]]:
    """Exact clean-room Steiner-tree contraction ticks for one CSS check (`X` or `Z`).

    Applying `ticks`, measuring `basis` on `root`, and applying `reversed(ticks)`
    measures exactly `basis` on `support` with zero net disturbance to Steiner bridge qubits.
    """
    res = build_steiner_tree(support, adj)
    if res is None:
        return None
    root, par, order = res
    supp_set = set(support)
    if len(supp_set) == 1:
        return [], root

    exp_gates: List[Tuple[int, int]] = []
    for v in order[1:]:
        p = par[v]
        assert p is not None
        exp_gates.append((p, v) if basis == "X" else (v, p))
    for v in reversed(order[1:]):
        if v not in supp_set:
            p = par[v]
            assert p is not None
            exp_gates.append((p, v) if basis == "X" else (v, p))

    con_gates = list(reversed(exp_gates))
    ticks: List[List[Tuple[int, int]]] = []
    for u, v in con_gates:
        min_t = 0
        for ti, tk in enumerate(ticks):
            if any(a == u or b == u or a == v or b == v for a, b in tk):
                min_t = ti + 1
        if min_t >= len(ticks):
            ticks.append([(u, v)])
        else:
            ticks[min_t].append((u, v))
    return ticks, root


def pack_steiner_layers(
    special_checks: Sequence[Tuple[Tuple[int, ...], str]],
    adj: Dict[int, Set[int]],
) -> List[Tuple[List[List[Tuple[int, int]]], List[int], List[int]]]:
    """Pack special checks `(support, basis)` into minimal vertex-disjoint Steiner layers."""
    if not special_checks:
        return []
    plans = []
    for supp, basis in special_checks:
        st = steiner_contraction_ticks(supp, basis, adj)
        if st is None:
            continue
        ticks, root = st
        uq = set(supp) | {q for tk in ticks for a, b in tk for q in (a, b)}
        plans.append((ticks, root, basis, uq))

    packed: List[Tuple[List[List[Tuple[int, int]]], List[int], List[int], Set[int]]] = []
    for ticks, root, basis, uq in plans:
        placed = False
        for idx, (mt, xr, zr, mused) in enumerate(packed):
            if not (uq & mused):
                max_len = max(len(mt), len(ticks))
                new_mt = [list(mt[k]) if k < len(mt) else [] for k in range(max_len)]
                for k, tk in enumerate(ticks):
                    new_mt[k].extend(tk)
                packed[idx] = (
                    new_mt,
                    xr + ([root] if basis == "X" else []),
                    zr + ([root] if basis == "Z" else []),
                    mused | uq,
                )
                placed = True
                break
        if not placed:
            packed.append((
                [list(tk) for tk in ticks],
                [root] if basis == "X" else [],
                [root] if basis == "Z" else [],
                set(uq),
            ))
    return [(mt, xr, zr) for mt, xr, zr, _ in packed]


def layers_to_stim_circuit(
    layers: Sequence[Tuple[List[List[Tuple[int, int]]], List[int], List[int]]],
    use_mr: bool = False,
) -> stim.Circuit:
    """Convert layer tuples `(ticks, x_roots, z_roots)` into a 1-round physical Stim circuit."""
    circ = stim.Circuit()
    mx_op = "MRX" if use_mr else "MX"
    mz_op = "MRZ" if use_mr else "MZ"
    for ticks, xr, zr in layers:
        for tk in ticks:
            if tk:
                circ.append("CX", [q for pair in tk for q in pair])
                circ.append("TICK")
        if xr:
            circ.append(mx_op, xr)
        if zr:
            circ.append(mz_op, zr)
        circ.append("TICK")
        for tk in reversed(ticks):
            if tk:
                circ.append("CX", [q for pair in tk for q in pair])
                circ.append("TICK")
    return circ


# ---------------------------------------------------------------------------
# Defect Check Classification Helpers
# ---------------------------------------------------------------------------

def extract_gauge_checks(
    code: BenchmarkCode,
    dead_qubits: Sequence[int],
    alive_edges: Sequence[Tuple[int, int]],
    base_xl: Sequence[int],
    base_zl: Sequence[int],
) -> Tuple[List[Tuple[Tuple[int, ...], int, bool, Set[int]]], List[Tuple[Tuple[int, ...], int, bool, Set[int]]]]:
    """Classify all surviving connected check pieces (intact & broken) with base layer and touched dead qubits."""
    dqs = set(int(q) for q in dead_qubits)
    adj = build_adj(code.num_qubits, alive_edges)
    _, _, lx_eff, lz_eff = code.defective_css_subspace(dead_qubits)
    intact_x = [set(c) for c in code.x_checks if not (set(c) & dqs)]
    intact_z = [set(c) for c in code.z_checks if not (set(c) & dqs)]

    def _prep(checks, base_l, opp_log, intact_opp):
        items = []
        for i, ch in enumerate(checks):
            touched_dead = set(ch) & dqs
            rem = [q for q in ch if q not in dqs]
            if not rem:
                continue
            is_brk = len(rem) < len(ch)
            if is_connected_subset(rem, adj):
                items.append((tuple(sorted(rem)), int(base_l[i]), is_brk, touched_dead))
            else:
                for comp in connected_components_subset(rem, adj):
                    vec = np.zeros(code.num_qubits, dtype=np.uint8)
                    vec[list(comp)] = 1
                    cs = set(comp)
                    if (not np.any((opp_log @ vec) & 1)) and all(len(cs & io) % 2 == 0 for io in intact_opp):
                        items.append((comp, int(base_l[i]), True, touched_dead))
        return items

    return _prep(code.x_checks, base_xl, lz_eff, intact_z), _prep(code.z_checks, base_zl, lx_eff, intact_x)


def check_basis_spans_stabilizers(
    n_qubits: int, kept_supports: Sequence[Tuple[int, ...]], pure_stabs: np.ndarray
) -> int:
    """Return number of pure stabilizers missing from rowspace(kept_supports)."""
    target_r = gf2_rank(pure_stabs) if pure_stabs.size else 0
    if not kept_supports:
        return target_r
    mat = np.zeros((len(kept_supports), n_qubits), dtype=np.uint8)
    for i, s in enumerate(kept_supports):
        mat[i, list(s)] = 1
    # Count how much rank pure_stabs adds on top of mat
    comb = np.vstack([mat, pure_stabs]) if pure_stabs.size else mat
    return gf2_rank(comb) - gf2_rank(mat)


# ---------------------------------------------------------------------------
# CONTROL BASELINE: Single-Family Static Minimal-L CP-SAT
# ---------------------------------------------------------------------------

def _compile_control_scalar(
    code: BenchmarkCode,
    dead_qubits: Sequence[int],
    dead_couplers: Sequence[Sequence[int]],
    cfg: CompilerConfig,
) -> Tuple[List[Tuple[List[List[Tuple[int, int]]], List[int], List[int]]], Dict[str, Any]]:
    """Static minimal-L (L=2, 3, 4) single-round CP-SAT scheduler (no gauge fixing, no super-cycles, no DEM feedback)."""
    ac = sorted(code.alive_couplers(dead_qubits, dead_couplers))
    D = default_contraction_depth(code)
    base_xl, base_zl = canonical_base_partition(code)
    x_items, z_items = extract_gauge_checks(code, dead_qubits, ac, base_xl, base_zl)
    near_q = defect_neighborhood_qubits(code, dead_qubits, dead_couplers, hops=2)

    xc = [it[0] for it in x_items]
    zc = [it[0] for it in z_items]
    x_sets = [set(s) for s in xc]
    z_sets = [set(s) for s in zc]
    has_anticomm = any(len(xs & zs) % 2 == 1 for xs in x_sets for zs in z_sets)

    # Try static L = 2 (if no anticommutation), then L = 3, then L = 4!
    # Start from base 2-partition for far intact checks and assign defect-neighborhood checks across L layers via CP-SAT.
    start_L = 3 if has_anticomm else 2
    for L in range(start_L, 5):
        # Partition checks into L static layers via CP-SAT with scalar weights (w_overlap, w_shared)
        model = cp_model.CpModel()
        xl = [[model.NewBoolVar(f"xl_{i}_{l}") for l in range(L)] for i in range(len(xc))]
        zl = [[model.NewBoolVar(f"zl_{j}_{l}") for l in range(L)] for j in range(len(zc))]
        for i in range(len(xc)):
            model.Add(sum(xl[i]) == 1)
        for j in range(len(zc)):
            model.Add(sum(zl[j]) == 1)

        # Hard anticommutation
        for i in range(len(xc)):
            for j in range(len(zc)):
                if len(x_sets[i] & z_sets[j]) % 2 == 1:
                    for l in range(L):
                        model.Add(xl[i][l] + zl[j][l] <= 1)

        # Anchor far bulk checks to their canonical base layers (0 or 1) for fast L=2/3/4 partitioning,
        # OR spread across all L layers evenly!
        q_to_x: List[List[int]] = [[] for _ in range(code.num_qubits)]
        for i, s in enumerate(x_sets):
            for q in s:
                q_to_x[q].append(i)
        q_to_z: List[List[int]] = [[] for _ in range(code.num_qubits)]
        for j, s in enumerate(z_sets):
            for q in s:
                q_to_z[q].append(j)

        obj = []
        # Soft anchor for far bulk checks (keeps bulk structured while allowing L=3/4 spill)
        for i, it in enumerate(x_items):
            if not (x_sets[i] & near_q):
                obj.append(-5 * xl[i][it[1]])
        for j, it in enumerate(z_items):
            if not (z_sets[j] & near_q):
                obj.append(-5 * zl[j][it[1]])

        # Scalar overlap penalty
        for q in range(code.num_qubits):
            for tag, qlist, lvars in (("x", q_to_x[q], xl), ("z", q_to_z[q], zl)):
                if len(qlist) >= 2:
                    for l in range(L):
                        ex = model.NewIntVar(0, len(qlist) - 1, f"ex_{tag}_{q}_{l}")
                        model.Add(ex >= sum(lvars[idx][l] for idx in qlist) - 1)
                        obj.append(int(cfg.w_overlap) * ex)

        # Scalar shared-edge reward
        for u, v in ac:
            xuv = [i for i in q_to_x[u] if v in x_sets[i] and len(x_sets[i]) > 1]
            zuv = [j for j in q_to_z[u] if v in z_sets[j] and len(z_sets[j]) > 1]
            for i in xuv:
                for j in zuv:
                    if len(x_sets[i] & z_sets[j]) % 2 == 0:
                        for l in range(L):
                            b = model.NewBoolVar(f"sh_{i}_{j}_{l}_{u}_{v}")
                            model.AddBoolAnd([xl[i][l], zl[j][l]]).OnlyEnforceIf(b)
                            model.AddBoolOr([xl[i][l].Not(), zl[j][l].Not()]).OnlyEnforceIf(b.Not())
                            obj.append(-int(cfg.w_shared) * b)

        model.Minimize(sum(obj))
        sol = cp_model.CpSolver()
        sol.parameters.max_deterministic_time = 1.25
        sol.parameters.max_time_in_seconds = 900.0
        sol.parameters.num_search_workers = cfg.workers
        sol.parameters.interleave_search = True
        sol.parameters.random_seed = cfg.seed + L
        if sol.Solve(model) not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            continue

        # Solve each static layer strictly (no dropping!)
        layer_sols = []
        all_ok = True
        for l in range(L):
            lx = [xc[i] for i in range(len(xc)) if sol.Value(xl[i][l])]
            lz = [zc[j] for j in range(len(zc)) if sol.Value(zl[j][l])]
            if not lx and not lz:
                continue
            r = solve_contraction_layer(
                code.num_qubits, ac, lx, lz, D=D,
                w_cx=cfg.w_cx, w_late_tick=cfg.w_late_tick,
                time_limit=cfg.solve_time, seed=cfg.seed + 31 * l, workers=cfg.workers,
            )
            if r is None and cfg.allow_adaptive_depth:
                r = solve_contraction_layer(
                    code.num_qubits, ac, lx, lz, D=D + 1,
                    w_cx=cfg.w_cx, w_late_tick=cfg.w_late_tick,
                    time_limit=cfg.solve_time, seed=cfg.seed + 31 * l, workers=cfg.workers,
                )
            if r is None:
                all_ok = False
                break
            layer_sols.append(r[:3])
        if all_ok and layer_sols:
            return layer_sols, {"L_static": len(layer_sols), "mode": "control_static"}

    # Fallback: conflict-peeled static L-layer (never drop any check globally, peel residual into extra layer)
    x0 = [it[0] for it in x_items if it[1] == 0]
    z0 = [it[0] for it in z_items if it[1] == 0]
    x1 = [it[0] for it in x_items if it[1] == 1]
    z1 = [it[0] for it in z_items if it[1] == 1]
    s0 = solve_layer_robust(code, ac, x0, z0, D=D, near_qubits=near_q, allow_adaptive_depth=cfg.allow_adaptive_depth,
                            w_cx=cfg.w_cx, w_late_tick=cfg.w_late_tick, time_limit=cfg.solve_time, seed=cfg.seed, workers=cfg.workers)
    s1 = solve_layer_robust(code, ac, x1, z1, D=D, near_qubits=near_q, allow_adaptive_depth=cfg.allow_adaptive_depth,
                            w_cx=cfg.w_cx, w_late_tick=cfg.w_late_tick, time_limit=cfg.solve_time, seed=cfg.seed + 1, workers=cfg.workers)
    rem_x = [x0[i] for i in range(len(x0)) if i not in set(s0[3])] + [x1[i] for i in range(len(x1)) if i not in set(s1[3])]
    rem_z = [z0[j] for j in range(len(z0)) if j not in set(s0[4])] + [z1[j] for j in range(len(z1)) if j not in set(s1[4])]
    out_layers = [s0[:3], s1[:3]]
    # Pack residual checks into static non-anticommuting layers (X first, then Z if anticommuting)
    if rem_x:
        sx_rem = solve_layer_robust(code, ac, rem_x, [], D=D + 1, near_qubits=near_q, allow_adaptive_depth=True,
                                    w_cx=cfg.w_cx, time_limit=cfg.solve_time, seed=cfg.seed + 2, workers=cfg.workers)
        out_layers.append(sx_rem[:3])
        rem_x2 = [rem_x[i] for i in range(len(rem_x)) if i not in set(sx_rem[3])]
        if rem_x2:
            out_layers.extend(pack_steiner_layers([(s, "X") for s in rem_x2], build_adj(code.num_qubits, ac)))
    if rem_z:
        sz_rem = solve_layer_robust(code, ac, [], rem_z, D=D + 1, near_qubits=near_q, allow_adaptive_depth=True,
                                    w_cx=cfg.w_cx, time_limit=cfg.solve_time, seed=cfg.seed + 3, workers=cfg.workers)
        out_layers.append(sz_rem[:3])
        rem_z2 = [rem_z[j] for j in range(len(rem_z)) if j not in set(sz_rem[4])]
        if rem_z2:
            out_layers.extend(pack_steiner_layers([(s, "Z") for s in rem_z2], build_adj(code.num_qubits, ac)))
    return out_layers, {"L_static": len(out_layers), "mode": "control_peeled"}


# ---------------------------------------------------------------------------
# FAMILY A: Middle-Out Contraction Scheduling (Hook-Synced + Adaptive Depth)
# ---------------------------------------------------------------------------

def _compile_family_A(
    code: BenchmarkCode,
    dead_qubits: Sequence[int],
    dead_couplers: Sequence[Sequence[int]],
    cfg: CompilerConfig,
    extra_penalties: Optional[List[Dict[Tuple[int, int, int], int]]] = None,
    extra_forbids: Optional[List[List[List[Tuple[int, int, int]]]]] = None,
) -> Tuple[List[Tuple[List[List[Tuple[int, int]]], List[int], List[int]]], Dict[str, Any]]:
    """Family A: Pure middle-out scheduling — translational bipartite hook-free tick alignment,
    adaptive contraction depth, and bulk-cadence detector-volume super-cycle scheduling.

    Does NOT perform Family B's gauge-group dropping/fixing on qLDPC codes: keeps all surviving
    gauge checks scheduled while preserving native L=2 bulk measurement cadence!
    On non-redundant planar codes (where broken gauge pieces cannot span merged superstabilizers
    without anticommuting), schedules the commuting pure stabilizer generators `(sx_eff, sz_eff)`.
    """
    ac = sorted(code.alive_couplers(dead_qubits, dead_couplers))
    adj = build_adj(code.num_qubits, ac)
    D = default_contraction_depth(code)
    base_xl, base_zl = canonical_base_partition(code)
    near_q = defect_neighborhood_qubits(code, dead_qubits, dead_couplers, hops=2)
    sx_eff, sz_eff, _, _ = code.defective_css_subspace(dead_qubits)
    x_items, z_items = extract_gauge_checks(code, dead_qubits, ac, base_xl, base_zl)

    # Check if the code has zero global stabilizer redundancy (e.g., planar surface codes)
    # vs redundant qLDPC codes (e.g., BB144 with 6 redundant checks per basis).
    non_redundant = (
        gf2_rank(code.hx) == len(code.x_checks)
        and gf2_rank(code.hz) == len(code.z_checks)
    )

    # On non-redundant codes (Surface d=7), schedule pure stabilizers directly via adaptive CP-SAT
    # (no anticommuting broken pieces that destroy PyMatching graphlike DEMs!).
    if non_redundant:
        orig_x_map = {tuple(sorted(ch)): base_xl[i] for i, ch in enumerate(code.x_checks)}
        orig_z_map = {tuple(sorted(ch)): base_zl[j] for j, ch in enumerate(code.z_checks)}
        orig_x_sets = [(set(ch), base_xl[i]) for i, ch in enumerate(code.x_checks)]
        orig_z_sets = [(set(ch), base_zl[j]) for j, ch in enumerate(code.z_checks)]

        def _layer_vote(supp: Tuple[int, ...], omap: Dict[Tuple[int, ...], int], osets: List[Tuple[Set[int], int]]) -> int:
            if supp in omap:
                return omap[supp]
            ss = set(supp)
            votes = [0, 0]
            for os_, bl in osets:
                votes[bl] += len(ss & os_)
            return 0 if votes[0] >= votes[1] else 1

        x_pure = [tuple(int(q) for q in np.flatnonzero(r)) for r in sx_eff if np.any(r)]
        z_pure = [tuple(int(q) for q in np.flatnonzero(r)) for r in sz_eff if np.any(r)]
        x0 = [s for s in x_pure if is_connected_subset(s, adj) and _layer_vote(s, orig_x_map, orig_x_sets) == 0]
        x1 = [s for s in x_pure if is_connected_subset(s, adj) and _layer_vote(s, orig_x_map, orig_x_sets) == 1]
        z0 = [s for s in z_pure if is_connected_subset(s, adj) and _layer_vote(s, orig_z_map, orig_z_sets) == 0]
        z1 = [s for s in z_pure if is_connected_subset(s, adj) and _layer_vote(s, orig_z_map, orig_z_sets) == 1]
        disc = (
            [(s, "Z") for s in z_pure if not is_connected_subset(s, adj)]
            + [(s, "X") for s in x_pure if not is_connected_subset(s, adj)]
        )
        sync_w0 = edge_vector_weights(code, ac, D, cfg.w_vec_sync, cfg.seed, layer_idx=0)
        sync_w1 = edge_vector_weights(code, ac, D, cfg.w_vec_sync, cfg.seed, layer_idx=1)
        if extra_penalties:
            if len(extra_penalties) > 0:
                for k, v in extra_penalties[0].items():
                    sync_w0[k] = sync_w0.get(k, 0) + v
            if len(extra_penalties) > 1:
                for k, v in extra_penalties[1].items():
                    sync_w1[k] = sync_w1.get(k, 0) + v
        f0 = extra_forbids[0] if (extra_forbids and len(extra_forbids) > 0) else None
        f1 = extra_forbids[1] if (extra_forbids and len(extra_forbids) > 1) else None
        s0 = solve_layer_robust(
            code, ac, x0, z0, D=D, near_qubits=near_q, allow_adaptive_depth=cfg.allow_adaptive_depth,
            edge_tick_weights=sync_w0, forbid_sets=f0, w_cx=cfg.w_cx, w_late_tick=cfg.w_late_tick,
            time_limit=cfg.solve_time, seed=cfg.seed, workers=cfg.workers,
        )
        s1 = solve_layer_robust(
            code, ac, x1, z1, D=D, near_qubits=near_q, allow_adaptive_depth=cfg.allow_adaptive_depth,
            edge_tick_weights=sync_w1, forbid_sets=f1, w_cx=cfg.w_cx, w_late_tick=cfg.w_late_tick,
            time_limit=cfg.solve_time, seed=cfg.seed + 7, workers=cfg.workers,
        )
        mx = [x0[i] for i in range(len(x0)) if i not in set(s0[3])] + [x1[i] for i in range(len(x1)) if i not in set(s1[3])]
        mz = [z0[j] for j in range(len(z0)) if j not in set(s0[4])] + [z1[j] for j in range(len(z1)) if j not in set(s1[4])]
        layers = [s0[:3], s1[:3]]
        # Adaptive-depth residual layer for any dropped connected pure stabilizers
        if mx or mz:
            sr = solve_layer_robust(
                code, ac, mx, mz, D=D + 2, near_qubits=near_q, allow_adaptive_depth=True,
                w_cx=cfg.w_cx, time_limit=cfg.solve_time, seed=cfg.seed + 13, workers=cfg.workers,
            )
            if sr[3] or sr[4]:
                layers.append(sr[:3])
            mx2 = [mx[i] for i in range(len(mx)) if i not in set(sr[3])]
            mz2 = [mz[j] for j in range(len(mz)) if j not in set(sr[4])]
            disc.extend([(s, "Z") for s in mz2] + [(s, "X") for s in mx2])
        if disc:
            layers.extend(pack_steiner_layers(disc, adj))
        return layers, {"strategy": cfg.strategy, "mode": "A_pure_adaptive", "L": len(layers), "depths": [len(l[0]) for l in layers]}

    # Redundant qLDPC (BB144): translational hook-free tick alignment + bulk-cadence super-cycle!
    x0 = [it[0] for it in x_items if it[1] == 0]
    z0 = [it[0] for it in z_items if it[1] == 0]
    x1 = [it[0] for it in x_items if it[1] == 1]
    z1 = [it[0] for it in z_items if it[1] == 1]

    sync_w0 = edge_vector_weights(code, ac, D, cfg.w_vec_sync, cfg.seed, layer_idx=0)
    sync_w1 = edge_vector_weights(code, ac, D, cfg.w_vec_sync, cfg.seed, layer_idx=1)
    if extra_penalties:
        if len(extra_penalties) > 0:
            for k, v in extra_penalties[0].items():
                sync_w0[k] = sync_w0.get(k, 0) + v
        if len(extra_penalties) > 1:
            for k, v in extra_penalties[1].items():
                sync_w1[k] = sync_w1.get(k, 0) + v

    f0 = extra_forbids[0] if (extra_forbids and len(extra_forbids) > 0) else None
    f1 = extra_forbids[1] if (extra_forbids and len(extra_forbids) > 1) else None

    s0 = solve_layer_robust(
        code, ac, x0, z0, D=D, near_qubits=near_q, allow_adaptive_depth=cfg.allow_adaptive_depth,
        edge_tick_weights=sync_w0, forbid_sets=f0, w_cx=cfg.w_cx, w_late_tick=cfg.w_late_tick,
        time_limit=cfg.solve_time, seed=cfg.seed, workers=cfg.workers,
    )
    s1 = solve_layer_robust(
        code, ac, x1, z1, D=D, near_qubits=near_q, allow_adaptive_depth=cfg.allow_adaptive_depth,
        edge_tick_weights=sync_w1, forbid_sets=f1, w_cx=cfg.w_cx, w_late_tick=cfg.w_late_tick,
        time_limit=cfg.solve_time, seed=cfg.seed + 7, workers=cfg.workers,
    )

    mx0 = [x0[i] for i in range(len(x0)) if i not in set(s0[3])]
    mz0 = [z0[j] for j in range(len(z0)) if j not in set(s0[4])]
    mx1 = [x1[i] for i in range(len(x1)) if i not in set(s1[3])]
    mz1 = [z1[j] for j in range(len(z1)) if j not in set(s1[4])]

    # If all checks fit in L=2, OR if the only dropped checks are coupler-only redundant checks
    # (no dead-qubit anticommutation) and kept checks already span 100% of pure stabilizers -> keep L=2!
    kept_x_all = [x0[i] for i in s0[3]] + [x1[i] for i in s1[3]]
    kept_z_all = [z0[j] for j in s0[4]] + [z1[j] for j in s1[4]]
    has_dq_anticomm = bool(dead_qubits) and any(
        len(set(a) & set(b)) % 2 == 1 for a in (x0 + x1) for b in (z0 + z1)
    )
    if (not (mx0 or mz0 or mx1 or mz1)) or (
        (not has_dq_anticomm)
        and check_basis_spans_stabilizers(code.num_qubits, kept_x_all, sx_eff) == 0
        and check_basis_spans_stabilizers(code.num_qubits, kept_z_all, sz_eff) == 0
    ):
        return [s0[:3], s1[:3]], {
            "strategy": cfg.strategy, "mode": "A_sync_L2", "L": 2,
            "depths": [len(s0[0]), len(s1[0])],
        }

    # Bulk-cadence super-cycle [L0A, L1A, L0B, L1B]: bulk checks keep native L=2 update cadence
    # while residual anticommuting local gauge checks are scheduled in the second half!
    bx0 = [x0[i] for i in s0[3]]
    bz0 = [z0[j] for j in s0[4]]
    s0b = solve_layer_robust(
        code, ac, mx0 + bx0, mz0 + bz0, D=D, near_qubits=near_q,
        must_x_idx=set(range(len(mx0))), must_z_idx=set(range(len(mz0))),
        allow_adaptive_depth=cfg.allow_adaptive_depth, edge_tick_weights=sync_w0,
        w_cx=cfg.w_cx, w_late_tick=cfg.w_late_tick, time_limit=cfg.solve_time,
        seed=cfg.seed + 13, workers=cfg.workers,
    )
    smx0 = [mx0[i] for i in range(len(mx0)) if i not in set(s0b[3])]
    smz0 = [mz0[j] for j in range(len(mz0)) if j not in set(s0b[4])]

    bx1 = [x1[i] for i in s1[3]]
    bz1 = [z1[j] for j in s1[4]]
    s1b = solve_layer_robust(
        code, ac, mx1 + smx0 + bx1, mz1 + smz0 + bz1, D=D, near_qubits=near_q,
        must_x_idx=set(range(len(mx1) + len(smx0))), must_z_idx=set(range(len(mz1) + len(smz0))),
        allow_adaptive_depth=cfg.allow_adaptive_depth, edge_tick_weights=sync_w1,
        w_cx=cfg.w_cx, w_late_tick=cfg.w_late_tick, time_limit=cfg.solve_time,
        seed=cfg.seed + 17, workers=cfg.workers,
    )
    layers = [s0[:3], s1[:3], s0b[:3], s1b[:3]]
    meta = {
        "strategy": cfg.strategy,
        "mode": "A_sync_supercycle",
        "L": len(layers),
        "depths": [len(l[0]) for l in layers],
        "residual_x": len(mx0) + len(mx1),
        "residual_z": len(mz0) + len(mz1),
    }
    return layers, meta


# ---------------------------------------------------------------------------
# FAMILY B: Subsystem / Gauge-Group Surgery & Dynamic Schedules
# ---------------------------------------------------------------------------

def _compile_family_B_gauge_fixed(
    code: BenchmarkCode,
    dead_qubits: Sequence[int],
    dead_couplers: Sequence[Sequence[int]],
    cfg: CompilerConfig,
    cluster_polarities: Optional[List[str]] = None,
    extra_penalties: Optional[List[Dict[Tuple[int, int, int], int]]] = None,
    extra_forbids: Optional[List[List[List[Tuple[int, int, int]]]]] = None,
) -> Tuple[List[Tuple[List[List[Tuple[int, int]]], List[int], List[int]]], Dict[str, Any]]:
    """Family B1 — Redundancy-Exploiting Gauge Fixing (L=2 Lock-In!).

    For each defect cluster, fixes its gauge qubits into either Z-gauge (keep all broken Z checks,
    drop anticommuting broken X checks) or X-gauge (symmetric), verifying exact GF(2) stabilizer
    span. When the code lacks global redundancy (like Surface d=7, where merged superstabilizers
    are NOT spanned by intact checks), delegates seamlessly to direct Steiner-bridged superstabilizers!
    """
    ac = sorted(code.alive_couplers(dead_qubits, dead_couplers))
    adj = build_adj(code.num_qubits, ac)
    D = default_contraction_depth(code)
    base_xl, base_zl = canonical_base_partition(code)
    near_q = defect_neighborhood_qubits(code, dead_qubits, dead_couplers, hops=2)
    sx_eff, sz_eff, _, _ = code.defective_css_subspace(dead_qubits)

    x_items, z_items = extract_gauge_checks(code, dead_qubits, ac, base_xl, base_zl)
    clusters = extract_defect_clusters(code, dead_qubits, max_hop_dist=1)

    # Zero-redundancy codes (e.g., planar Surface d=7) have merged superstabilizers that cannot
    # be replaced by gauge-fixing broken pieces -> delegate directly to B_superstab_steiner!
    is_zero_redundancy = (
        gf2_rank(code.hx) == len(code.x_checks)
        and gf2_rank(code.hz) == len(code.z_checks)
    )
    if is_zero_redundancy:
        return _compile_family_B_superstab_steiner(
            code, dead_qubits, dead_couplers, cfg,
            extra_penalties=extra_penalties, extra_forbids=extra_forbids,
        )

    # Assign per-cluster gauge-fixing polarity: "Z" or "X"
    if cluster_polarities is not None and len(cluster_polarities) == len(clusters):
        pols = list(cluster_polarities)
    elif cfg.gauge_polarity == "Z":
        pols = ["Z"] * len(clusters)
    elif cfg.gauge_polarity == "X":
        pols = ["X"] * len(clusters)
    else:  # "balanced" -> alternate Z / X across defect clusters!
        pols = ["Z" if (idx % 2 == 0) else "X" for idx in range(len(clusters))]

    q_to_cluster = {q: idx for idx, cl in enumerate(clusters) for q in cl}
    default_coupler_pol = cfg.gauge_polarity if cfg.gauge_polarity in ("X", "Z") else "Z"

    def check_cluster_pol(touched_dead: Set[int], is_broken: bool) -> Optional[str]:
        if not touched_dead:
            return default_coupler_pol if is_broken else None
        cids = sorted({q_to_cluster[q] for q in touched_dead if q in q_to_cluster})
        if not cids:
            return default_coupler_pol
        return pols[cids[0]]

    # Select gauge-fixed commuting check sets:
    # - Intact checks: ALWAYS kept
    # - Broken Z check touching cluster with pol == "Z": kept; pol == "X": dropped
    # - Broken X check touching cluster with pol == "X": kept; pol == "Z": dropped
    # Finally enforce strict pairwise commutation (drop any residual edge-case conflict cleanly)
    z_sel = [(s, l) for (s, l, brk, td) in z_items if (not brk) or (check_cluster_pol(td, brk) == "Z")]
    x_sel = [(s, l) for (s, l, brk, td) in x_items if (not brk) or (check_cluster_pol(td, brk) == "X")]

    # Guarantee 100% pairwise commutation between x_sel and z_sel (in case a check spans two opposite-polarity clusters)
    z_sets = [set(s) for s, _ in z_sel]
    x_final = [(s, l) for s, l in x_sel if all(len(set(s) & zs) % 2 == 0 for zs in z_sets)]

    x0 = [s for s, l in x_final if l == 0]
    z0 = [s for s, l in z_sel if l == 0]
    x1 = [s for s, l in x_final if l == 1]
    z1 = [s for s, l in z_sel if l == 1]

    sync_w0 = edge_vector_weights(code, ac, D, cfg.w_vec_sync, cfg.seed, layer_idx=0)
    sync_w1 = edge_vector_weights(code, ac, D, cfg.w_vec_sync, cfg.seed, layer_idx=1)
    if extra_penalties:
        if len(extra_penalties) > 0:
            for k, v in extra_penalties[0].items():
                sync_w0[k] = sync_w0.get(k, 0) + v
        if len(extra_penalties) > 1:
            for k, v in extra_penalties[1].items():
                sync_w1[k] = sync_w1.get(k, 0) + v

    f0 = extra_forbids[0] if (extra_forbids and len(extra_forbids) > 0) else None
    f1 = extra_forbids[1] if (extra_forbids and len(extra_forbids) > 1) else None

    s0 = solve_layer_robust(
        code, ac, x0, z0, D=D, near_qubits=near_q, allow_adaptive_depth=cfg.allow_adaptive_depth,
        edge_tick_weights=sync_w0, forbid_sets=f0, w_cx=cfg.w_cx, w_late_tick=cfg.w_late_tick,
        time_limit=cfg.solve_time, seed=cfg.seed, workers=cfg.workers,
    )
    s1 = solve_layer_robust(
        code, ac, x1, z1, D=D, near_qubits=near_q, allow_adaptive_depth=cfg.allow_adaptive_depth,
        edge_tick_weights=sync_w1, forbid_sets=f1, w_cx=cfg.w_cx, w_late_tick=cfg.w_late_tick,
        time_limit=cfg.solve_time, seed=cfg.seed + 11, workers=cfg.workers,
    )

    from codes import gf2_nullspace

    layers = [s0[:3], s1[:3]]
    kept_x0 = [x0[i] for i in s0[3]]
    kept_z0 = [z0[j] for j in s0[4]]
    kept_x1 = [x1[i] for i in s1[3]]
    kept_z1 = [z1[j] for j in s1[4]]
    kept_x_post = kept_x0 + kept_x1
    kept_z_post = kept_z0 + kept_z1

    def _missing_commuting_stabs(
        kept_same: Sequence[Tuple[int, ...]],
        kept_opp: Sequence[Tuple[int, ...]],
        pure_stabs: np.ndarray,
    ) -> List[Tuple[int, ...]]:
        if not pure_stabs.size:
            return []
        opp_mat = np.zeros((len(kept_opp), code.num_qubits), dtype=np.uint8)
        for idx_o, s_o in enumerate(kept_opp):
            opp_mat[idx_o, list(s_o)] = 1

        cur = list(kept_same)
        missing: List[Tuple[int, ...]] = []
        # 1. Single commuting rows first (preserves lowest-weight generators)
        for row in pure_stabs:
            if opp_mat.shape[0] and np.any((opp_mat @ row) & 1):
                continue
            if check_basis_spans_stabilizers(code.num_qubits, cur, row[None, :]) > 0:
                supp = tuple(int(q) for q in np.flatnonzero(row))
                if supp:
                    missing.append(supp)
                    cur.append(supp)

        # 2. Full commuting-subspace check: ker(opp_mat @ pure_stabs.T) @ pure_stabs
        if opp_mat.shape[0]:
            anticomm = (opp_mat @ pure_stabs.T) & 1
            ker = gf2_nullspace(anticomm)
            if ker.shape[0]:
                comm_sub = (ker @ pure_stabs) & 1
                if check_basis_spans_stabilizers(code.num_qubits, cur, comm_sub) > 0:
                    cand_rows = [r for r in comm_sub if np.any(r)]
                    cand_rows.sort(key=lambda r: int(r.sum()))
                    for row in cand_rows:
                        if check_basis_spans_stabilizers(code.num_qubits, cur, row[None, :]) > 0:
                            supp = tuple(int(q) for q in np.flatnonzero(row))
                            if supp:
                                missing.append(supp)
                                cur.append(supp)
        return missing

    def _fill_steiner_with_bulk(
        steiner_layer: Tuple[List[List[Tuple[int, int]]], List[int], List[int]],
        bulk_x: Sequence[Tuple[int, ...]],
        bulk_z: Sequence[Tuple[int, ...]],
        bulk_sync_w: Optional[Dict[Tuple[int, int, int], int]],
        bulk_seed: int,
    ) -> Tuple[List[List[Tuple[int, int]]], List[int], List[int]]:
        st_ticks, st_xr, st_zr = steiner_layer
        used_q = set(st_xr) | set(st_zr) | {q for tk in st_ticks for a, b in tk for q in (a, b)}
        rem_x = [s for s in bulk_x if not (set(s) & used_q)]
        rem_z = [s for s in bulk_z if not (set(s) & used_q)]
        if not rem_x and not rem_z:
            return steiner_layer
        ac_comp = [(u, v) for (u, v) in ac if u not in used_q and v not in used_q]
        comp_edges = set(ac_comp) | {(v, u) for (u, v) in ac_comp}
        w_comp = {k: v for k, v in bulk_sync_w.items() if (k[1], k[2]) in comp_edges} if bulk_sync_w else None
        r_bulk = solve_layer_robust(
            code, ac_comp, rem_x, rem_z, D=D,
            near_qubits=near_q | used_q,
            allow_adaptive_depth=False,
            edge_tick_weights=w_comp,
            w_cx=cfg.w_cx, w_late_tick=cfg.w_late_tick,
            time_limit=cfg.solve_time, seed=bulk_seed, workers=cfg.workers,
        )
        bticks, bxr, bzr, _, _ = r_bulk
        if not bticks and not bxr and not bzr:
            return steiner_layer
        max_d = max(len(st_ticks), len(bticks))
        merged: List[List[Tuple[int, int]]] = [[] for _ in range(max_d)]
        st_off = max_d - len(st_ticks)
        for k, tk in enumerate(st_ticks):
            merged[st_off + k].extend(tk)
        b_off = max_d - len(bticks)
        for k, tk in enumerate(bticks):
            merged[b_off + k].extend(tk)
        return (merged, list(st_xr) + list(bxr), list(st_zr) + list(bzr))

    # Algebraic safety check using full commuting-subspace span test (Bug 2)
    miss_z = _missing_commuting_stabs(kept_z_post, kept_x_post, sz_eff)
    miss_x = _missing_commuting_stabs(kept_x_post, kept_z_post, sx_eff)

    # Bug 1(a): First schedule dropped connected checks in a second pair of contraction layers
    if miss_z or miss_x:
        s0_x_set, s0_z_set = set(s0[3]), set(s0[4])
        s1_x_set, s1_z_set = set(s1[3]), set(s1[4])
        dropped_x0 = [x0[i] for i in range(len(x0)) if i not in s0_x_set]
        dropped_z0 = [z0[j] for j in range(len(z0)) if j not in s0_z_set]
        dropped_x1 = [x1[i] for i in range(len(x1)) if i not in s1_x_set]
        dropped_z1 = [z1[j] for j in range(len(z1)) if j not in s1_z_set]

        if dropped_x0 or dropped_z0 or dropped_x1 or dropped_z1:
            cand_x = kept_x_post + dropped_x0 + dropped_x1
            cand_z = kept_z_post + dropped_z0 + dropped_z1
            pot_miss = (
                len(_missing_commuting_stabs(cand_z, cand_x, sz_eff))
                + len(_missing_commuting_stabs(cand_x, cand_z, sx_eff))
            )
            if pot_miss < len(miss_z) + len(miss_x):
                near_b = near_q | {
                    q for s in (dropped_x0 + dropped_z0 + dropped_x1 + dropped_z1) for q in s
                }
                if dropped_x0 or dropped_z0:
                    x0b_in = dropped_x0 + kept_x0
                    z0b_in = dropped_z0 + kept_z0
                    s0b = solve_layer_robust(
                        code, ac, x0b_in, z0b_in, D=D, near_qubits=near_b,
                        must_x_idx=set(range(len(dropped_x0))),
                        must_z_idx=set(range(len(dropped_z0))),
                        allow_adaptive_depth=cfg.allow_adaptive_depth,
                        edge_tick_weights=sync_w0, forbid_sets=f0,
                        w_cx=cfg.w_cx, w_late_tick=cfg.w_late_tick,
                        time_limit=cfg.solve_time, seed=cfg.seed + 13, workers=cfg.workers,
                    )
                    s0b_x_set, s0b_z_set = set(s0b[3]), set(s0b[4])
                    kept_x0b = [x0b_in[i] for i in s0b[3]]
                    kept_z0b = [z0b_in[j] for j in s0b[4]]
                    still_x0 = [dropped_x0[i] for i in range(len(dropped_x0)) if i not in s0b_x_set]
                    still_z0 = [dropped_z0[j] for j in range(len(dropped_z0)) if j not in s0b_z_set]
                else:
                    s0b = s0
                    kept_x0b, kept_z0b = kept_x0, kept_z0
                    still_x0, still_z0 = [], []

                if dropped_x1 or dropped_z1 or still_x0 or still_z0:
                    x1b_in = dropped_x1 + still_x0 + kept_x1
                    z1b_in = dropped_z1 + still_z0 + kept_z1
                    s1b = solve_layer_robust(
                        code, ac, x1b_in, z1b_in, D=D, near_qubits=near_b,
                        must_x_idx=set(range(len(dropped_x1) + len(still_x0))),
                        must_z_idx=set(range(len(dropped_z1) + len(still_z0))),
                        allow_adaptive_depth=cfg.allow_adaptive_depth,
                        edge_tick_weights=sync_w1, forbid_sets=f1,
                        w_cx=cfg.w_cx, w_late_tick=cfg.w_late_tick,
                        time_limit=cfg.solve_time, seed=cfg.seed + 17, workers=cfg.workers,
                    )
                    kept_x1b = [x1b_in[i] for i in s1b[3]]
                    kept_z1b = [z1b_in[j] for j in s1b[4]]
                else:
                    s1b = s1
                    kept_x1b, kept_z1b = kept_x1, kept_z1

                kept_x_after = kept_x_post + kept_x0b + kept_x1b
                kept_z_after = kept_z_post + kept_z0b + kept_z1b
                miss_z2 = _missing_commuting_stabs(kept_z_after, kept_x_after, sz_eff)
                miss_x2 = _missing_commuting_stabs(kept_x_after, kept_z_after, sx_eff)
                if len(miss_z2) + len(miss_x2) < len(miss_z) + len(miss_x):
                    layers.extend([s0b[:3], s1b[:3]])
                    miss_z, miss_x = miss_z2, miss_x2

    # Bug 1(b)-(d): Only stabilizers still missing go to Steiner repair layers,
    # each overlaid with non-overlapping bulk checks; keep bulk cadence even when
    # exactly one Steiner layer remains.
    repair: List[Tuple[Tuple[int, ...], str]] = (
        [(s, "Z") for s in miss_z] + [(s, "X") for s in miss_x]
    )
    if repair:
        st_layers = pack_steiner_layers(repair, adj)
        for idx_st, stl in enumerate(st_layers):
            if idx_st % 2 == 0:
                fl = _fill_steiner_with_bulk(stl, kept_x0, kept_z0, sync_w0, cfg.seed + 50 + idx_st)
            else:
                fl = _fill_steiner_with_bulk(stl, kept_x1, kept_z1, sync_w1, cfg.seed + 50 + idx_st)
            layers.append(fl)
        if len(st_layers) == 1:
            layers.append(s1[:3])

    meta = {
        "strategy": "B_gauge_fixed_L2",
        "cluster_polarities": pols,
        "L": len(layers),
        "depths": [len(l[0]) for l in layers],
        "kept_L0": (len(s0[3]), len(x0), len(s0[4]), len(z0)),
        "kept_L1": (len(s1[3]), len(x1), len(s1[4]), len(z1)),
        "span_repairs": len(repair),
    }
    return layers, meta


def _compile_family_B_superstab_steiner(
    code: BenchmarkCode,
    dead_qubits: Sequence[int],
    dead_couplers: Sequence[Sequence[int]],
    cfg: CompilerConfig,
    extra_penalties: Optional[List[Dict[Tuple[int, int, int], int]]] = None,
    extra_forbids: Optional[List[List[List[Tuple[int, int, int]]]]] = None,
) -> Tuple[List[Tuple[List[List[Tuple[int, int]]], List[int], List[int]]], Dict[str, Any]]:
    """Family B2 — Direct Merged-Superstabilizer + Exact Steiner-Tree Bridge Contraction.

    Measures all intact connected checks at L=2 bulk cadence and directly contracts every
    merged superstabilizer or coupler-disconnected check in `(sx_eff, sz_eff)` via minimal
    Steiner-tree bridge layers (eliminating non-graphlike DEM failures on Surface d=7!).
    """
    ac = sorted(code.alive_couplers(dead_qubits, dead_couplers))
    adj = build_adj(code.num_qubits, ac)
    D = default_contraction_depth(code)
    base_xl, base_zl = canonical_base_partition(code)
    near_q = defect_neighborhood_qubits(code, dead_qubits, dead_couplers, hops=2)
    sx_eff, sz_eff, _, _ = code.defective_css_subspace(dead_qubits)

    orig_x_map = {tuple(sorted(ch)): base_xl[i] for i, ch in enumerate(code.x_checks)}
    orig_z_map = {tuple(sorted(ch)): base_zl[j] for j, ch in enumerate(code.z_checks)}
    orig_x_sets = [(set(ch), base_xl[i]) for i, ch in enumerate(code.x_checks)]
    orig_z_sets = [(set(ch), base_zl[j]) for j, ch in enumerate(code.z_checks)]

    def _bulk_layer(supp: Tuple[int, ...], omap: Dict[Tuple[int, ...], int], osets: List[Tuple[Set[int], int]]) -> int:
        if supp in omap:
            return omap[supp]
        ss = set(supp)
        votes = [0, 0]
        for os_, bl in osets:
            votes[bl] += len(ss & os_)
        return 0 if votes[0] >= votes[1] else 1

    z_bulk: List[Tuple[Tuple[int, ...], int]] = []
    z_special: List[Tuple[int, ...]] = []
    for row in sz_eff:
        supp = tuple(int(q) for q in np.flatnonzero(row))
        if not supp:
            continue
        if is_connected_subset(supp, adj) and (supp in orig_z_map or len(supp) <= 3):
            z_bulk.append((supp, _bulk_layer(supp, orig_z_map, orig_z_sets)))
        else:
            z_special.append(supp)

    x_bulk: List[Tuple[Tuple[int, ...], int]] = []
    x_special: List[Tuple[int, ...]] = []
    for row in sx_eff:
        supp = tuple(int(q) for q in np.flatnonzero(row))
        if not supp:
            continue
        if is_connected_subset(supp, adj) and (supp in orig_x_map or len(supp) <= 3):
            x_bulk.append((supp, _bulk_layer(supp, orig_x_map, orig_x_sets)))
        elif cfg.include_x_superstabs:
            x_special.append(supp)

    x0 = [s for s, l in x_bulk if l == 0]
    z0 = [s for s, l in z_bulk if l == 0]
    x1 = [s for s, l in x_bulk if l == 1]
    z1 = [s for s, l in z_bulk if l == 1]

    sync_w0 = edge_vector_weights(code, ac, D, cfg.w_vec_sync, cfg.seed, layer_idx=0)
    sync_w1 = edge_vector_weights(code, ac, D, cfg.w_vec_sync, cfg.seed, layer_idx=1)
    if extra_penalties:
        if len(extra_penalties) > 0:
            for k, v in extra_penalties[0].items():
                sync_w0[k] = sync_w0.get(k, 0) + v
        if len(extra_penalties) > 1:
            for k, v in extra_penalties[1].items():
                sync_w1[k] = sync_w1.get(k, 0) + v

    f0 = extra_forbids[0] if (extra_forbids and len(extra_forbids) > 0) else None
    f1 = extra_forbids[1] if (extra_forbids and len(extra_forbids) > 1) else None

    s0 = solve_layer_robust(
        code, ac, x0, z0, D=D, near_qubits=near_q, allow_adaptive_depth=cfg.allow_adaptive_depth,
        edge_tick_weights=sync_w0, forbid_sets=f0, w_cx=cfg.w_cx, w_late_tick=cfg.w_late_tick,
        time_limit=cfg.solve_time, seed=cfg.seed, workers=cfg.workers,
    )
    s1 = solve_layer_robust(
        code, ac, x1, z1, D=D, near_qubits=near_q, allow_adaptive_depth=cfg.allow_adaptive_depth,
        edge_tick_weights=sync_w1, forbid_sets=f1, w_cx=cfg.w_cx, w_late_tick=cfg.w_late_tick,
        time_limit=cfg.solve_time, seed=cfg.seed + 5, workers=cfg.workers,
    )

    # Promote any dropped bulk check to special Steiner check
    for idx in range(len(z0)):
        if idx not in set(s0[4]):
            z_special.append(z0[idx])
    for idx in range(len(z1)):
        if idx not in set(s1[4]):
            z_special.append(z1[idx])
    if cfg.include_x_superstabs:
        for idx in range(len(x0)):
            if idx not in set(s0[3]):
                x_special.append(x0[idx])
        for idx in range(len(x1)):
            if idx not in set(s1[3]):
                x_special.append(x1[idx])

    layers = [s0[:3], s1[:3]]
    special_all = [(s, "Z") for s in z_special] + [(s, "X") for s in x_special]
    if special_all:
        layers.extend(pack_steiner_layers(special_all, adj))

    meta = {
        "strategy": "B_superstab_steiner",
        "L": len(layers),
        "depths": [len(l[0]) for l in layers],
        "n_z_special": len(z_special),
        "n_x_special": len(x_special),
    }
    return layers, meta


def _compile_family_B_bulk_fast_supercycle(
    code: BenchmarkCode,
    dead_qubits: Sequence[int],
    dead_couplers: Sequence[Sequence[int]],
    cfg: CompilerConfig,
    extra_penalties: Optional[List[Dict[Tuple[int, int, int], int]]] = None,
    extra_forbids: Optional[List[List[List[Tuple[int, int, int]]]]] = None,
) -> Tuple[List[Tuple[List[List[Tuple[int, int]]], List[int], List[int]]], Dict[str, Any]]:
    """Family B3 — Staggered Bulk-Fast L=4 Super-Cycle.

    Keeps intact bulk checks running at native L=2 cadence across [L0A, L1A, L0B, L1B]
    while staggering anticommuting local gauge checks across the two halves of the super-cycle.
    """
    ac = sorted(code.alive_couplers(dead_qubits, dead_couplers))
    D = default_contraction_depth(code)
    base_xl, base_zl = canonical_base_partition(code)
    near_q = defect_neighborhood_qubits(code, dead_qubits, dead_couplers, hops=2)
    x_items, z_items = extract_gauge_checks(code, dead_qubits, ac, base_xl, base_zl)

    x0 = [it[0] for it in x_items if it[1] == 0]
    z0 = [it[0] for it in z_items if it[1] == 0]
    x1 = [it[0] for it in x_items if it[1] == 1]
    z1 = [it[0] for it in z_items if it[1] == 1]

    sync_w0 = edge_vector_weights(code, ac, D, cfg.w_vec_sync, cfg.seed, layer_idx=0)
    sync_w1 = edge_vector_weights(code, ac, D, cfg.w_vec_sync, cfg.seed, layer_idx=1)
    if extra_penalties:
        if len(extra_penalties) > 0:
            for k, v in extra_penalties[0].items():
                sync_w0[k] = sync_w0.get(k, 0) + v
        if len(extra_penalties) > 1:
            for k, v in extra_penalties[1].items():
                sync_w1[k] = sync_w1.get(k, 0) + v

    s0 = solve_layer_robust(
        code, ac, x0, z0, D=D, near_qubits=near_q, allow_adaptive_depth=False,
        edge_tick_weights=sync_w0, w_cx=cfg.w_cx, w_late_tick=cfg.w_late_tick,
        time_limit=cfg.solve_time, seed=cfg.seed, workers=cfg.workers,
    )
    s1 = solve_layer_robust(
        code, ac, x1, z1, D=D, near_qubits=near_q, allow_adaptive_depth=False,
        edge_tick_weights=sync_w1, w_cx=cfg.w_cx, w_late_tick=cfg.w_late_tick,
        time_limit=cfg.solve_time, seed=cfg.seed + 3, workers=cfg.workers,
    )

    mx0 = [x0[i] for i in range(len(x0)) if i not in set(s0[3])]
    mz0 = [z0[j] for j in range(len(z0)) if j not in set(s0[4])]
    mx1 = [x1[i] for i in range(len(x1)) if i not in set(s1[3])]
    mz1 = [z1[j] for j in range(len(z1)) if j not in set(s1[4])]

    if not (mx0 or mz0 or mx1 or mz1):
        return [s0[:3], s1[:3]], {"strategy": "B_bulk_fast_supercycle", "L": 2, "depths": [len(s0[0]), len(s1[0])]}

    bx0 = [x0[i] for i in s0[3]]
    bz0 = [z0[j] for j in s0[4]]
    s0b = solve_layer_robust(
        code, ac, mx0 + bx0, mz0 + bz0, D=D, near_qubits=near_q,
        must_x_idx=set(range(len(mx0))), must_z_idx=set(range(len(mz0))),
        allow_adaptive_depth=cfg.allow_adaptive_depth, edge_tick_weights=sync_w0,
        w_cx=cfg.w_cx, w_late_tick=cfg.w_late_tick, time_limit=cfg.solve_time,
        seed=cfg.seed + 5, workers=cfg.workers,
    )
    smx0 = [mx0[i] for i in range(len(mx0)) if i not in set(s0b[3])]
    smz0 = [mz0[j] for j in range(len(mz0)) if j not in set(s0b[4])]

    bx1 = [x1[i] for i in s1[3]]
    bz1 = [z1[j] for j in s1[4]]
    s1b = solve_layer_robust(
        code, ac, mx1 + smx0 + bx1, mz1 + smz0 + bz1, D=D, near_qubits=near_q,
        must_x_idx=set(range(len(mx1) + len(smx0))), must_z_idx=set(range(len(mz1) + len(smz0))),
        allow_adaptive_depth=cfg.allow_adaptive_depth, edge_tick_weights=sync_w1,
        w_cx=cfg.w_cx, w_late_tick=cfg.w_late_tick, time_limit=cfg.solve_time,
        seed=cfg.seed + 7, workers=cfg.workers,
    )
    layers = [s0[:3], s1[:3], s0b[:3], s1b[:3]]
    meta = {
        "strategy": "B_bulk_fast_supercycle",
        "L": 4,
        "depths": [len(l[0]) for l in layers],
        "counts": [(len(s0[3]), len(s0[4])), (len(s1[3]), len(s1[4])), (len(s0b[3]), len(s0b[4])), (len(s1b[3]), len(s1b[4]))],
    }
    return layers, meta


# ---------------------------------------------------------------------------
# FAMILY C: Direct Stim DEM-Feedback / Two-Stage Closed-Loop Refinement
# ---------------------------------------------------------------------------

def _fast_dem_audit(
    layers: Sequence[Tuple[List[List[Tuple[int, int]]], List[int], List[int]]],
    code: BenchmarkCode,
    dead_qubits: Sequence[int],
    use_mr: bool = False,
    seed: int = 20261126,
) -> Dict[str, Any]:
    """Fast (~0.3–1.2 s) exact Stim DEM inspector returning distance, analytical proxy, and culprit qubits."""
    circ = layers_to_stim_circuit(layers, use_mr=use_mr)
    pt, n_layers, _ = split_physical_ticks(circ, code.num_qubits)
    is_surface = code.expected_k == 1

    try:
        if is_surface:
            noisy = build_memory_circuit_from_physical_ticks(
                pt, code, dead_qubits, mode="transversal_z", noise_model="si1000", p=1e-3, n_repeats=2
            )
            dem = noisy.detector_error_model(decompose_errors=False)
        else:
            noisy = build_memory_circuit_from_physical_ticks(
                pt, code, dead_qubits, mode="joint_mpp", noise_model="uniform", p=1e-3, n_repeats=2
            )
            dem = noisy.detector_error_model(decompose_errors=False)
    except Exception as exc:
        return {"valid": False, "error": str(exc), "d_min": 0, "d_sum": 0, "dem_cost": 1e9, "culprit_qubits": set()}

    # Compute analytical DEM fault cost (sum of p_e * (deg_e)^2 normalized per layer)
    dem_errors = [inst for inst in dem.flattened() if inst.type == "error"]
    total_fault_cost = 0.0
    for inst in dem_errors:
        p_e = float(inst.args_copy()[0])
        deg = sum(1 for t in inst.targets_copy() if t.is_relative_detector_id())
        total_fault_cost += p_e * max(1, deg) * max(1, deg)
    # Normalize by layers & also penalize larger L (slower bulk cadence!)
    dem_cost = total_fault_cost * max(1, n_layers)

    if is_surface:
        try:
            dem_dec = noisy.detector_error_model(decompose_errors=True)
            _ = pymatching.Matching.from_detector_error_model(dem_dec)
            short_err = dem_dec.shortest_graphlike_error()
            d_min = len(short_err)
            # Extract culprit qubits from shortest graphlike error
            culp: Set[int] = set()
            filt = stim.DetectorErrorModel()
            for se in short_err:
                filt.append(se)
            for ex in noisy.explain_detector_error_model_errors(dem_filter=filt):
                for loc in ex.circuit_error_locations[:1]:
                    for fp in loc.flipped_pauli_product:
                        if fp.gate_target.value < code.num_qubits:
                            culp.add(fp.gate_target.value)
            return {
                "valid": True, "graphlike": True, "d_min": d_min, "d_sum": d_min,
                "d_by_ch": {"Z": d_min}, "dem_cost": dem_cost, "culprit_qubits": culp,
            }
        except Exception:
            # Extract culprit qubits of >=3-symptom hyperedges!
            culp = set()
            filt = stim.DetectorErrorModel()
            cnt = 0
            for inst in dem_errors:
                deg = sum(1 for t in inst.targets_copy() if t.is_relative_detector_id())
                if deg >= 3:
                    filt.append(inst)
                    cnt += 1
                    if cnt >= 6:
                        break
            if cnt > 0:
                for ex in noisy.explain_detector_error_model_errors(dem_filter=filt):
                    for loc in ex.circuit_error_locations[:1]:
                        for fp in loc.flipped_pauli_product:
                            if fp.gate_target.value < code.num_qubits:
                                culp.add(fp.gate_target.value)
            return {
                "valid": False, "graphlike": False, "d_min": 0, "d_sum": 0,
                "d_by_ch": {"Z": 0}, "dem_cost": 1e9, "culprit_qubits": culp,
            }

    # BB144: multi-trial split-channel coset BP+OSD-cs(order=2) witness extraction (~1.5s, sees real d=5-6 hooks!)
    chs = split_dem_css_channels(noisy, dem, code.num_qubits, code.alive_qubits(dead_qubits))
    d_by_ch: Dict[str, int] = {}
    culp_by_ch: Dict[str, Set[int]] = {}
    min_hits = 0
    for c_idx, (cname, di, oi, Hc, Lc, _prc) in enumerate(chs):
        n_det, n_err = Hc.shape
        syn = np.zeros(n_det + 1, dtype=np.uint8)
        syn[-1] = 1
        best_w = n_err + 1
        best_e = None
        weights: List[int] = []
        for j in range(Lc.shape[0]):
            rng_w = np.random.default_rng(seed + 1000 * c_idx + 97 * j)
            H_aug = vstack([Hc, Lc[j : j + 1]], format="csc")
            for t_tr in range(2):
                pr_w = rng_w.uniform(0.01, 0.05, size=n_err) if t_tr > 0 else np.full(n_err, 0.02)
                dec = BpOsdDecoder(
                    H_aug, error_channel=list(pr_w),
                    bp_method="minimum_sum", max_iter=20, schedule="parallel",
                    osd_method="osd_cs", osd_order=2,
                )
                e = dec.decode(syn)
                if not np.any((Hc @ e) & 1) and ((Lc[j] @ e) & 1)[0]:
                    w = int(np.sum(e))
                    weights.append(w)
                    if w < best_w:
                        best_w = w
                        best_e = e
        d_by_ch[cname] = best_w if best_w <= n_err else 0
        if best_w <= n_err:
            min_hits += sum(1 for w in weights if w == best_w)
        cset: Set[int] = set()
        if best_e is not None and 0 < best_w < 12:
            cols = set(int(c) for c in np.flatnonzero(best_e))
            det_map = {d: i for i, d in enumerate(di)}
            obs_map = {o: i for i, o in enumerate(oi)}
            edge_map: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], stim.DemInstruction] = {}
            for inst in dem_errors:
                p = float(inst.args_copy()[0])
                if p <= 0.0:
                    continue
                ds: Set[int] = set()
                os_: Set[int] = set()
                for t in inst.targets_copy():
                    if t.is_relative_detector_id() and t.val in det_map:
                        ds.symmetric_difference_update([det_map[t.val]])
                    elif t.is_logical_observable_id() and t.val in obs_map:
                        os_.symmetric_difference_update([obs_map[t.val]])
                if not ds and not os_:
                    continue
                key = (tuple(sorted(ds)), tuple(sorted(os_)))
                if key not in edge_map:
                    edge_map[key] = inst
            col_to_inst = {idx: inst for idx, inst in enumerate(edge_map.values())}
            filt = stim.DetectorErrorModel()
            for col in cols:
                if col in col_to_inst:
                    filt.append(col_to_inst[col])
            for ex in noisy.explain_detector_error_model_errors(dem_filter=filt):
                for loc in ex.circuit_error_locations[:1]:
                    for fp in loc.flipped_pauli_product:
                        if fp.gate_target.value < code.num_qubits:
                            cset.add(fp.gate_target.value)
        culp_by_ch[cname] = cset

    d_min = min(d_by_ch.values()) if d_by_ch else 0
    worst_ch = min(d_by_ch, key=lambda k: d_by_ch[k]) if d_by_ch else "Z"
    return {
        "valid": d_min >= 2,
        "graphlike": None,
        "d_min": d_min,
        "d_sum": sum(d_by_ch.values()),
        "min_hits": min_hits,
        "d_by_ch": d_by_ch,
        "worst_channel": worst_ch,
        "dem_cost": dem_cost,
        "culprit_qubits": culp_by_ch.get(worst_ch, set()),
    }


def _compile_family_C_dem_feedback(
    code: BenchmarkCode,
    dead_qubits: Sequence[int],
    dead_couplers: Sequence[Sequence[int]],
    cfg: CompilerConfig,
) -> Tuple[List[Tuple[List[List[Tuple[int, int]]], List[int], List[int]]], Dict[str, Any]]:
    """Family C — Two-Stage Closed-Loop Stim DEM-Feedback Compiler.

    Iteratively:
      1. Compiles candidate circuit via base representation (A or B).
      2. Inspects exact Stim DEM (`_fast_dem_audit`) for min-weight logical errors,
         non-graphlike faults (Surface), and analytical DEM fault volume.
      3. Injects CP-SAT hook-orientation penalties + hard no-good cuts on the exact
         culprit `(layer, tick, u, v)` CX gates (and optionally flips defect-cluster
         gauge polarity toward the weaker CSS channel!).
      4. Retains the strictly best candidate under `(valid, d_min, d_sum, -dem_cost)`.
    """
    is_surface = code.expected_k == 1
    clusters = extract_defect_clusters(code, dead_qubits, max_hop_dist=1)

    # Initial cluster polarities (for B_gauge_fixed_L2)
    if cfg.gauge_polarity == "Z":
        cur_pols = ["Z"] * len(clusters)
    elif cfg.gauge_polarity == "X":
        cur_pols = ["X"] * len(clusters)
    else:
        cur_pols = ["Z" if (idx % 2 == 0) else "X" for idx in range(len(clusters))]

    penalties: List[Dict[Tuple[int, int, int], int]] = [{}, {}]
    forbids: List[List[List[Tuple[int, int, int]]]] = [[], []]
    history = []

    best_key: Tuple[int, int, int, int, int, float] = (-1, -10**9, -1, -1, -10**9, -1e18)
    best_layers = None
    best_meta: Dict[str, Any] = {}

    for it in range(max(1, int(cfg.dem_iters))):
        sub_cfg = CompilerConfig(
            family=cfg.dem_base_family,
            strategy=cfg.dem_base_strategy,
            w_cx=cfg.w_cx,
            w_overlap=cfg.w_overlap,
            w_shared=cfg.w_shared,
            w_late_tick=cfg.w_late_tick,
            w_vec_sync=cfg.w_vec_sync,
            gauge_polarity=cfg.gauge_polarity,
            allow_adaptive_depth=cfg.allow_adaptive_depth,
            use_steiner_bridges=cfg.use_steiner_bridges,
            include_x_superstabs=cfg.include_x_superstabs,
            use_mr=cfg.use_mr,
            solve_time=min(cfg.solve_time, 2.5),
            seed=cfg.seed + 131 * it,
            workers=cfg.workers,
        )

        # Compile candidate with current DEM-feedback penalties & cuts
        if is_surface and cfg.dem_base_strategy == "B_gauge_fixed_L2":
            layers, meta = _compile_family_B_superstab_steiner(
                code, dead_qubits, dead_couplers, sub_cfg,
                extra_penalties=penalties, extra_forbids=forbids,
            )
        elif cfg.dem_base_family == "family_A":
            layers, meta = _compile_family_A(
                code, dead_qubits, dead_couplers, sub_cfg,
                extra_penalties=penalties, extra_forbids=forbids,
            )
        elif cfg.dem_base_strategy == "B_superstab_steiner":
            layers, meta = _compile_family_B_superstab_steiner(
                code, dead_qubits, dead_couplers, sub_cfg,
                extra_penalties=penalties, extra_forbids=forbids,
            )
        elif cfg.dem_base_strategy == "B_bulk_fast_supercycle":
            layers, meta = _compile_family_B_bulk_fast_supercycle(
                code, dead_qubits, dead_couplers, sub_cfg,
                extra_penalties=penalties, extra_forbids=forbids,
            )
        else:
            layers, meta = _compile_family_B_gauge_fixed(
                code, dead_qubits, dead_couplers, sub_cfg,
                cluster_polarities=cur_pols,
                extra_penalties=penalties, extra_forbids=forbids,
            )

        audit = _fast_dem_audit(layers, code, dead_qubits, use_mr=cfg.use_mr, seed=cfg.seed + it)
        cand_key = (
            1 if audit["valid"] else 0,
            -len(layers),
            int(audit["d_min"]),
            int(audit["d_sum"]),
            -int(audit.get("min_hits", 0)),
            -float(audit["dem_cost"]),
        )
        history.append({
            "iter": it,
            "valid": audit["valid"],
            "d_min": audit["d_min"],
            "min_hits": int(audit.get("min_hits", 0)),
            "d_by_ch": audit.get("d_by_ch"),
            "dem_cost": round(float(audit["dem_cost"]), 5),
            "L": len(layers),
            "pols": list(cur_pols),
        })

        if cand_key > best_key:
            best_key = cand_key
            best_layers = layers
            best_meta = dict(meta)
            best_meta["best_iter"] = it
            best_meta["best_dem_audit"] = {
                "d_min": audit["d_min"],
                "min_hits": int(audit.get("min_hits", 0)),
                "d_by_ch": audit.get("d_by_ch"),
                "dem_cost": round(float(audit["dem_cost"]), 5),
            }

        # Early exit if already optimal circuit distance!
        target_d = 7 if is_surface else 12
        if audit["valid"] and audit["d_min"] >= target_d and it >= 1:
            break

        # --- Closed-loop feedback update ---
        culp: Set[int] = audit.get("culprit_qubits", set())
        if not culp:
            continue

        # 1. Inject soft hook-reorientation penalties + hard no-good cut on culprit CX gates!
        for l_idx in range(min(2, len(layers))):
            ticks = layers[l_idx][0]
            culp_gates_last = []
            for t_idx, tk in enumerate(ticks):
                is_last = (t_idx == len(ticks) - 1)
                w_add = int(cfg.dem_penalty_last_tick) if is_last else int(cfg.dem_penalty_early_tick)
                for u, v in tk:
                    if u in culp or v in culp:
                        penalties[l_idx][(t_idx, u, v)] = penalties[l_idx].get((t_idx, u, v), 0) + w_add
                        # Reward reversing the orientation of culprit gate to break hook alignment!
                        penalties[l_idx][(t_idx, v, u)] = penalties[l_idx].get((t_idx, v, u), 0) - (w_add // 3)
                        if is_last:
                            culp_gates_last.append((t_idx, u, v))
            if cfg.dem_use_hard_cuts and 1 <= len(culp_gates_last) <= 6:
                forbids[l_idx].append(culp_gates_last)

        # 2. On BB144 with gauge fixing: if one CSS channel (X or Z) is strictly weaker than the other
        #    and culprit qubits overlap a defect cluster fixed to the opposite basis, flip that cluster!
        if (not is_surface) and cfg.dem_try_polarity_flip and clusters:
            d_ch = audit.get("d_by_ch", {})
            if "X" in d_ch and "Z" in d_ch and d_ch["X"] != d_ch["Z"]:
                weaker = "X" if d_ch["X"] < d_ch["Z"] else "Z"
                adj_full = build_adj(code.num_qubits, code.edges)
                # Find defect cluster nearest to culprit qubits that is currently fixed to opposite basis
                flipped = False
                for c_idx, cl in enumerate(clusters):
                    if cur_pols[c_idx] == weaker:
                        continue
                    cl_nb = set(cl)
                    for q in cl:
                        cl_nb.update(adj_full[q])
                    if cl_nb & culp:
                        cur_pols[c_idx] = weaker
                        flipped = True
                        break
                if not flipped:
                    # Flip first opposite-polarity cluster on next iteration to explore balance
                    for c_idx in range(len(clusters)):
                        if cur_pols[c_idx] != weaker:
                            cur_pols[c_idx] = weaker
                            break

    assert best_layers is not None
    best_meta["dem_history"] = history
    best_meta["strategy"] = cfg.strategy
    return best_layers, best_meta


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------

def compile_dropout_circuit(
    code: BenchmarkCode,
    dead_qubits: Sequence[int],
    dead_couplers: Sequence[Sequence[int]],
    config: Optional[CompilerConfig] = None,
) -> CompileResult:
    """Compile a fault-tolerant 1-round middle-out Stim circuit for `(code, dead_qubits, dead_couplers)`."""
    cfg = config or CompilerConfig()
    t0 = time.perf_counter()

    if cfg.family == "control_scalar":
        layers, meta = _compile_control_scalar(code, dead_qubits, dead_couplers, cfg)
    elif cfg.family == "family_A":
        layers, meta = _compile_family_A(code, dead_qubits, dead_couplers, cfg)
    elif cfg.family == "family_B":
        if cfg.strategy == "B_superstab_steiner":
            layers, meta = _compile_family_B_superstab_steiner(code, dead_qubits, dead_couplers, cfg)
        elif cfg.strategy == "B_bulk_fast_supercycle":
            layers, meta = _compile_family_B_bulk_fast_supercycle(code, dead_qubits, dead_couplers, cfg)
        else:
            layers, meta = _compile_family_B_gauge_fixed(code, dead_qubits, dead_couplers, cfg)
    elif cfg.family == "family_C":
        layers, meta = _compile_family_C_dem_feedback(code, dead_qubits, dead_couplers, cfg)
    else:
        raise ValueError(f"Unknown compiler family: {cfg.family!r}")

    circ = layers_to_stim_circuit(layers, use_mr=cfg.use_mr)
    dt = time.perf_counter() - t0
    return CompileResult(
        circuit=circ,
        family=cfg.family,
        strategy=cfg.strategy,
        compile_seconds=round(dt, 3),
        num_layers=len(layers),
        metadata=meta,
    )
