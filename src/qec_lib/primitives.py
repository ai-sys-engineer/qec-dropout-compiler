"""Clean-room middle-out QEC dropout compilation primitives.

Provides graph, CSS, Steiner-tree, bounded deterministic CP-SAT contraction,
and fast internal DEM inspection primitives for `compile_dropout()` strategies.
Enforces both per-call `det_time` clamping and per-map total `DetBudgetTracker`
limits so candidate compiles stay deterministic and bounded on 2 CPUs.
"""
from __future__ import annotations

import collections
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import stim
from ortools.sat.python import cp_model

from .codes import BenchmarkCode, gf2_nullspace, gf2_rank
from .fair_verifier import (
    build_memory_circuit_from_physical_ticks,
    split_physical_ticks,
)

MIN_DET_TIME = 0.1
MAX_DET_TIME = 2.0
_ACTIVE_BUDGET: Optional["DetBudgetTracker"] = None


def set_active_det_budget(tracker: Optional["DetBudgetTracker"]) -> None:
    """Bind a per-map DetBudgetTracker so even direct solver calls are metered."""
    global _ACTIVE_BUDGET
    _ACTIVE_BUDGET = tracker


def get_active_det_budget() -> Optional["DetBudgetTracker"]:
    return _ACTIVE_BUDGET


class DetBudgetTracker:
    """Tracks cumulative OR-Tools deterministic work spent compiling a single map."""

    def __init__(self, limit: float = 2.5) -> None:
        self.limit = max(MIN_DET_TIME, float(limit))
        self.used = 0.0
        self.calls = 0

    @property
    def remaining(self) -> float:
        return max(0.0, self.limit - self.used)

    def allocate(self, requested: float) -> float:
        cap = max(MIN_DET_TIME, min(float(requested), MAX_DET_TIME))
        rem = self.remaining
        if rem < MIN_DET_TIME:
            return 0.0
        return min(cap, rem)

    def charge(self, elapsed_det: float) -> None:
        self.used += max(0.0, float(elapsed_det))
        self.calls += 1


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


def connected_components_subset(
    qubits: Sequence[int], adj: Dict[int, Set[int]]
) -> List[Tuple[int, ...]]:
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
    return 2 if max_w <= 4 else 3


def bipartite_coloring(
    n_qubits: int, edges: Sequence[Tuple[int, int]]
) -> Optional[Dict[int, int]]:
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
    """Compute geometric length-tiered + bipartite edge-class tick preferences."""
    if strength <= 0 or D <= 1:
        return {}
    xs = sorted({round(xy[0], 3) for xy in code.coords.values()})
    ys = sorted({round(xy[1], 3) for xy in code.coords.values()})
    dx_step = round(
        min((xs[i + 1] - xs[i] for i in range(len(xs) - 1) if xs[i + 1] - xs[i] > 1e-6), default=1.0),
        3,
    )
    dy_step = round(
        min((ys[i + 1] - ys[i] for i in range(len(ys) - 1) if ys[i + 1] - ys[i] > 1e-6), default=1.0),
        3,
    )
    px = round(xs[-1] - xs[0] + dx_step, 3) if len(xs) >= 2 else 0.0
    py = round(ys[-1] - ys[0] + dy_step, 3) if len(ys) >= 2 else 0.0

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
            if n_tiers > 1:
                tilt = int(
                    round(
                        ((t - mid_t) / max(0.5, mid_t))
                        * ((mid_r - r) / max(0.5, mid_r))
                        * strength
                    )
                )
            else:
                tilt = 0
            w = tilt + cls_jitter[(t, vc)]
            out[(t, u, v)] = w
            out[(t, v, u)] = w
    return out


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
    det_time: float = 1.0,
    seed: int = 42,
    workers: int = 2,
    budget: Optional[DetBudgetTracker] = None,
) -> Optional[Tuple[List[List[Tuple[int, int]]], List[int], List[int], List[int], List[int]]]:
    """Exact deterministic CP-SAT solver for a D-tick zero-expansion contraction layer."""
    xs = [tuple(sorted(set(s))) for s in x_supports]
    zs = [tuple(sorted(set(s))) for s in z_supports]
    if not xs and not zs:
        return [], [], [], [], []

    trackers: List[DetBudgetTracker] = []
    if _ACTIVE_BUDGET is not None:
        trackers.append(_ACTIVE_BUDGET)
    if budget is not None and budget is not _ACTIVE_BUDGET:
        trackers.append(budget)
    if trackers:
        alloc = min(t.allocate(det_time) for t in trackers)
        if alloc <= 0.0:
            return None
    else:
        alloc = max(MIN_DET_TIME, min(float(det_time), MAX_DET_TIME))

    x_sets = [set(s) for s in xs]
    z_sets = [set(s) for s in zs]
    x_drop_set = set(x_droppable or ())
    z_drop_set = set(z_droppable or ())

    anticomm_pairs: List[Tuple[int, int]] = []
    for i, sx in enumerate(x_sets):
        for j, sz in enumerate(z_sets):
            if len(sx & sz) % 2 == 1:
                if i not in x_drop_set and j not in z_drop_set:
                    return None
                anticomm_pairs.append((i, j))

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
    x_act = [
        model.NewBoolVar(f"xa_{i}") if i in x_drop_set else model.NewConstant(1)
        for i in range(len(xs))
    ]
    z_act = [
        model.NewBoolVar(f"za_{j}") if j in z_drop_set else model.NewConstant(1)
        for j in range(len(zs))
    ]

    for i in x_drop_set:
        if len(xs[i]) > 1 and not is_connected_subset(xs[i], adj):
            model.Add(x_act[i] == 0)
    for j in z_drop_set:
        if len(zs[j]) > 1 and not is_connected_subset(zs[j], adj):
            model.Add(z_act[j] == 0)

    for i, j in anticomm_pairs:
        model.Add(x_act[i] + z_act[j] <= 1)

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
    sol.parameters.max_deterministic_time = alloc
    sol.parameters.max_time_in_seconds = 60.0
    sol.parameters.num_search_workers = max(1, min(int(workers), 2))
    sol.parameters.interleave_search = True
    sol.parameters.random_seed = int(seed)
    st = sol.Solve(model)
    if trackers:
        dt_used = getattr(sol, "deterministic_time", None)
        if callable(dt_used):
            dt_used = dt_used()
        elif dt_used is None:
            dt_used = alloc
        for t in trackers:
            t.charge(float(dt_used))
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
    det_time: float = 0.8,
    seed: int = 42,
    workers: int = 2,
    budget: Optional[DetBudgetTracker] = None,
) -> Tuple[List[List[Tuple[int, int]]], List[int], List[int], List[int], List[int]]:
    """Progressive deterministic layer solver respecting `DetBudgetTracker`."""
    must_x = set(must_x_idx or ())
    must_z = set(must_z_idx or ())

    # Stage 1: Exact 0-drop solve
    r = solve_contraction_layer(
        code.num_qubits,
        alive_edges,
        x_supports,
        z_supports,
        D=D,
        edge_tick_weights=edge_tick_weights,
        forbid_sets=forbid_sets,
        w_cx=w_cx,
        w_late_tick=w_late_tick,
        det_time=det_time,
        seed=seed,
        workers=workers,
        budget=budget,
    )
    if r is not None:
        return r

    if allow_adaptive_depth:
        r = solve_contraction_layer(
            code.num_qubits,
            alive_edges,
            x_supports,
            z_supports,
            D=D + 1,
            edge_tick_weights=edge_tick_weights,
            forbid_sets=forbid_sets,
            w_cx=w_cx,
            w_late_tick=w_late_tick,
            det_time=det_time,
            seed=seed,
            workers=workers,
            budget=budget,
        )
        if r is not None:
            return r

    # Stage 2: Selective drop inside defect neighborhood
    adj_full = build_adj(code.num_qubits, code.edges)
    cur_near = set(near_qubits)
    for expand in range(2):
        xd = [i for i, s in enumerate(x_supports) if set(s) & cur_near]
        zd = [j for j, s in enumerate(z_supports) if set(s) & cur_near]
        xw = [200000 if i in must_x else 20000 for i in range(len(x_supports))]
        zw = [200000 if j in must_z else 20000 for j in range(len(z_supports))]
        for d_try in ([D, D + 1] if allow_adaptive_depth else [D]):
            r = solve_contraction_layer(
                code.num_qubits,
                alive_edges,
                x_supports,
                z_supports,
                D=d_try,
                x_droppable=xd,
                z_droppable=zd,
                x_weights=xw,
                z_weights=zw,
                edge_tick_weights=edge_tick_weights,
                forbid_sets=forbid_sets,
                w_cx=w_cx,
                w_late_tick=w_late_tick,
                det_time=det_time,
                seed=seed + expand,
                workers=workers,
                budget=budget,
            )
            if r is not None and (len(r[3]) + len(r[4])) >= max(
                1, (len(x_supports) + len(z_supports)) // 2
            ):
                return r
            if edge_tick_weights:
                r = solve_contraction_layer(
                    code.num_qubits,
                    alive_edges,
                    x_supports,
                    z_supports,
                    D=d_try,
                    x_droppable=xd,
                    z_droppable=zd,
                    x_weights=xw,
                    z_weights=zw,
                    edge_tick_weights=None,
                    forbid_sets=forbid_sets,
                    w_cx=w_cx,
                    w_late_tick=0,
                    det_time=det_time,
                    seed=seed + expand + 97,
                    workers=workers,
                    budget=budget,
                )
                if r is not None and (len(r[3]) + len(r[4])) >= max(
                    1, (len(x_supports) + len(z_supports)) // 2
                ):
                    return r
        nxt = set(cur_near)
        for q in cur_near:
            nxt.update(adj_full[q])
        cur_near = nxt

    # Stage 3: Far bulk checks only
    far_x_idx = [i for i, s in enumerate(x_supports) if not (set(s) & near_qubits)]
    far_z_idx = [j for j, s in enumerate(z_supports) if not (set(s) & near_qubits)]
    r_far = solve_contraction_layer(
        code.num_qubits,
        alive_edges,
        [x_supports[i] for i in far_x_idx],
        [z_supports[j] for j in far_z_idx],
        D=D + 1 if allow_adaptive_depth else D,
        w_cx=w_cx,
        det_time=det_time,
        seed=seed,
        workers=workers,
        budget=budget,
    )
    if r_far is not None:
        tk, xr, zr, xk_sub, zk_sub = r_far
        return tk, xr, zr, [far_x_idx[i] for i in xk_sub], [far_z_idx[j] for j in zk_sub]

    # Ultra-safe greedy vertex-disjoint Steiner fallback
    adj_alive = build_adj(code.num_qubits, alive_edges)
    used_q: Set[int] = set()
    mt: List[List[Tuple[int, int]]] = []
    xr_out: List[int] = []
    zr_out: List[int] = []
    xk_out: List[int] = []
    zk_out: List[int] = []
    for basis, supps, r_out, k_out in (
        ("X", x_supports, xr_out, xk_out),
        ("Z", z_supports, zr_out, zk_out),
    ):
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


def build_steiner_tree(
    support: Sequence[int], adj: Dict[int, Set[int]]
) -> Optional[Tuple[int, Dict[int, Optional[int]], List[int]]]:
    """Minimal-bridge shortest-path Steiner tree connecting `support` on `adj`."""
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
    """Exact Steiner-tree contraction ticks for one CSS check (`X` or `Z`)."""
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
            packed.append(
                (
                    [list(tk) for tk in ticks],
                    [root] if basis == "X" else [],
                    [root] if basis == "Z" else [],
                    set(uq),
                )
            )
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


def extract_gauge_checks(
    code: BenchmarkCode,
    dead_qubits: Sequence[int],
    alive_edges: Sequence[Tuple[int, int]],
    base_xl: Sequence[int],
    base_zl: Sequence[int],
) -> Tuple[
    List[Tuple[Tuple[int, ...], int, bool, Set[int]]],
    List[Tuple[Tuple[int, ...], int, bool, Set[int]]],
]:
    """Classify surviving connected check pieces with base layer and touched dead qubits."""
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
                    if (not np.any((opp_log @ vec) & 1)) and all(
                        len(cs & io) % 2 == 0 for io in intact_opp
                    ):
                        items.append((comp, int(base_l[i]), True, touched_dead))
        return items

    return (
        _prep(code.x_checks, base_xl, lz_eff, intact_z),
        _prep(code.z_checks, base_zl, lx_eff, intact_x),
    )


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
    comb = np.vstack([mat, pure_stabs]) if pure_stabs.size else mat
    return gf2_rank(comb) - gf2_rank(mat)


def missing_commuting_stabilizers(
    n_qubits: int,
    kept_same: Sequence[Tuple[int, ...]],
    kept_opp: Sequence[Tuple[int, ...]],
    pure_stabs: np.ndarray,
) -> List[Tuple[int, ...]]:
    """Return sparse pure stabilizers commuting with `kept_opp` not spanned by `kept_same`."""
    if not pure_stabs.size:
        return []
    opp_mat = np.zeros((len(kept_opp), n_qubits), dtype=np.uint8)
    for idx_o, s_o in enumerate(kept_opp):
        opp_mat[idx_o, list(s_o)] = 1

    cur = list(kept_same)
    missing: List[Tuple[int, ...]] = []
    for row in pure_stabs:
        if opp_mat.shape[0] and np.any((opp_mat @ row) & 1):
            continue
        if check_basis_spans_stabilizers(n_qubits, cur, row[None, :]) > 0:
            supp = tuple(int(q) for q in np.flatnonzero(row))
            if supp:
                missing.append(supp)
                cur.append(supp)

    if opp_mat.shape[0]:
        anticomm = (opp_mat @ pure_stabs.T) & 1
        ker = gf2_nullspace(anticomm)
        if ker.shape[0]:
            comm_sub = (ker @ pure_stabs) & 1
            if check_basis_spans_stabilizers(n_qubits, cur, comm_sub) > 0:
                cand_rows = [r for r in comm_sub if np.any(r)]
                cand_rows.sort(key=lambda r: int(r.sum()))
                for row in cand_rows:
                    if check_basis_spans_stabilizers(n_qubits, cur, row[None, :]) > 0:
                        supp = tuple(int(q) for q in np.flatnonzero(row))
                        if supp:
                            missing.append(supp)
                            cur.append(supp)
    return missing


def quick_dem_inspect(
    layers_or_circuit: Any,
    code: BenchmarkCode,
    dead_qubits: Sequence[int],
    use_mr: bool = False,
    seed: int = 20261220,
    find_culprits: bool = True,
) -> Dict[str, Any]:
    """Fast internal DEM fault-volume & culprit-qubit inspector for candidate compilers."""
    circ = (
        layers_or_circuit
        if isinstance(layers_or_circuit, stim.Circuit)
        else layers_to_stim_circuit(layers_or_circuit, use_mr=use_mr)
    )
    pt, n_layers, _ = split_physical_ticks(circ, code.num_qubits)
    if not pt or n_layers <= 0:
        return {
            "valid": False,
            "dem_cost": 1e9,
            "ticks_per_layer": 99.0,
            "n_layers": 0,
            "d_min": 0,
            "d_by_ch": {},
            "culprit_qubits": set(),
        }
    try:
        noisy = build_memory_circuit_from_physical_ticks(
            pt,
            code,
            dead_qubits,
            mode="joint_mpp",
            noise_model="uniform",
            p=2.5e-3,
            n_repeats=1,
        )
        dem = noisy.detector_error_model(decompose_errors=False)
    except Exception as exc:
        return {
            "valid": False,
            "error": str(exc),
            "dem_cost": 1e9,
            "ticks_per_layer": len(pt) / max(1, n_layers),
            "n_layers": n_layers,
            "heavy_hyperedges": 0,
            "culprit_qubits": set(),
        }

    dem_errors = [inst for inst in dem.flattened() if inst.type == "error"]
    total_fault_cost = 0.0
    heavy_insts: List[Tuple[float, stim.DemInstruction]] = []
    for inst in dem_errors:
        p_e = float(inst.args_copy()[0])
        deg = sum(1 for t in inst.targets_copy() if t.is_relative_detector_id())
        total_fault_cost += p_e * max(1, deg) * max(1, deg)
        if deg >= 4:
            heavy_insts.append((p_e * deg * deg, inst))
    dem_cost = total_fault_cost * max(1, n_layers)

    culprit_qubits: Set[int] = set()
    if find_culprits and heavy_insts:
        heavy_insts.sort(key=lambda x: -x[0])
        filt = stim.DetectorErrorModel()
        for _, inst in heavy_insts[:8]:
            filt.append(inst)
        for ex in noisy.explain_detector_error_model_errors(dem_filter=filt):
            for loc in ex.circuit_error_locations[:1]:
                for fp in loc.flipped_pauli_product:
                    if fp.gate_target.value < code.num_qubits:
                        culprit_qubits.add(fp.gate_target.value)

    return {
        "valid": True,
        "dem_cost": float(dem_cost),
        "ticks_per_layer": len(pt) / max(1, n_layers),
        "n_layers": int(n_layers),
        "heavy_hyperedges": len(heavy_insts),
        "culprit_qubits": culprit_qubits,
    }
