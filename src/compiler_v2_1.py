"""Commuting Quotient-Reduced, KMB-Broadcast, DEM-Refined QEC Dropout Compiler (v2.1).

Design summary (changes relative to the earlier v2 prototype):
  1. Finished candidates are chosen by a short circuit-level simulation (failure rate
     per layer), rather than by a DEM-cost proxy alone.
  2. A DEM-refined schedule is kept only if it also yields a lower simulated failure rate.
  3. Layer fills have their own solver budget, so earlier solves do not starve them.
  4. Rescue solves stop after two solver calls, and thin results are rejected.
  5. Base layers get a fixed solver cap regardless of remaining budget.
  6. A schedule with a starved (nearly empty) layer never outranks a non-starved one.
  7. This module owns its internal deterministic budget; caller `det_budget` is ignored.
  8. `run_compiler` returns a per-map compilation report alongside compiled circuits.
  9. Solver calls that reach the 60 s wall-clock cutoff are flagged in the report.

Helper primitives imported from `qec_lib` in the footer:
  - `np`, `stim`, `cp_model` (OR-Tools CP-SAT for custom scheduling/partitioning)
  - `DetBudgetTracker`, `build_adj`, `is_connected_subset`, `connected_components_subset`
  - `defect_neighborhood_qubits`, `extract_defect_clusters`, `default_contraction_depth`
  - `edge_vector_weights`, `extract_gauge_checks`, `check_basis_spans_stabilizers`
  - `missing_commuting_stabilizers`, `solve_contraction_layer`, `solve_layer_robust`
  - `build_steiner_tree`, `steiner_contraction_ticks`, `pack_steiner_layers`
  - `layers_to_stim_circuit`, `quick_dem_inspect`
"""

import collections
import math
import time

W_CX = 100
W_VEC_SYNC = 12
DEM_MAX_ITERS = 5
DEM_PENALTY_LAST = 52
DEM_PENALTY_MID = 26
DEM_PENALTY_EARLY = 14
WALL_LIMIT_SEARCH = 11.5
WALL_LIMIT_REFINE = 18.0

# v2.1 budgets, in OR-Tools deterministic-time units. Callers cannot change them (C7).
COMPILER_VERSION = "2.1"
MAIN_DET_BUDGET = 6.0      # base layers, rescues, second plan, refinement
FILL_DET_BUDGET = 1.0      # layer fills only (C3)
BASE_SOLVE_CAP = 1.2       # per base-layer solve (C5)
RESCUE_CAP = 0.40          # per rescue solver call, two calls at most (C4)
MIN_KEEP = 0.80            # reject a rescue keeping less than this share of the checks offered (C4)
STARVED_RATIO = 0.40       # a layer below this share of the fuller base layer is starved (C6)
SOLVE_WALL_ALARM_S = 60.0  # primitives.py stops any single solve after 60 s of real time (C9)

# v2.1 choice between finished candidates (C1, C2).
PICK_BY_SIM = True         # False restores v2's proxy choice; used only by the regression test
PICK_SHOTS = 300
PICK_P = 2.5e-3
PICK_LAYERS = 12
PICK_SEED_OFFSET = 881


# ---------------------------------------------------------------------------
# 1. Bitmask GF(2) Linear Algebra & Connectivity-Aware Quotient Reduction
# ---------------------------------------------------------------------------

class GF2Space:
    """Fast integer-bitmask GF(2) utilities for stabilizer span & quotient reduction."""

    @staticmethod
    def to_mask(supp):
        m = 0
        for q in supp:
            m |= 1 << int(q)
        return m

    @staticmethod
    def from_mask(mask):
        out = []
        m = int(mask)
        while m:
            lsb = m & -m
            out.append(lsb.bit_length() - 1)
            m ^= lsb
        return tuple(out)

    @classmethod
    def stabs_to_masks(cls, stabs):
        if stabs is None:
            return []
        if isinstance(stabs, np.ndarray) and stabs.ndim == 2:
            masks = []
            for r in range(stabs.shape[0]):
                m = 0
                for q in np.flatnonzero(stabs[r]):
                    m |= 1 << int(q)
                if m:
                    masks.append(m)
            return masks
        masks = []
        for s in stabs:
            m = cls.to_mask(s)
            if m:
                masks.append(m)
        return masks

    @staticmethod
    def basis(masks):
        pivots = {}
        for m in masks:
            x = int(m)
            while x:
                b = x.bit_length() - 1
                piv = pivots.get(b)
                if piv is None:
                    pivots[b] = x
                    break
                x ^= piv
        return pivots

    @staticmethod
    def in_span(mask, pivots):
        x = int(mask)
        while x:
            b = x.bit_length() - 1
            piv = pivots.get(b)
            if piv is None:
                return False
            x ^= piv
        return True

    @classmethod
    def commuting_subspace(cls, same_masks, opp_masks):
        """Return basis masks of span(same_masks) intersect (opp_masks)^perp."""
        same_pivs = cls.basis(same_masks)
        if not same_pivs:
            return []
        same_list = list(same_pivs.values())

        opp_pivs = cls.basis(opp_masks)
        opp_active = [
            om for om in opp_pivs.values()
            if any(((sm & om).bit_count() & 1) for sm in same_list)
        ]
        if not opp_active:
            return same_list

        syn_pivots = {}
        comm_masks = []
        for sm in same_list:
            syn = 0
            for j, om in enumerate(opp_active):
                if (sm & om).bit_count() & 1:
                    syn |= 1 << j
            cur_m = sm
            while syn:
                b = syn.bit_length() - 1
                entry = syn_pivots.get(b)
                if entry is None:
                    syn_pivots[b] = (syn, cur_m)
                    break
                syn ^= entry[0]
                cur_m ^= entry[1]
            if syn == 0 and cur_m:
                comm_masks.append(cur_m)
        return list(cls.basis(comm_masks).values())

    @classmethod
    def deficit(cls, same_masks, opp_masks, target_masks):
        """Exact count of independent target stabilizers outside span(same) cap opp^perp."""
        comm_masks = cls.commuting_subspace(same_masks, opp_masks)
        pivots = cls.basis(comm_masks)
        miss = 0
        for tm in target_masks:
            x = int(tm)
            while x:
                b = x.bit_length() - 1
                piv = pivots.get(b)
                if piv is None:
                    pivots[b] = x
                    miss += 1
                    break
                x ^= piv
        return miss

    @classmethod
    def min_weight_missing(
        cls,
        num_qubits,
        kept_same,
        kept_opp,
        target_stabs,
        target_masks,
        extra_pool_masks,
        adj,
    ):
        """Find a connected-priority, minimum-weight basis of missing commuting stabilizers."""
        raw_miss = missing_commuting_stabilizers(num_qubits, kept_same, kept_opp, target_stabs)
        if not raw_miss:
            return []

        same_masks = [cls.to_mask(s) for s in kept_same if s]
        opp_masks = [cls.to_mask(s) for s in kept_opp if s]
        comm_list = cls.commuting_subspace(same_masks, opp_masks)
        comm_pivs = cls.basis(comm_list)
        target_pivs = cls.basis(target_masks)

        opp_active = list(cls.basis(opp_masks).values())
        reducers = []
        seen_red = set()
        for sm in same_masks:
            if sm and sm not in seen_red:
                if all(((sm & om).bit_count() & 1) == 0 for om in opp_active):
                    seen_red.add(sm)
                    reducers.append(sm)
        for cm in comm_list:
            if cm and cm not in seen_red and cm.bit_count() <= 14:
                seen_red.add(cm)
                reducers.append(cm)
        reducers.sort(key=lambda m: m.bit_count())

        # Cache component counts for fast connectivity-aware scoring
        comp_cache = {}

        def mask_metrics(m):
            c = comp_cache.get(m)
            if c is None:
                c = len(connected_components_subset(cls.from_mask(m), adj))
                comp_cache[m] = c
            w = m.bit_count()
            return (c, w)

        def reduce_mask(m):
            best = m
            bw = best.bit_count()
            # Phase 1: fast weight reduction
            for _ in range(4):
                improved = False
                for r in reducers:
                    if best & r:
                        cand = best ^ r
                        cw = cand.bit_count()
                        if 0 < cw < bw:
                            best = cand
                            bw = cw
                            improved = True
                if not improved:
                    break
            # Phase 2: connectivity improvement (allow up to +1 weight if it merges components!)
            bc, bw = mask_metrics(best)
            if bc > 1:
                for _ in range(2):
                    improved = False
                    for r in reducers:
                        if best & r:
                            cand = best ^ r
                            cw = cand.bit_count()
                            if 0 < cw <= bw + 1:
                                cc, _ = mask_metrics(cand)
                                if (cc < bc) or (cc == bc and cw < bw):
                                    best = cand
                                    bc, bw = cc, cw
                                    improved = True
                    if not improved or bc == 1:
                        break
            return best

        raw_pool = set()
        for tm in target_masks:
            if tm and not cls.in_span(tm, comm_pivs):
                raw_pool.add(tm)
        for em in extra_pool_masks:
            if em and cls.in_span(em, target_pivs) and not cls.in_span(em, comm_pivs):
                raw_pool.add(em)
        for s in raw_miss:
            m = cls.to_mask(s)
            if m and cls.in_span(m, target_pivs) and not cls.in_span(m, comm_pivs):
                raw_pool.add(m)

        reduced_cands = set()
        for m in sorted(raw_pool):
            rm = reduce_mask(m)
            if rm and not cls.in_span(rm, comm_pivs):
                reduced_cands.add(rm)

        # Pairwise XORs among small candidates to expose lighter / connected generators
        small_list = sorted(reduced_cands, key=lambda m: (mask_metrics(m), m.bit_count()))[:28]
        for i in range(len(small_list)):
            mi = small_list[i]
            ci, wi = mask_metrics(mi)
            for j in range(i + 1, len(small_list)):
                mj = small_list[j]
                if mi & mj:
                    x = reduce_mask(mi ^ mj)
                    if x and not cls.in_span(x, comm_pivs):
                        cx, wx = mask_metrics(x)
                        cj, wj = mask_metrics(mj)
                        if (cx, wx) < max((ci, wi), (cj, wj)):
                            reduced_cands.add(x)

        def cand_key(m):
            c, w = mask_metrics(m)
            # Strongly prefer connected weight <= 10 (directly contractable!), then low weight & low components
            direct_tier = 0 if (c == 1 and w <= 8) else (1 if (c == 1 and w <= 12) else 2)
            return (direct_tier, c, w, cls.from_mask(m))

        ordered = sorted(reduced_cands, key=cand_key)
        cur_pivs = dict(comm_pivs)
        picked = []
        for m in ordered:
            x = int(m)
            while x:
                b = x.bit_length() - 1
                piv = cur_pivs.get(b)
                if piv is None:
                    cur_pivs[b] = x
                    picked.append(cls.from_mask(m))
                    break
                x ^= piv

        # Safety net: guarantee exact spanning of target_stabs
        still = missing_commuting_stabilizers(
            num_qubits, list(kept_same) + picked, kept_opp, target_stabs
        )
        for s in still:
            m = reduce_mask(cls.to_mask(s))
            picked.append(cls.from_mask(m) if m else tuple(s))
        return picked


# ---------------------------------------------------------------------------
# 2. KMB + Multi-Seed Optimal-Root Broadcast-Depth Steiner Repair Engine
# ---------------------------------------------------------------------------

class SteinerRepairEngine:
    """Builds low-diameter Steiner trees and self-verified minimum-depth contractions."""

    @staticmethod
    def _bfs_shortest_path(start_nodes, target_set, avail_adj):
        parent = {}
        q = collections.deque()
        for s in start_nodes:
            parent[s] = -1
            q.append(s)
        found = None
        while q:
            u = q.popleft()
            if u in target_set:
                found = u
                break
            for v in avail_adj[u]:
                if v not in parent:
                    parent[v] = u
                    q.append(v)
        if found is None:
            return None
        path = []
        cur = found
        while cur != -1:
            path.append(cur)
            cur = parent[cur]
        path.reverse()
        return path

    @staticmethod
    def _tree_diameter(tree_adj):
        if len(tree_adj) <= 1:
            return 0
        u0 = min(tree_adj)
        dist = {u0: 0}
        for _ in range(2):
            dist = {u0: 0}
            dq = collections.deque([u0])
            while dq:
                u = dq.popleft()
                for nb in tree_adj[u]:
                    if nb not in dist:
                        dist[nb] = dist[u] + 1
                        dq.append(nb)
            u0 = max(dist, key=dist.get)
        return dist[u0]

    @staticmethod
    def _prune_steiner_leaves(tree_adj, t_set):
        changed = True
        while changed:
            changed = False
            for u in list(tree_adj.keys()):
                if u not in t_set and len(tree_adj[u]) <= 1:
                    for nb in tree_adj[u]:
                        tree_adj[nb].remove(u)
                    del tree_adj[u]
                    changed = True

    @classmethod
    def _kmb_steiner_tree(cls, terminals, avail_adj):
        """Kou-Markowsky-Berman metric-closure 2-approx Steiner tree."""
        t_list = sorted(terminals)
        t_set = set(t_list)
        k = len(t_list)
        if k <= 1:
            return {u: [] for u in t_set}

        # Shortest path tree from each terminal
        sp_dist = {}
        sp_parent = {}
        for t in t_list:
            par = {t: -1}
            dist = {t: 0}
            dq = collections.deque([t])
            seen_t = 1
            while dq:
                u = dq.popleft()
                du = dist[u]
                for v in avail_adj[u]:
                    if v not in dist:
                        dist[v] = du + 1
                        par[v] = u
                        dq.append(v)
                        if v in t_set:
                            seen_t += 1
                if seen_t == k:
                    break
            if seen_t < k:
                return None
            sp_dist[t] = dist
            sp_parent[t] = par

        # Prim's MST on terminal metric closure
        in_mst = {t_list[0]}
        mst_edges = []
        while len(in_mst) < k:
            best_e = None
            best_d = 10**9
            for u in in_mst:
                du = sp_dist[u]
                for v in t_list:
                    if v not in in_mst and du[v] < best_d:
                        best_d = du[v]
                        best_e = (u, v)
            if best_e is None:
                return None
            mst_edges.append(best_e)
            in_mst.add(best_e[1])

        # Expand MST edges into shortest paths
        sub_nodes = set()
        for u, v in mst_edges:
            cur = v
            par = sp_parent[u]
            while cur != -1:
                sub_nodes.add(cur)
                cur = par[cur]

        # Build BFS spanning tree on induced subgraph of sub_nodes (try starting from central terminal)
        best_tree = None
        best_key = (10**9, 10**9)
        for root_seed in (t_list[0], t_list[k // 2]):
            tree_adj = {root_seed: []}
            vis = {root_seed}
            dq = collections.deque([root_seed])
            while dq:
                u = dq.popleft()
                for v in avail_adj[u]:
                    if v in sub_nodes and v not in vis:
                        vis.add(v)
                        tree_adj.setdefault(u, []).append(v)
                        tree_adj[v] = [u]
                        dq.append(v)
            if not (t_set <= vis):
                continue
            cls._prune_steiner_leaves(tree_adj, t_set)
            key = (cls._tree_diameter(tree_adj), len(tree_adj))
            if key < best_key:
                best_key = key
                best_tree = tree_adj
        return best_tree

    @classmethod
    def build_tree(cls, terminals, avail_adj):
        """Return lowest-diameter Steiner tree spanning terminals in avail_adj."""
        t_set = set(terminals)
        if len(t_set) <= 1:
            return {u: [] for u in t_set}

        candidates = []
        kmb = cls._kmb_steiner_tree(t_set, avail_adj)
        if kmb is not None:
            candidates.append(kmb)

        # Multi-seed greedy nearest-terminal trees
        t_list = sorted(t_set)
        seeds = [t_list[0]]
        if len(t_list) >= 3:
            seeds.append(t_list[len(t_list) // 2])
        if len(t_list) >= 2:
            seeds.append(t_list[-1])

        for seed in seeds:
            tree_nodes = {seed}
            tree_adj = {seed: []}
            rem = set(t_set) - tree_nodes
            ok = True
            while rem:
                path = cls._bfs_shortest_path(tree_nodes, rem, avail_adj)
                if path is None:
                    ok = False
                    break
                for a, b in zip(path[:-1], path[1:]):
                    if b not in tree_nodes:
                        tree_nodes.add(b)
                        tree_adj.setdefault(a, []).append(b)
                        tree_adj.setdefault(b, []).append(a)
                    if b in rem:
                        rem.remove(b)
            if ok:
                cls._prune_steiner_leaves(tree_adj, t_set)
                candidates.append(tree_adj)

        if not candidates:
            return None
        return min(candidates, key=lambda tr: (cls._tree_diameter(tr), len(tr)))

    @classmethod
    def schedule_tree(cls, tree_adj, terminals, ptype, ac_set):
        """Find optimal root & verified minimum-depth contraction ticks on tree_adj."""
        t_set = set(terminals)
        if len(t_set) == 1:
            return [], next(iter(t_set))

        # Candidate roots: every terminal + any non-terminal adjacent to a terminal (center bridge!)
        cand_roots = list(sorted(t_set))
        for u in sorted(tree_adj.keys()):
            if u not in t_set and any(nb in t_set for nb in tree_adj[u]):
                cand_roots.append(u)

        best_ticks = None
        best_root = None
        best_key = (10**9, 10**9)

        for root in cand_roots:
            parent = {root: -1}
            children = {u: [] for u in tree_adj}
            order = []
            dq = collections.deque([root])
            while dq:
                u = dq.popleft()
                order.append(u)
                for nb in tree_adj[u]:
                    if nb not in parent:
                        parent[nb] = u
                        children[u].append(nb)
                        dq.append(nb)

            # Bottom-up broadcast height
            b_height = {}
            for u in reversed(order):
                if not children[u]:
                    b_height[u] = 0
                else:
                    ch_h = sorted((b_height[c] for c in children[u]), reverse=True)
                    b_height[u] = max(h + idx + 1 for idx, h in enumerate(ch_h))
                if u not in t_set:
                    b_height[u] += 1

            # Phase 1: top-down broadcast (in uncontraction order)
            busy = {u: set() for u in tree_adj}
            t_on = {root: 0}
            gate_events = []

            for u in order:
                chs = sorted(children[u], key=lambda c: (-b_height[c], c))
                for c in chs:
                    t = t_on[u]
                    while t in busy[u] or t in busy[c]:
                        t += 1
                    busy[u].add(t)
                    busy[c].add(t)
                    t_on[c] = t + 1
                    if ptype == "Z":
                        gate_events.append((t, c, u))
                    else:
                        gate_events.append((t, u, c))

            # Phase 2: bottom-up cancellation of all non-terminal nodes (including root if non-terminal)
            t_ready = {u: (max(busy[u]) + 1 if busy[u] else t_on[u]) for u in tree_adj}
            cancel_ok = True
            for u in reversed(order):
                if u in t_set:
                    continue
                partners = []
                if parent[u] != -1:
                    partners.append(parent[u])
                partners.extend(c for c in children[u] if c in t_set)
                if not partners:
                    cancel_ok = False
                    break
                best_t = 10**9
                best_p = None
                for p in partners:
                    t = max(t_ready[u], t_on[p])
                    while t in busy[u] or t in busy[p]:
                        t += 1
                    pref = 0 if p != parent[u] else 1
                    cur_pref = 0 if best_p != parent[u] else 1
                    if (t, pref) < (best_t, cur_pref):
                        best_t = t
                        best_p = p
                busy[u].add(best_t)
                busy[best_p].add(best_t)
                if best_p == parent[u]:
                    t_ready[best_p] = max(t_ready[best_p], best_t + 1)
                if ptype == "Z":
                    gate_events.append((best_t, u, best_p))
                else:
                    gate_events.append((best_t, best_p, u))

            if not cancel_ok or not gate_events:
                continue

            max_t = max(t for t, _, _ in gate_events)
            uncon_ticks = [[] for _ in range(max_t + 1)]
            for t, a, b in gate_events:
                uncon_ticks[t].append((a, b))
            ticks = list(reversed(uncon_ticks))

            # Exact GF(2) & coupler verification
            ok = True
            cur_mask = GF2Space.to_mask(t_set)
            for tk in ticks:
                used_tk = set()
                for a, b in tk:
                    if (a, b) not in ac_set or a in used_tk or b in used_tk:
                        ok = False
                        break
                    used_tk.add(a)
                    used_tk.add(b)
                    if ptype == "Z":
                        if (cur_mask >> b) & 1:
                            cur_mask ^= 1 << a
                    else:
                        if (cur_mask >> a) & 1:
                            cur_mask ^= 1 << b
                if not ok:
                    break
            if not ok or cur_mask != (1 << root):
                continue

            n_gates = sum(len(tk) for tk in ticks)
            key = (len(ticks), n_gates)
            if key < best_key:
                best_key = key
                best_ticks = ticks
                best_root = root

        return best_ticks, best_root

    @classmethod
    def estimate_depth(cls, supp, ptype, adj, ac_set):
        """Quickly compute exact contraction depth of a single repair stabilizer."""
        tree = cls.build_tree(supp, adj)
        if tree is None:
            return 99
        ticks, _ = cls.schedule_tree(tree, supp, ptype, ac_set)
        return len(ticks) if ticks is not None else 99

    @classmethod
    def pack_layers(cls, repair, adj, ac_set, D):
        """Pack repair stabilizers into minimal-depth Steiner layers, matching or reducing library depth."""
        if not repair:
            return []
        lib_layers = pack_steiner_layers(repair, adj)

        sorted_rep = sorted(repair, key=lambda item: (-len(item[0]), item[1]))
        bins = []
        custom_ok = True

        for supp, ptype in sorted_rep:
            s_set = set(supp)
            best_bin_idx = None
            best_res = None
            best_score = (10**9, 10**9)

            for b_idx, b in enumerate(bins):
                if b["used"] & s_set:
                    continue
                avail_adj = [
                    [v for v in adj[u] if v not in b["used"]] if u not in b["used"] else []
                    for u in range(len(adj))
                ]
                tree = cls.build_tree(s_set, avail_adj)
                if tree is None:
                    continue
                ticks, root = cls.schedule_tree(tree, s_set, ptype, ac_set)
                if ticks is None:
                    continue
                cur_d = max((len(it[0]) for it in b["items"]), default=0)
                new_d = max(cur_d, len(ticks))
                if len(ticks) <= max(D + 2, cur_d + 1):
                    sc = (new_d - cur_d, len(ticks))
                    if sc < best_score:
                        best_score = sc
                        best_bin_idx = b_idx
                        best_res = (ticks, root, set(tree.keys()))

            if best_bin_idx is not None:
                ticks, root, t_nodes = best_res
                bins[best_bin_idx]["used"].update(t_nodes)
                bins[best_bin_idx]["items"].append((ticks, root, ptype))
            else:
                tree = cls.build_tree(s_set, adj)
                if tree is None:
                    custom_ok = False
                    break
                ticks, root = cls.schedule_tree(tree, s_set, ptype, ac_set)
                if ticks is None:
                    custom_ok = False
                    break
                bins.append({"used": set(tree.keys()), "items": [(ticks, root, ptype)]})

        if not custom_ok:
            return lib_layers

        custom_layers = []
        for b in bins:
            max_d = max((len(it[0]) for it in b["items"]), default=0)
            merged = [[] for _ in range(max_d)]
            xr, zr = [], []
            for ticks, root, ptype in b["items"]:
                off = max_d - len(ticks)
                for k, tk in enumerate(ticks):
                    merged[off + k].extend(tk)
                if ptype == "X":
                    xr.append(root)
                else:
                    zr.append(root)
            custom_layers.append((merged, xr, zr))

        def metric(st_layers):
            return (
                len(st_layers),
                sum(len(t) for t, _, _ in st_layers),
                sum(len(tk) for t, _, _ in st_layers for tk in t),
            )

        return custom_layers if metric(custom_layers) <= metric(lib_layers) else lib_layers

    @staticmethod
    def overlay_bulk(ctx, steiner_layer, bulk_x, bulk_z, sync_w, seed_off, det_time):
        """Overlay non-overlapping intact bulk checks onto a Steiner repair layer."""
        st_ticks, st_xr, st_zr = steiner_layer
        used_q = (
            set(st_xr)
            | set(st_zr)
            | {q for tk in st_ticks for a, b in tk for q in (a, b)}
        )
        rem_x = [s for s in bulk_x if not (set(s) & used_q)]
        rem_z = [s for s in bulk_z if not (set(s) & used_q)]
        if not rem_x and not rem_z:
            return steiner_layer
        ac_comp = [(u, v) for (u, v) in ctx.ac if u not in used_q and v not in used_q]
        comp_edges = set(ac_comp) | {(v, u) for (u, v) in ac_comp}
        w_comp = (
            {k: v for k, v in sync_w.items() if (k[1], k[2]) in comp_edges}
            if sync_w
            else None
        )
        r_bulk = solve_layer_robust(
            ctx.code,
            ac_comp,
            rem_x,
            rem_z,
            D=ctx.D,
            near_qubits=ctx.near_q | used_q,
            allow_adaptive_depth=False,
            edge_tick_weights=w_comp,
            w_cx=W_CX,
            det_time=det_time,
            seed=ctx.seed + seed_off,
            workers=2,
            budget=ctx.fill_budget,
        )
        bticks, bxr, bzr, _, _ = r_bulk
        if not bticks and not bxr and not bzr:
            return steiner_layer
        max_d = max(len(st_ticks), len(bticks))
        merged = [[] for _ in range(max_d)]
        st_off = max_d - len(st_ticks)
        for k, tk in enumerate(st_ticks):
            merged[st_off + k].extend(tk)
        b_off = max_d - len(bticks)
        for k, tk in enumerate(bticks):
            merged[b_off + k].extend(tk)
        return (merged, list(st_xr) + list(bxr), list(st_zr) + list(bzr))


# ---------------------------------------------------------------------------
# 3. Problem Context & Anticommutation Graph
# ---------------------------------------------------------------------------

class DropoutContext:
    """Centralized immutable context for a single map compilation."""

    def __init__(self, code, dead_qubits, dead_couplers, base_partition, seed, det_budget):
        self.t_start = time.perf_counter()
        self.code = code
        self.num_qubits = code.num_qubits
        self.dead_qubits = [int(q) for q in dead_qubits]
        self.dead_couplers = dead_couplers
        self.seed = int(seed)
        self.budget = DetBudgetTracker(det_budget)
        self.fill_budget = DetBudgetTracker(FILL_DET_BUDGET)

        self.ac = sorted(code.alive_couplers(dead_qubits, dead_couplers))
        self.ac_set = set(self.ac) | {(v, u) for (u, v) in self.ac}
        self.adj = build_adj(self.num_qubits, self.ac)
        self.D = default_contraction_depth(code)

        self.near_q = defect_neighborhood_qubits(code, dead_qubits, dead_couplers, hops=1)
        self.near_q2 = defect_neighborhood_qubits(code, dead_qubits, dead_couplers, hops=2)
        self.clusters = extract_defect_clusters(code, dead_qubits, max_hop_dist=1)

        self.sx_eff, self.sz_eff, _, _ = code.defective_css_subspace(dead_qubits)
        self.sx_eff_masks = GF2Space.stabs_to_masks(self.sx_eff)
        self.sz_eff_masks = GF2Space.stabs_to_masks(self.sz_eff)

        base_xl, base_zl = base_partition
        x_items, z_items = extract_gauge_checks(code, dead_qubits, self.ac, base_xl, base_zl)
        self.ix = [(tuple(s), int(l)) for (s, l, brk, td) in x_items if s and not brk]
        self.iz = [(tuple(s), int(l)) for (s, l, brk, td) in z_items if s and not brk]
        self.bx = [(tuple(s), int(l), tuple(td)) for (s, l, brk, td) in x_items if s and brk]
        self.bz = [(tuple(s), int(l), tuple(td)) for (s, l, brk, td) in z_items if s and brk]

        self.ix_conn = [is_connected_subset(s, self.adj) for s, _ in self.ix]
        self.iz_conn = [is_connected_subset(s, self.adj) for s, _ in self.iz]
        self.bx_conn = [is_connected_subset(s, self.adj) for s, _, _ in self.bx]
        self.bz_conn = [is_connected_subset(s, self.adj) for s, _, _ in self.bz]

        self.bx_masks = [GF2Space.to_mask(item[0]) for item in self.bx]
        self.bz_masks = [GF2Space.to_mask(item[0]) for item in self.bz]

        self.anti_comps, self.iso_x, self.iso_z = self._build_anti_graph()
        self.ix_base_masks = [GF2Space.to_mask(s) for s, _ in self.ix] + [
            self.bx_masks[i] for i in self.iso_x
        ]
        self.iz_base_masks = [GF2Space.to_mask(s) for s, _ in self.iz] + [
            self.bz_masks[j] for j in self.iso_z
        ]
        self.ix_conn_base_masks = [
            GF2Space.to_mask(s) for (s, _), c in zip(self.ix, self.ix_conn) if c
        ] + [self.bx_masks[i] for i in self.iso_x if self.bx_conn[i]]
        self.iz_conn_base_masks = [
            GF2Space.to_mask(s) for (s, _), c in zip(self.iz, self.iz_conn) if c
        ] + [self.bz_masks[j] for j in self.iso_z if self.bz_conn[j]]

        # Extra candidate masks for quotient reduction (pairwise & triple dead-qubit products)
        self.extra_x_pool = self._build_extra_pool(self.ix, self.bx, self.bx_masks)
        self.extra_z_pool = self._build_extra_pool(self.iz, self.bz, self.bz_masks)

        self._sync_cache = {}

    def elapsed(self):
        return time.perf_counter() - self.t_start

    def sync_weights(self, D_val, layer_idx, seed_off=0):
        key = (D_val, layer_idx, seed_off)
        w = self._sync_cache.get(key)
        if w is None:
            w = edge_vector_weights(
                self.code, self.ac, D_val, W_VEC_SYNC, self.seed + seed_off, layer_idx=layer_idx
            )
            self._sync_cache[key] = w
        return dict(w)

    def _build_anti_graph(self):
        nx, nz = len(self.bx), len(self.bz)
        adj_x = [[] for _ in range(nx)]
        adj_z = [[] for _ in range(nz)]
        for i in range(nx):
            mi = self.bx_masks[i]
            for j in range(nz):
                if (mi & self.bz_masks[j]).bit_count() & 1:
                    adj_x[i].append(j)
                    adj_z[j].append(i)

        vis_x = [False] * nx
        vis_z = [False] * nz
        comps = []
        iso_x, iso_z = [], []

        for i in range(nx):
            if not adj_x[i]:
                vis_x[i] = True
                iso_x.append(i)
        for j in range(nz):
            if not adj_z[j]:
                vis_z[j] = True
                iso_z.append(j)

        for i in range(nx):
            if vis_x[i]:
                continue
            cx, cz = [], []
            q = collections.deque([("X", i)])
            vis_x[i] = True
            while q:
                tp, idx = q.popleft()
                if tp == "X":
                    cx.append(idx)
                    for nb in adj_x[idx]:
                        if not vis_z[nb]:
                            vis_z[nb] = True
                            q.append(("Z", nb))
                else:
                    cz.append(idx)
                    for nb in adj_z[idx]:
                        if not vis_x[nb]:
                            vis_x[nb] = True
                            q.append(("X", nb))
            comps.append((sorted(cx), sorted(cz)))
        return comps, sorted(iso_x), sorted(iso_z)

    @staticmethod
    def _build_extra_pool(intact, broken, broken_masks):
        pool = [GF2Space.to_mask(s) for s, _ in intact]
        n = len(broken)
        td_sets = [set(item[2]) for item in broken]
        for i in range(n):
            mi = broken_masks[i]
            tdi = td_sets[i]
            for j in range(i + 1, n):
                if tdi & td_sets[j]:
                    mij = mi ^ broken_masks[j]
                    pool.append(mij)
                    if n <= 18:
                        for k in range(j + 1, n):
                            if (tdi | td_sets[j]) & td_sets[k]:
                                pool.append(mij ^ broken_masks[k])
        return pool


# ---------------------------------------------------------------------------
# 4. Hardware-Aware Pure-Commuting Gauge-Fix Planner
# ---------------------------------------------------------------------------

class CommutingGaugePlanner:
    """Selects optimal pure-commuting broken-check independent sets via exact GF(2)."""

    def __init__(self, ctx):
        self.ctx = ctx

    def _complete_mis(self, seed_x, seed_z, prefer_x_first=False):
        ctx = self.ctx
        iso_x_set = set(ctx.iso_x)
        iso_z_set = set(ctx.iso_z)
        sx = set(seed_x)
        sz = set(seed_z)

        # Order candidates: connected broken checks first, then lower weight
        x_order = sorted(
            (i for i in range(len(ctx.bx)) if i not in iso_x_set),
            key=lambda i: (0 if ctx.bx_conn[i] else 1, len(ctx.bx[i][0]), i),
        )
        z_order = sorted(
            (j for j in range(len(ctx.bz)) if j not in iso_z_set),
            key=lambda j: (0 if ctx.bz_conn[j] else 1, len(ctx.bz[j][0]), j),
        )

        def add_x():
            for i in x_order:
                if i not in sx:
                    mi = ctx.bx_masks[i]
                    if all(((mi & ctx.bz_masks[j]).bit_count() & 1) == 0 for j in sz):
                        sx.add(i)

        def add_z():
            for j in z_order:
                if j not in sz:
                    mj = ctx.bz_masks[j]
                    if all(((mj & ctx.bx_masks[i]).bit_count() & 1) == 0 for i in sx):
                        sz.add(j)

        if prefer_x_first:
            add_x()
            add_z()
        else:
            add_z()
            add_x()
        return tuple(sorted(sx)), tuple(sorted(sz))

    def _generate_candidates(self):
        ctx = self.ctx
        iso_x_set = set(ctx.iso_x)
        iso_z_set = set(ctx.iso_z)
        seen = set()

        def register(sx, sz):
            # Ensure mutual commutation and complete to MIS
            sx1 = [i for i in sx if all(((ctx.bx_masks[i] & ctx.bz_masks[j]).bit_count() & 1) == 0 for j in sz)]
            seen.add(self._complete_mis(sx1, sz, prefer_x_first=False))
            sz2 = [j for j in sz if all(((ctx.bz_masks[j] & ctx.bx_masks[i]).bit_count() & 1) == 0 for i in sx)]
            seen.add(self._complete_mis(sx, sz2, prefer_x_first=True))

        # A. Per-cluster polarities (exact up to 6 clusters)
        q_to_cl = {q: idx for idx, cl in enumerate(ctx.clusters) for q in cl}
        n_cl = len(ctx.clusters)
        if 0 < n_cl <= 6:
            for mask in range(1 << n_cl):
                sx = [
                    i for i, (_, _, td) in enumerate(ctx.bx)
                    if i not in iso_x_set and td and all(((mask >> q_to_cl[q]) & 1) == 1 for q in td if q in q_to_cl)
                ]
                sz = [
                    j for j, (_, _, td) in enumerate(ctx.bz)
                    if j not in iso_z_set and td and all(((mask >> q_to_cl[q]) & 1) == 0 for q in td if q in q_to_cl)
                ]
                register(sx, sz)

        # B. Per-dead-qubit polarities (exact up to 8 dead qubits)
        dq_list = sorted(set(ctx.dead_qubits))
        dq_pos = {q: idx for idx, q in enumerate(dq_list)}
        n_dq = len(dq_list)
        if 0 < n_dq <= 8:
            for mask in range(1 << n_dq):
                sx = [
                    i for i, (_, _, td) in enumerate(ctx.bx)
                    if i not in iso_x_set and td and all(((mask >> dq_pos[q]) & 1) == 1 for q in td if q in dq_pos)
                ]
                sz = [
                    j for j, (_, _, td) in enumerate(ctx.bz)
                    if j not in iso_z_set and td and all(((mask >> dq_pos[q]) & 1) == 0 for q in td if q in dq_pos)
                ]
                register(sx, sz)
        elif n_dq > 8:
            for base_parity in (0, 1):
                pol = [(k + base_parity) % 2 for k in range(n_dq)]
                sx = [
                    i for i, (_, _, td) in enumerate(ctx.bx)
                    if i not in iso_x_set and td and all(pol[dq_pos[q]] == 1 for q in td if q in dq_pos)
                ]
                sz = [
                    j for j, (_, _, td) in enumerate(ctx.bz)
                    if j not in iso_z_set and td and all(pol[dq_pos[q]] == 0 for q in td if q in dq_pos)
                ]
                register(sx, sz)

        # C. Per-G_anti-component polarities (exact up to 7 components)
        n_c = len(ctx.anti_comps)
        if n_c == 0:
            seen.add(((), ()))
        elif n_c <= 7:
            for mask in range(1 << n_c):
                sx, sz = [], []
                for c_idx, (cx, cz) in enumerate(ctx.anti_comps):
                    if (mask >> c_idx) & 1:
                        sx.extend(cx)
                    else:
                        sz.extend(cz)
                seen.add((tuple(sorted(sx)), tuple(sorted(sz))))
        else:
            for parity in (0, 1):
                sx, sz = [], []
                for c_idx, (cx, cz) in enumerate(ctx.anti_comps):
                    if (c_idx + parity) % 2 == 1:
                        sx.extend(cx)
                    else:
                        sz.extend(cz)
                seen.add((tuple(sorted(sx)), tuple(sorted(sz))))

        # D. Connected-priority greedy MIS (avoid disconnected broken checks blocking connected ones!)
        conn_x = [i for i in range(len(ctx.bx)) if i not in iso_x_set and ctx.bx_conn[i]]
        conn_z = [j for j in range(len(ctx.bz)) if j not in iso_z_set and ctx.bz_conn[j]]
        register(conn_x, [])
        register([], conn_z)

        return sorted(seen)

    def select_top_plans(self, max_plans=2):
        """Return up to max_plans diverse, highest-quality commuting plans."""
        ctx = self.ctx
        raw_cands = self._generate_candidates()

        # Fast GF(2) screening on connected checks
        screened = []
        for sel_bx, sel_bz in raw_cands:
            xm_conn = ctx.ix_conn_base_masks + [ctx.bx_masks[i] for i in sel_bx if ctx.bx_conn[i]]
            zm_conn = ctx.iz_conn_base_masks + [ctx.bz_masks[j] for j in sel_bz if ctx.bz_conn[j]]
            dx_c = GF2Space.deficit(xm_conn, zm_conn, ctx.sx_eff_masks)
            dz_c = GF2Space.deficit(zm_conn, xm_conn, ctx.sz_eff_masks)
            def_conn = dx_c + dz_c

            n_disc = sum(0 if ctx.bx_conn[i] else 1 for i in sel_bx) + sum(
                0 if ctx.bz_conn[j] else 1 for j in sel_bz
            )
            n_kept_conn = sum(1 for i in sel_bx if ctx.bx_conn[i]) + sum(
                1 for j in sel_bz if ctx.bz_conn[j]
            )
            screened.append((
                (def_conn, n_disc, abs(dx_c - dz_c), -n_kept_conn),
                def_conn, dx_c, dz_c, sel_bx, sel_bz,
            ))

        screened.sort(key=lambda item: (item[0], item[4], item[5]))

        # Detailed repair-cost evaluation on top 12 distinct candidates
        detailed = []
        for _, def_conn, dx_c, dz_c, sel_bx, sel_bz in screened[:12]:
            kept_x = (
                [s for (s, _), c in zip(ctx.ix, ctx.ix_conn) if c]
                + [ctx.bx[i][0] for i in ctx.iso_x if ctx.bx_conn[i]]
                + [ctx.bx[i][0] for i in sel_bx if ctx.bx_conn[i]]
            )
            kept_z = (
                [s for (s, _), c in zip(ctx.iz, ctx.iz_conn) if c]
                + [ctx.bz[j][0] for j in ctx.iso_z if ctx.bz_conn[j]]
                + [ctx.bz[j][0] for j in sel_bz if ctx.bz_conn[j]]
            )
            miss_x = (
                GF2Space.min_weight_missing(
                    ctx.num_qubits, kept_x, kept_z, ctx.sx_eff, ctx.sx_eff_masks, ctx.extra_x_pool, ctx.adj
                )
                if dx_c > 0
                else []
            )
            miss_z = (
                GF2Space.min_weight_missing(
                    ctx.num_qubits, kept_z, kept_x, ctx.sz_eff, ctx.sz_eff_masks, ctx.extra_z_pool, ctx.adj
                )
                if dz_c > 0
                else []
            )

            all_miss = [(s, "X") for s in miss_x] + [(s, "Z") for s in miss_z]
            max_depth = 0
            n_need_steiner = 0
            sum_weight = 0
            for s, ptype in all_miss:
                w = len(s)
                sum_weight += w
                is_c = is_connected_subset(s, ctx.adj)
                if is_c and w <= 8:
                    d_est = ctx.D
                elif is_c and w <= 12:
                    d_est = ctx.D + 1
                else:
                    n_need_steiner += 1
                    d_est = SteinerRepairEngine.estimate_depth(s, ptype, ctx.adj, ctx.ac_set)
                if d_est > max_depth:
                    max_depth = d_est

            n_kept_conn = sum(1 for i in sel_bx if ctx.bx_conn[i]) + sum(
                1 for j in sel_bz if ctx.bz_conn[j]
            )
            # Rank: zero repair > direct-contractable repair > lowest Steiner depth > fewest missing > light weight > max local detectors
            rank = (
                0 if not all_miss else (1 if n_need_steiner == 0 else 2),
                max_depth,
                len(all_miss),
                sum_weight,
                -n_kept_conn,
            )
            detailed.append({
                "rank": rank,
                "sel_bx": sel_bx,
                "sel_bz": sel_bz,
                "def_conn": def_conn,
                "miss_x": miss_x,
                "miss_z": miss_z,
                "max_depth": max_depth,
                "n_need_steiner": n_need_steiner,
            })

        detailed.sort(key=lambda p: (p["rank"], p["sel_bx"], p["sel_bz"]))
        if not detailed:
            return [{
                "rank": (0, 0, 0, 0, 0),
                "sel_bx": (),
                "sel_bz": (),
                "def_conn": 0,
                "miss_x": [],
                "miss_z": [],
                "max_depth": 0,
                "n_need_steiner": 0,
            }]

        chosen = [detailed[0]]
        if max_plans > 1:
            p0_bx, p0_bz = set(detailed[0]["sel_bx"]), set(detailed[0]["sel_bz"])
            for cand in detailed[1:]:
                # Pick a genuinely different second plan (e.g. flipped polarity bias)
                sym_diff = len(p0_bx ^ set(cand["sel_bx"])) + len(p0_bz ^ set(cand["sel_bz"]))
                if sym_diff >= 2:
                    chosen.append(cand)
                    break
        return chosen


# ---------------------------------------------------------------------------
# 5. Audit Comparator & Shared-Template Schedule Container
# ---------------------------------------------------------------------------

def _extract_audit_distance(audit):
    for k in ("d", "distance", "d_est", "min_weight", "circuit_distance"):
        v = audit.get(k)
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                pass
    return None


def _extract_audit_eps(audit):
    for k in ("eps", "ler", "p_log", "error_rate"):
        v = audit.get(k)
        if v is not None:
            try:
                fv = float(v)
                if fv > 0.0:
                    return fv
            except (TypeError, ValueError):
                pass
    return None


def checks_per_layer(layers):
    """Number of checks each layer measures."""
    return [len(xr) + len(zr) for _, xr, zr in layers]


def is_starved(layers):
    """True if any layer measures far fewer checks than the fuller of the two base layers."""
    counts = checks_per_layer(layers)
    return not counts or min(counts) < STARVED_RATIO * max(counts[:2])


def is_better_audit(cand_audit, cand_layers, best_audit, best_layers):
    """Trade-off-aware comparison prioritizing validity, L<=8, full layers, DEM cost, and (L, tpl)."""
    if best_audit is None:
        return True
    c_in_range = 1 <= len(cand_layers) <= 8
    b_in_range = 1 <= len(best_layers) <= 8
    if c_in_range != b_in_range:
        return c_in_range
    c_val = bool(cand_audit.get("valid", False))
    b_val = bool(best_audit.get("valid", False))
    if c_val != b_val:
        return c_val
    c_starved, b_starved = is_starved(cand_layers), is_starved(best_layers)
    if c_starved != b_starved:
        return b_starved

    c_tpl = float(cand_audit.get("ticks_per_layer", 99.0))
    b_tpl = float(best_audit.get("ticks_per_layer", 99.0))
    c_l = float(len(cand_layers))
    b_l = float(len(best_layers))
    c_dem = float(cand_audit.get("dem_cost", 1e9))
    b_dem = float(best_audit.get("dem_cost", 1e9))

    c_d = _extract_audit_distance(cand_audit)
    b_d = _extract_audit_distance(best_audit)
    c_eps = _extract_audit_eps(cand_audit)
    b_eps = _extract_audit_eps(best_audit)

    # If exact distance (and optionally eps) are reported, mirror the true score closely
    if c_d is not None and b_d is not None:
        c_sc = 1.5 * c_d - 0.5 * c_l - 0.5 * c_tpl
        b_sc = 1.5 * b_d - 0.5 * b_l - 0.5 * b_tpl
        if c_eps is not None and b_eps is not None:
            c_sc += -10.0 * math.log10(max(c_eps, 1e-12))
            b_sc += -10.0 * math.log10(max(b_eps, 1e-12))
        if abs(c_sc - b_sc) > 1e-6:
            return c_sc > b_sc
        return c_dem < b_dem - 1e-9

    # Same geometry -> strictly prefer lower DEM cost
    if abs(c_tpl - b_tpl) < 1e-6 and abs(c_l - b_l) < 1e-6:
        return c_dem < b_dem - 1e-9

    c_geom = 0.5 * c_l + 0.5 * c_tpl
    b_geom = 0.5 * b_l + 0.5 * b_tpl

    # Strict dominance checks
    if c_geom <= b_geom + 1e-6 and c_dem <= b_dem + 1e-9:
        return (c_geom < b_geom - 1e-6) or (c_dem < b_dem - 1e-9)
    if c_geom >= b_geom - 1e-6 and c_dem >= b_dem - 1e-9:
        return False

    # Trade-off between geometry and DEM cost: robust log-proxy protects distance/eps
    if c_dem > 0.0 and b_dem > 0.0:
        c_proxy = -6.0 * math.log10(max(c_dem, 1e-12)) - c_geom
        b_proxy = -6.0 * math.log10(max(b_dem, 1e-12)) - b_geom
        return c_proxy > b_proxy + 1e-9
    return (-c_dem - c_geom) > (-b_dem - b_geom) + 1e-9


class CompiledSchedule:
    """Schedule represented via shared layer templates + an ordered template index sequence."""

    def __init__(self, templates, seq):
        self.templates = templates  # list of dicts with layer, refinable, x_in, z_in, ...
        self.seq = list(seq)        # list of template indices (e.g. [0, 1] or [0, 1, 2, 1])

    def layers(self):
        return [self.templates[idx]["layer"] for idx in self.seq]

    def clone(self):
        return CompiledSchedule([dict(t) for t in self.templates], list(self.seq))

    def all_kept_masks(self):
        used_t = set(self.seq)
        xm, zm = [], []
        for idx in used_t:
            t = self.templates[idx]
            xm.extend(GF2Space.to_mask(s) for s in t.get("kept_x", []))
            zm.extend(GF2Space.to_mask(s) for s in t.get("kept_z", []))
        return xm, zm


# ---------------------------------------------------------------------------
# 6. Staged Schedule Builder (Cleanroom-Preserving + Surgical Rescue + Repair)
# ---------------------------------------------------------------------------

def solve_rescue_layer(
    code, alive_edges, x_supports, z_supports, D, near_qubits,
    must_x_idx=None, must_z_idx=None, allow_adaptive_depth=False,
    edge_tick_weights=None, forbid_sets=None, w_cx=100, det_time=RESCUE_CAP,
    seed=42, workers=2, budget=None,
):
    """First two steps of solve_layer_robust only: exact, then droppable near the defects.

    Returns an empty layer if neither step works or the result keeps too few checks. The later steps
    of solve_layer_robust cost up to four more solves and usually return a nearly empty layer anyway.
    """
    common = dict(
        D=D, edge_tick_weights=edge_tick_weights, forbid_sets=forbid_sets,
        w_cx=w_cx, det_time=det_time, seed=seed, workers=workers, budget=budget,
    )
    sol = solve_contraction_layer(code.num_qubits, alive_edges, x_supports, z_supports, **common)
    if sol is None:
        near = set(near_qubits)
        must_x, must_z = set(must_x_idx or ()), set(must_z_idx or ())
        sol = solve_contraction_layer(
            code.num_qubits, alive_edges, x_supports, z_supports,
            x_droppable=[i for i, s in enumerate(x_supports) if set(s) & near],
            z_droppable=[j for j, s in enumerate(z_supports) if set(s) & near],
            x_weights=[200000 if i in must_x else 20000 for i in range(len(x_supports))],
            z_weights=[200000 if j in must_z else 20000 for j in range(len(z_supports))],
            **common,
        )
    if sol is None or len(sol[3]) + len(sol[4]) < MIN_KEEP * (len(x_supports) + len(z_supports)):
        return [], [], [], [], []
    return sol


class ScheduleBuilder:
    """Compiles a commuting gauge plan into candidate CompiledSchedules."""

    def __init__(self, ctx):
        self.ctx = ctx

    @staticmethod
    def _filter_essential(drop_indices, arr, is_x, base_xm, base_zm, sx_masks, sz_masks):
        xm_cur = list(base_xm)
        zm_cur = list(base_zm)
        d_cur = GF2Space.deficit(xm_cur, zm_cur, sx_masks) + GF2Space.deficit(zm_cur, xm_cur, sz_masks)
        ess = []
        for idx in drop_indices:
            m = GF2Space.to_mask(arr[idx])
            if is_x:
                xm_try = xm_cur + [m]
                d_new = GF2Space.deficit(xm_try, zm_cur, sx_masks) + GF2Space.deficit(zm_cur, xm_try, sz_masks)
            else:
                zm_try = zm_cur + [m]
                d_new = GF2Space.deficit(xm_cur, zm_try, sx_masks) + GF2Space.deficit(zm_try, xm_cur, sz_masks)
            if d_new < d_cur:
                ess.append(idx)
                d_cur = d_new
                if is_x:
                    xm_cur.append(m)
                else:
                    zm_cur.append(m)
        return ess, xm_cur, zm_cur

    def _assign_base_layers(self, plan, inject_super=True):
        """Keep all intact checks in base_partition; place broken & optional connected super-stabs."""
        ctx = self.ctx
        x0, z0, x1, z1 = [], [], [], []
        x0_intact, z0_intact, x1_intact, z1_intact = [], [], [], []

        for s, l in ctx.ix:
            if l == 0:
                x0.append(s)
                x0_intact.append(True)
            else:
                x1.append(s)
                x1_intact.append(True)
        for s, l in ctx.iz:
            if l == 0:
                z0.append(s)
                z0_intact.append(True)
            else:
                z1.append(s)
                z1_intact.append(True)

        # Track per-qubit layer load so broken checks only flip layer if base layer is overloaded
        q_load = [collections.Counter(), collections.Counter()]
        for s in x0 + z0:
            for q in s:
                q_load[0][q] += 1
        for s in x1 + z1:
            for q in s:
                q_load[1][q] += 1

        def place_broken(supp, base_l, is_x):
            # Prefer base_l unless base_l causes qubit load > degree while 1-base_l has slack
            ov_base = sum(1 for q in supp if q_load[base_l][q] >= len(ctx.adj[q]))
            ov_alt = sum(1 for q in supp if q_load[1 - base_l][q] >= len(ctx.adj[q]))
            chosen_l = (1 - base_l) if (ov_base > 0 and ov_alt < ov_base) else base_l
            for q in supp:
                q_load[chosen_l][q] += 1
            if is_x:
                if chosen_l == 0:
                    x0.append(supp); x0_intact.append(False)
                else:
                    x1.append(supp); x1_intact.append(False)
            else:
                if chosen_l == 0:
                    z0.append(supp); z0_intact.append(False)
                else:
                    z1.append(supp); z1_intact.append(False)

        for i in list(ctx.iso_x) + list(plan["sel_bx"]):
            if ctx.bx_conn[i]:
                s, l, _ = ctx.bx[i]
                place_broken(s, l, True)
        for j in list(ctx.iso_z) + list(plan["sel_bz"]):
            if ctx.bz_conn[j]:
                s, l, _ = ctx.bz[j]
                place_broken(s, l, False)

        # Direct super-stabilizer injection: put connected weight<=8 missing stabs into vacant slots!
        injected_count = 0
        if inject_super:
            for s in plan.get("miss_x", []):
                if len(s) <= 8 and is_connected_subset(s, ctx.adj):
                    l0_load = sum(q_load[0][q] for q in s)
                    l1_load = sum(q_load[1][q] for q in s)
                    cl = 0 if l0_load <= l1_load else 1
                    for q in s:
                        q_load[cl][q] += 1
                    if cl == 0:
                        x0.append(s); x0_intact.append(False)
                    else:
                        x1.append(s); x1_intact.append(False)
                    injected_count += 1
            for s in plan.get("miss_z", []):
                if len(s) <= 8 and is_connected_subset(s, ctx.adj):
                    l0_load = sum(q_load[0][q] for q in s)
                    l1_load = sum(q_load[1][q] for q in s)
                    cl = 0 if l0_load <= l1_load else 1
                    for q in s:
                        q_load[cl][q] += 1
                    if cl == 0:
                        z0.append(s); z0_intact.append(False)
                    else:
                        z1.append(s); z1_intact.append(False)
                    injected_count += 1

        return x0, z0, x1, z1, x0_intact, z0_intact, x1_intact, z1_intact, injected_count

    def build_candidates(self, plan, seed_off=0):
        """Return list of candidate CompiledSchedules for this plan (evaluated by caller)."""
        ctx = self.ctx
        D = ctx.D
        x0, z0, x1, z1, x0_int, z0_int, x1_int, z1_int, _ = self._assign_base_layers(
            plan, inject_super=True
        )

        sync_w0 = ctx.sync_weights(D, 0, seed_off)
        sync_w1 = ctx.sync_weights(D, 1, seed_off)
        per_solve = BASE_SOLVE_CAP

        s0 = solve_layer_robust(
            ctx.code, ctx.ac, x0, z0, D=D, near_qubits=ctx.near_q,
            allow_adaptive_depth=False, edge_tick_weights=sync_w0,
            w_cx=W_CX, det_time=per_solve, seed=ctx.seed + seed_off,
            workers=2, budget=ctx.budget,
        )
        s1 = solve_layer_robust(
            ctx.code, ctx.ac, x1, z1, D=D, near_qubits=ctx.near_q,
            allow_adaptive_depth=False, edge_tick_weights=sync_w1,
            w_cx=W_CX, det_time=per_solve, seed=ctx.seed + seed_off + 11,
            workers=2, budget=ctx.budget,
        )

        def get_kept(x_in, z_in, sol):
            return [x_in[i] for i in sol[3]], [z_in[j] for j in sol[4]]

        def eval_missing(cur_kx, cur_kz):
            mz = missing_commuting_stabilizers(ctx.num_qubits, cur_kz, cur_kx, ctx.sz_eff)
            mx = missing_commuting_stabilizers(ctx.num_qubits, cur_kx, cur_kz, ctx.sx_eff)
            return mz, mx

        kx0, kz0 = get_kept(x0, z0, s0)
        kx1, kz1 = get_kept(x1, z1, s1)
        miss_z, miss_x = eval_missing(kx0 + kx1, kz0 + kz1)

        # Guard against CP-SAT Stage-2/3 timeout collapse (dropping an abnormal fraction of checks)
        s0_ratio = (len(s0[3]) + len(s0[4])) / max(1, len(x0) + len(z0))
        s1_ratio = (len(s1[3]) + len(s1[4])) / max(1, len(x1) + len(z1))
        if (
            (len(miss_z) + len(miss_x) >= 6 or s0_ratio < 0.80 or s1_ratio < 0.80)
            and ctx.budget.remaining >= 0.70
        ):
            retry_det = min(0.75, max(0.60, ctx.budget.remaining * 0.6))
            rs0, rs1 = s0, s1
            if s0_ratio < 0.85 and ctx.budget.remaining >= 0.45:
                cand_s0 = solve_layer_robust(
                    ctx.code, ctx.ac, x0, z0, D=D, near_qubits=ctx.near_q,
                    allow_adaptive_depth=False, edge_tick_weights=None,
                    w_cx=W_CX, det_time=retry_det, seed=ctx.seed + seed_off + 101,
                    workers=2, budget=ctx.budget,
                )
                if (len(cand_s0[3]) + len(cand_s0[4])) > (len(rs0[3]) + len(rs0[4])):
                    rs0 = cand_s0
            if s1_ratio < 0.85 and ctx.budget.remaining >= 0.45:
                cand_s1 = solve_layer_robust(
                    ctx.code, ctx.ac, x1, z1, D=D, near_qubits=ctx.near_q,
                    allow_adaptive_depth=False, edge_tick_weights=None,
                    w_cx=W_CX, det_time=retry_det, seed=ctx.seed + seed_off + 113,
                    workers=2, budget=ctx.budget,
                )
                if (len(cand_s1[3]) + len(cand_s1[4])) > (len(rs1[3]) + len(rs1[4])):
                    rs1 = cand_s1
            if rs0 is not s0 or rs1 is not s1:
                rkx0, rkz0 = get_kept(x0, z0, rs0)
                rkx1, rkz1 = get_kept(x1, z1, rs1)
                rmz, rmx = eval_missing(rkx0 + rkx1, rkz0 + rkz1)
                if len(rmz) + len(rmx) < len(miss_z) + len(miss_x):
                    s0, s1 = rs0, rs1
                    kx0, kz0, kx1, kz1 = rkx0, rkz0, rkx1, rkz1
                    miss_z, miss_x = rmz, rmx

        # -------------------------------------------------------------------
        # Stage 2: Surgical L=2 Cross-Layer Swap Rescue (NO intact shedding!)
        # -------------------------------------------------------------------
        if (miss_z or miss_x) and ctx.budget.remaining > 0.65:
            drop_x0_idx = [i for i in range(len(x0)) if i not in set(s0[3]) and is_connected_subset(x0[i], ctx.adj)]
            drop_z0_idx = [j for j in range(len(z0)) if j not in set(s0[4]) and is_connected_subset(z0[j], ctx.adj)]
            drop_x1_idx = [i for i in range(len(x1)) if i not in set(s1[3]) and is_connected_subset(x1[i], ctx.adj)]
            drop_z1_idx = [j for j in range(len(z1)) if j not in set(s1[4]) and is_connected_subset(z1[j], ctx.adj)]

            if drop_x0_idx or drop_z0_idx or drop_x1_idx or drop_z1_idx:
                cur_xm = [GF2Space.to_mask(s) for s in (kx0 + kx1)]
                cur_zm = [GF2Space.to_mask(s) for s in (kz0 + kz1)]
                ex0, cur_xm, cur_zm = self._filter_essential(
                    drop_x0_idx, x0, True, cur_xm, cur_zm, ctx.sx_eff_masks, ctx.sz_eff_masks
                )
                ez0, cur_xm, cur_zm = self._filter_essential(
                    drop_z0_idx, z0, False, cur_xm, cur_zm, ctx.sx_eff_masks, ctx.sz_eff_masks
                )
                ex1, cur_xm, cur_zm = self._filter_essential(
                    drop_x1_idx, x1, True, cur_xm, cur_zm, ctx.sx_eff_masks, ctx.sz_eff_masks
                )
                ez1, cur_xm, cur_zm = self._filter_essential(
                    drop_z1_idx, z1, False, cur_xm, cur_zm, ctx.sx_eff_masks, ctx.sz_eff_masks
                )

                nx0, nz0, nx0_i, nz0_i, ns0 = x0, z0, x0_int, z0_int, s0
                nx1, nz1, nx1_i, nz1_i, ns1 = x1, z1, x1_int, z1_int, s1
                must_x0_r, must_z0_r, must_x1_r, must_z1_r = set(), set(), set(), set()

                if ex1 or ez1:
                    move_x = [x1[i] for i in ex1]
                    move_z = [z1[j] for j in ez1]
                    hot0 = {q for s in (move_x + move_z) for q in s}
                    rx0 = move_x + [x0[i] for i in s0[3]]
                    rz0 = move_z + [z0[j] for j in s0[4]]
                    rx0_i = [x1_int[i] for i in ex1] + [x0_int[i] for i in s0[3]]
                    rz0_i = [z1_int[j] for j in ez1] + [z0_int[j] for j in s0[4]]
                    rm_x0 = set(range(len(move_x)))
                    rm_z0 = set(range(len(move_z)))
                    ns0 = solve_rescue_layer(
                        ctx.code, ctx.ac, rx0, rz0, D=D, near_qubits=ctx.near_q | hot0,
                        must_x_idx=rm_x0 or None, must_z_idx=rm_z0 or None,
                        allow_adaptive_depth=False, edge_tick_weights=sync_w0,
                        w_cx=W_CX, det_time=RESCUE_CAP,
                        seed=ctx.seed + seed_off + 23, workers=2, budget=ctx.budget,
                    )
                    nx0, nz0, nx0_i, nz0_i = rx0, rz0, rx0_i, rz0_i
                    must_x0_r, must_z0_r = rm_x0, rm_z0

                if (ex0 or ez0) and ctx.budget.remaining > 0.35:
                    move_x = [x0[i] for i in ex0]
                    move_z = [z0[j] for j in ez0]
                    hot1 = {q for s in (move_x + move_z) for q in s}
                    rx1 = move_x + [x1[i] for i in s1[3]]
                    rz1 = move_z + [z1[j] for j in s1[4]]
                    rx1_i = [x0_int[i] for i in ex0] + [x1_int[i] for i in s1[3]]
                    rz1_i = [z0_int[j] for j in ez0] + [z1_int[j] for j in s1[4]]
                    rm_x1 = set(range(len(move_x)))
                    rm_z1 = set(range(len(move_z)))
                    ns1 = solve_rescue_layer(
                        ctx.code, ctx.ac, rx1, rz1, D=D, near_qubits=ctx.near_q | hot1,
                        must_x_idx=rm_x1 or None, must_z_idx=rm_z1 or None,
                        allow_adaptive_depth=False, edge_tick_weights=sync_w1,
                        w_cx=W_CX, det_time=RESCUE_CAP,
                        seed=ctx.seed + seed_off + 29, workers=2, budget=ctx.budget,
                    )
                    nx1, nz1, nx1_i, nz1_i = rx1, rz1, rx1_i, rz1_i
                    must_x1_r, must_z1_r = rm_x1, rm_z1

                nkx0, nkz0 = get_kept(nx0, nz0, ns0)
                nkx1, nkz1 = get_kept(nx1, nz1, ns1)
                nmz, nmx = eval_missing(nkx0 + nkx1, nkz0 + nkz1)
                old_intact = (
                    sum(1 for i in s0[3] if x0_int[i]) + sum(1 for j in s0[4] if z0_int[j])
                    + sum(1 for i in s1[3] if x1_int[i]) + sum(1 for j in s1[4] if z1_int[j])
                )
                new_intact = (
                    sum(1 for i in ns0[3] if nx0_i[i]) + sum(1 for j in ns0[4] if nz0_i[j])
                    + sum(1 for i in ns1[3] if nx1_i[i]) + sum(1 for j in ns1[4] if nz1_i[j])
                )
                if len(nmz) + len(nmx) < len(miss_z) + len(miss_x) and new_intact >= old_intact - 1:
                    s0, s1 = ns0, ns1
                    x0, z0, x1, z1 = nx0, nz0, nx1, nz1
                    x0_int, z0_int, x1_int, z1_int = nx0_i, nz0_i, nx1_i, nz1_i
                    kx0, kz0, kx1, kz1 = nkx0, nkz0, nkx1, nkz1
                    miss_z, miss_x = nmz, nmx
                    base_must_x0, base_must_z0 = must_x0_r, must_z0_r
                    base_must_x1, base_must_z1 = must_x1_r, must_z1_r
                else:
                    base_must_x0, base_must_z0, base_must_x1, base_must_z1 = set(), set(), set(), set()
            else:
                base_must_x0, base_must_z0, base_must_x1, base_must_z1 = set(), set(), set(), set()
        else:
            base_must_x0, base_must_z0, base_must_x1, base_must_z1 = set(), set(), set(), set()

        t0 = {
            "layer": s0[:3], "refinable": True,
            "x_in": x0, "z_in": z0,
            "must_x": base_must_x0, "must_z": base_must_z0,
            "kept_x": kx0, "kept_z": kz0,
            "sync_idx": 0, "D": D,
        }
        t1 = {
            "layer": s1[:3], "refinable": True,
            "x_in": x1, "z_in": z1,
            "must_x": base_must_x1, "must_z": base_must_z1,
            "kept_x": kx1, "kept_z": kz1,
            "sync_idx": 1, "D": D,
        }

        # Clean L=2 complete!
        if not miss_z and not miss_x:
            return [CompiledSchedule([t0, t1], [0, 1])]

        candidates = []

        # Compute quotient-reduced missing stabilizers right away
        red_z = (
            GF2Space.min_weight_missing(
                ctx.num_qubits, kz0 + kz1, kx0 + kx1, ctx.sz_eff, ctx.sz_eff_masks, ctx.extra_z_pool, ctx.adj
            )
            if miss_z
            else []
        )
        red_x = (
            GF2Space.min_weight_missing(
                ctx.num_qubits, kx0 + kx1, kz0 + kz1, ctx.sx_eff, ctx.sx_eff_masks, ctx.extra_x_pool, ctx.adj
            )
            if miss_x
            else []
        )

        # -------------------------------------------------------------------
        # Stage 3: Single-Layer D+1 L=2 Option (if all missing are connected <= 12)
        # -------------------------------------------------------------------
        all_red = red_x + red_z
        if (
            all_red
            and len(all_red) <= 3
            and all(len(s) <= 12 and is_connected_subset(s, ctx.adj) for s in all_red)
            and ctx.budget.remaining > 0.65
        ):
            rep_q = {q for s in all_red for q in s}
            ov0 = sum(1 for s in (kx0 + kz0) if set(s) & rep_q)
            ov1 = sum(1 for s in (kx1 + kz1) if set(s) & rep_q)
            target_l = 0 if ov0 <= ov1 else 1
            if target_l == 0:
                tx_in = list(red_x) + [s for s in kx0 if s not in red_x]
                tz_in = list(red_z) + [s for s in kz0 if s not in red_z]
            else:
                tx_in = list(red_x) + [s for s in kx1 if s not in red_x]
                tz_in = list(red_z) + [s for s in kz1 if s not in red_z]
            sw_d1 = ctx.sync_weights(D + 1, target_l, seed_off + 31)
            sd1 = solve_rescue_layer(
                ctx.code, ctx.ac, tx_in, tz_in, D=D + 1, near_qubits=ctx.near_q | rep_q,
                must_x_idx=set(range(len(red_x))) or None,
                must_z_idx=set(range(len(red_z))) or None,
                allow_adaptive_depth=False, edge_tick_weights=sw_d1,
                w_cx=W_CX, det_time=RESCUE_CAP,
                seed=ctx.seed + seed_off + 31, workers=2, budget=ctx.budget,
            )
            kd1_x, kd1_z = get_kept(tx_in, tz_in, sd1)
            other_kx = kx1 if target_l == 0 else kx0
            other_kz = kz1 if target_l == 0 else kz0
            mz_d1, mx_d1 = eval_missing(other_kx + kd1_x, other_kz + kd1_z)
            if not mz_d1 and not mx_d1:
                td1 = {
                    "layer": sd1[:3], "refinable": True,
                    "x_in": tx_in, "z_in": tz_in,
                    "must_x": set(range(len(red_x))),
                    "must_z": set(range(len(red_z))),
                    "kept_x": kd1_x, "kept_z": kd1_z,
                    "sync_idx": target_l, "D": D + 1,
                }
                if target_l == 0:
                    candidates.append(CompiledSchedule([td1, dict(t1)], [0, 1]))
                else:
                    candidates.append(CompiledSchedule([dict(t0), td1], [0, 1]))

        # -------------------------------------------------------------------
        # Stage 4: Essential Drop Recovery + Direct/KMB-Steiner Repair Layers
        # -------------------------------------------------------------------
        templates = [dict(t0), dict(t1)]
        seq = [0, 1]
        cur_kx = list(kx0) + list(kx1)
        cur_kz = list(kz0) + list(kz1)
        rem_z, rem_x = list(red_z), list(red_x)
        last_bulk_idx = 1  # track which bulk partition was overlayed on extra layer

        # 4A. Single co-scheduled dropped-check recovery layer if essential drops exist
        drop_x0_idx = [i for i in range(len(x0)) if i not in set(s0[3]) and is_connected_subset(x0[i], ctx.adj)]
        drop_z0_idx = [j for j in range(len(z0)) if j not in set(s0[4]) and is_connected_subset(z0[j], ctx.adj)]
        drop_x1_idx = [i for i in range(len(x1)) if i not in set(s1[3]) and is_connected_subset(x1[i], ctx.adj)]
        drop_z1_idx = [j for j in range(len(z1)) if j not in set(s1[4]) and is_connected_subset(z1[j], ctx.adj)]

        if (drop_x0_idx or drop_z0_idx or drop_x1_idx or drop_z1_idx) and ctx.budget.remaining > 0.45:
            cur_xm = [GF2Space.to_mask(s) for s in cur_kx]
            cur_zm = [GF2Space.to_mask(s) for s in cur_kz]
            ex0, cur_xm, cur_zm = self._filter_essential(
                drop_x0_idx, x0, True, cur_xm, cur_zm, ctx.sx_eff_masks, ctx.sz_eff_masks
            )
            ez0, cur_xm, cur_zm = self._filter_essential(
                drop_z0_idx, z0, False, cur_xm, cur_zm, ctx.sx_eff_masks, ctx.sz_eff_masks
            )
            ex1, cur_xm, cur_zm = self._filter_essential(
                drop_x1_idx, x1, True, cur_xm, cur_zm, ctx.sx_eff_masks, ctx.sz_eff_masks
            )
            ez1, cur_xm, cur_zm = self._filter_essential(
                drop_z1_idx, z1, False, cur_xm, cur_zm, ctx.sx_eff_masks, ctx.sz_eff_masks
            )
            comb_x = [x0[i] for i in ex0] + [x1[i] for i in ex1]
            comb_z = [z0[j] for j in ez0] + [z1[j] for j in ez1]

            if comb_x or comb_z:
                drop_q = {q for s in (comb_x + comb_z) for q in s}
                ov0 = sum(1 for s in (kx0 + kz0) if set(s) & drop_q)
                ov1 = sum(1 for s in (kx1 + kz1) if set(s) & drop_q)
                if ov0 <= ov1:
                    bx_in, bz_in, b_idx = kx0, kz0, 0
                else:
                    bx_in, bz_in, b_idx = kx1, kz1, 1

                x2_in = comb_x + [s for s in bx_in if s not in comb_x]
                z2_in = comb_z + [s for s in bz_in if s not in comb_z]
                d_used = D
                s2 = solve_rescue_layer(
                    ctx.code, ctx.ac, x2_in, z2_in, D=D, near_qubits=ctx.near_q | drop_q,
                    must_x_idx=set(range(len(comb_x))) or None,
                    must_z_idx=set(range(len(comb_z))) or None,
                    allow_adaptive_depth=False,
                    edge_tick_weights=ctx.sync_weights(D, b_idx, seed_off + 37),
                    w_cx=W_CX, det_time=RESCUE_CAP,
                    seed=ctx.seed + seed_off + 37, workers=2, budget=ctx.budget,
                )
                kx2, kz2 = get_kept(x2_in, z2_in, s2)
                mz2, mx2 = eval_missing(cur_kx + kx2, cur_kz + kz2)

                # If D=3 still missed an essential drop, try D+1 before Steiner
                if (mz2 or mx2) and ctx.budget.remaining > 0.45:
                    s2_d1 = solve_rescue_layer(
                        ctx.code, ctx.ac, x2_in, z2_in, D=D + 1, near_qubits=ctx.near_q | drop_q,
                        must_x_idx=set(range(len(comb_x))) or None,
                        must_z_idx=set(range(len(comb_z))) or None,
                        allow_adaptive_depth=False,
                        edge_tick_weights=ctx.sync_weights(D + 1, b_idx, seed_off + 39),
                        w_cx=W_CX, det_time=RESCUE_CAP,
                        seed=ctx.seed + seed_off + 39, workers=2, budget=ctx.budget,
                    )
                    kx2_d1, kz2_d1 = get_kept(x2_in, z2_in, s2_d1)
                    mz2_d1, mx2_d1 = eval_missing(cur_kx + kx2_d1, cur_kz + kz2_d1)
                    if len(mz2_d1) + len(mx2_d1) < len(mz2) + len(mx2):
                        s2, kx2, kz2, mz2, mx2, d_used = s2_d1, kx2_d1, kz2_d1, mz2_d1, mx2_d1, D + 1

                if (kx2 or kz2) and len(mz2) + len(mx2) < len(rem_z) + len(rem_x):
                    templates.append({
                        "layer": s2[:3], "refinable": True,
                        "x_in": x2_in, "z_in": z2_in,
                        "must_x": set(range(len(comb_x))),
                        "must_z": set(range(len(comb_z))),
                        "kept_x": kx2, "kept_z": kz2,
                        "sync_idx": b_idx, "D": d_used,
                    })
                    seq.append(len(templates) - 1)
                    cur_kx.extend(kx2)
                    cur_kz.extend(kz2)
                    last_bulk_idx = b_idx
                    rem_z = (
                        GF2Space.min_weight_missing(
                            ctx.num_qubits, cur_kz, cur_kx, ctx.sz_eff, ctx.sz_eff_masks, ctx.extra_z_pool, ctx.adj
                        )
                        if mz2
                        else []
                    )
                    rem_x = (
                        GF2Space.min_weight_missing(
                            ctx.num_qubits, cur_kx, cur_kz, ctx.sx_eff, ctx.sx_eff_masks, ctx.extra_x_pool, ctx.adj
                        )
                        if mx2
                        else []
                    )

        # 4B. Direct Contraction Repair at D or D+1 for connected low-weight missing stabs
        if (rem_z or rem_x) and ctx.budget.remaining > 0.40:
            all_rem = rem_x + rem_z
            if all(len(s) <= 12 and is_connected_subset(s, ctx.adj) for s in all_rem):
                rep_q = {q for s in all_rem for q in s}
                ov0 = sum(1 for s in (kx0 + kz0) if set(s) & rep_q)
                ov1 = sum(1 for s in (kx1 + kz1) if set(s) & rep_q)
                if ov0 <= ov1:
                    bx_in, bz_in, b_idx = kx0, kz0, 0
                else:
                    bx_in, bz_in, b_idx = kx1, kz1, 1
                rx_in = list(rem_x) + [s for s in bx_in if not (set(s) & rep_q)]
                rz_in = list(rem_z) + [s for s in bz_in if not (set(s) & rep_q)]

                d_trials = [D, D + 1] if max(len(s) for s in all_rem) <= 8 else [D + 1]
                for idx_t, d_try in enumerate(d_trials):
                    if ctx.budget.remaining < 0.25:
                        break
                    sr = solve_rescue_layer(
                        ctx.code, ctx.ac, rx_in, rz_in, D=d_try, near_qubits=ctx.near_q | rep_q,
                        must_x_idx=set(range(len(rem_x))) or None,
                        must_z_idx=set(range(len(rem_z))) or None,
                        allow_adaptive_depth=False,
                        edge_tick_weights=ctx.sync_weights(d_try, b_idx, seed_off + 51 + idx_t),
                        w_cx=W_CX, det_time=RESCUE_CAP,
                        seed=ctx.seed + seed_off + 51 + idx_t, workers=2, budget=ctx.budget,
                    )
                    krx, krz = get_kept(rx_in, rz_in, sr)
                    mz_r, mx_r = eval_missing(cur_kx + krx, cur_kz + krz)
                    if not mz_r and not mx_r:
                        templates.append({
                            "layer": sr[:3], "refinable": True,
                            "x_in": rx_in, "z_in": rz_in,
                            "must_x": set(range(len(rem_x))),
                            "must_z": set(range(len(rem_z))),
                            "kept_x": krx, "kept_z": krz,
                            "sync_idx": b_idx, "D": d_try,
                        })
                        seq.append(len(templates) - 1)
                        cur_kx.extend(krx)
                        cur_kz.extend(krz)
                        last_bulk_idx = b_idx
                        rem_z, rem_x = [], []
                        break

        # 4C. KMB + Optimal-Root Broadcast-Depth Steiner Repair + Highest-Coverage Bulk Overlay
        repair = [(s, "Z") for s in rem_z] + [(s, "X") for s in rem_x]
        if repair:
            st_layers = SteinerRepairEngine.pack_layers(repair, ctx.adj, ctx.ac_set, D)
            for idx_st, stl in enumerate(st_layers):
                used_q = (
                    set(stl[1])
                    | set(stl[2])
                    | {q for tk in stl[0] for a, b in tk for q in (a, b)}
                )
                cov0 = sum(1 for s in (kx0 + kz0) if not (set(s) & used_q))
                cov1 = sum(1 for s in (kx1 + kz1) if not (set(s) & used_q))
                if len(st_layers) == 1:
                    b_idx = 0 if cov0 >= cov1 else 1
                else:
                    b_idx = idx_st % 2
                bx_in, bz_in = (kx0, kz0) if b_idx == 0 else (kx1, kz1)
                fl = SteinerRepairEngine.overlay_bulk(
                    ctx, stl, bx_in, bz_in,
                    ctx.sync_weights(D, b_idx, seed_off + 60 + idx_st),
                    seed_off + 60 + idx_st,
                    min(0.38, per_solve),
                )
                templates.append({
                    "layer": fl, "refinable": False,
                    "kept_x": [s for s, p in repair if p == "X"] if idx_st == 0 else [],
                    "kept_z": [s for s, p in repair if p == "Z"] if idx_st == 0 else [],
                })
                seq.append(len(templates) - 1)
                last_bulk_idx = b_idx

        # -------------------------------------------------------------------
        # Stage 5: Emit L=3 and Balanced L=4 Cadence Twins when len(seq) == 3
        # -------------------------------------------------------------------
        sched_main = CompiledSchedule(templates, seq)
        candidates.append(sched_main)

        if len(seq) == 3:
            # Build balanced 4-layer twin keeping 2-layer bulk cadence for both halves!
            if last_bulk_idx == 0:
                bal_seq = [seq[0], seq[1], seq[2], 1]
            else:
                bal_seq = [seq[0], seq[1], 0, seq[2]]
            candidates.append(CompiledSchedule([dict(t) for t in templates], bal_seq))
        elif len(seq) > 4 and ctx.budget.remaining >= 0.45:
            # Fallback: per-layer 2-pass dropped-check recovery + library Steiner packing
            # Prevents heavy-defect spillover to L>=5 when separate layer-0/layer-1 recovery stays L<=4.
            fb_templates = [dict(t0), dict(t1)]
            fb_seq = [0, 1]
            fb_kx = list(kx0) + list(kx1)
            fb_kz = list(kz0) + list(kz1)
            d_x0 = [x0[i] for i in range(len(x0)) if i not in set(s0[3])]
            d_z0 = [z0[j] for j in range(len(z0)) if j not in set(s0[4])]
            d_x1 = [x1[i] for i in range(len(x1)) if i not in set(s1[3])]
            d_z1 = [z1[j] for j in range(len(z1)) if j not in set(s1[4])]
            fb_mz, fb_mx = eval_missing(fb_kx, fb_kz)
            if d_x0 or d_z0 or d_x1 or d_z1:
                near_b = ctx.near_q | {q for s in (d_x0 + d_z0 + d_x1 + d_z1) for q in s}
                if (d_x0 or d_z0) and ctx.budget.remaining >= 0.25:
                    x0b_in, z0b_in = d_x0 + kx0, d_z0 + kz0
                    s0b = solve_rescue_layer(
                        ctx.code, ctx.ac, x0b_in, z0b_in, D=D, near_qubits=near_b,
                        must_x_idx=set(range(len(d_x0))) or None,
                        must_z_idx=set(range(len(d_z0))) or None,
                        allow_adaptive_depth=False, edge_tick_weights=sync_w0,
                        w_cx=W_CX, det_time=min(0.45, ctx.budget.remaining * 0.5),
                        seed=ctx.seed + seed_off + 127, workers=2, budget=ctx.budget,
                    )
                    kx0b, kz0b = get_kept(x0b_in, z0b_in, s0b)
                    still_x0 = [d_x0[i] for i in range(len(d_x0)) if i not in set(s0b[3])]
                    still_z0 = [d_z0[j] for j in range(len(d_z0)) if j not in set(s0b[4])]
                else:
                    s0b, kx0b, kz0b, still_x0, still_z0 = s0, kx0, kz0, [], []
                if (d_x1 or d_z1 or still_x0 or still_z0) and ctx.budget.remaining >= 0.25:
                    x1b_in, z1b_in = d_x1 + still_x0 + kx1, d_z1 + still_z0 + kz1
                    s1b = solve_rescue_layer(
                        ctx.code, ctx.ac, x1b_in, z1b_in, D=D, near_qubits=near_b,
                        must_x_idx=set(range(len(d_x1) + len(still_x0))) or None,
                        must_z_idx=set(range(len(d_z1) + len(still_z0))) or None,
                        allow_adaptive_depth=False, edge_tick_weights=sync_w1,
                        w_cx=W_CX, det_time=min(0.45, ctx.budget.remaining * 0.5),
                        seed=ctx.seed + seed_off + 131, workers=2, budget=ctx.budget,
                    )
                    kx1b, kz1b = get_kept(x1b_in, z1b_in, s1b)
                else:
                    s1b, kx1b, kz1b = s1, kx1, kz1
                mz_fb, mx_fb = eval_missing(fb_kx + kx0b + kx1b, fb_kz + kz0b + kz1b)
                both_solved = (kx0b or kz0b) and (kx1b or kz1b)
                if both_solved and len(mz_fb) + len(mx_fb) < len(fb_mz) + len(fb_mx):
                    fb_templates.append({"layer": s0b[:3], "refinable": False, "kept_x": kx0b, "kept_z": kz0b})
                    fb_templates.append({"layer": s1b[:3], "refinable": False, "kept_x": kx1b, "kept_z": kz1b})
                    fb_seq.extend([len(fb_templates) - 2, len(fb_templates) - 1])
                    fb_kx.extend(kx0b + kx1b)
                    fb_kz.extend(kz0b + kz1b)
                    fb_mz, fb_mx = mz_fb, mx_fb
            fb_red_z = (
                GF2Space.min_weight_missing(
                    ctx.num_qubits, fb_kz, fb_kx, ctx.sz_eff, ctx.sz_eff_masks, ctx.extra_z_pool, ctx.adj
                )
                if fb_mz
                else []
            )
            fb_red_x = (
                GF2Space.min_weight_missing(
                    ctx.num_qubits, fb_kx, fb_kz, ctx.sx_eff, ctx.sx_eff_masks, ctx.extra_x_pool, ctx.adj
                )
                if fb_mx
                else []
            )
            fb_repair = [(s, "Z") for s in fb_red_z] + [(s, "X") for s in fb_red_x]
            if fb_repair:
                fb_st = SteinerRepairEngine.pack_layers(fb_repair, ctx.adj, ctx.ac_set, D)
                for idx_st, stl in enumerate(fb_st):
                    b_idx = idx_st % 2
                    bx_in, bz_in = (kx0, kz0) if b_idx == 0 else (kx1, kz1)
                    fl = SteinerRepairEngine.overlay_bulk(
                        ctx, stl, bx_in, bz_in,
                        ctx.sync_weights(D, b_idx, seed_off + 140 + idx_st),
                        seed_off + 140 + idx_st,
                        0.35,
                    )
                    fb_templates.append({
                        "layer": fl, "refinable": False,
                        "kept_x": [s for s, p in fb_repair if p == "X"] if idx_st == 0 else [],
                        "kept_z": [s for s, p in fb_repair if p == "Z"] if idx_st == 0 else [],
                    })
                    fb_seq.append(len(fb_templates) - 1)
            if len(fb_seq) < len(seq):
                candidates.append(CompiledSchedule(fb_templates, fb_seq))

        return candidates


# ---------------------------------------------------------------------------
# 7. Shared-Template Multi-Iteration Targeted DEM Culprit Refiner
# ---------------------------------------------------------------------------

class DemRefiner:
    """Iteratively refines culprit-bearing layer templates using directional penalties & forbids."""

    def __init__(self, ctx):
        self.ctx = ctx

    def refine(self, best_sched, best_audit):
        ctx = self.ctx
        if not best_audit.get("valid", False) or ctx.budget.remaining < 0.55:
            return best_sched, best_audit

        culp = set(best_audit.get("culprit_qubits", set()))
        if not culp:
            audit_c = quick_dem_inspect(
                best_sched.layers(), ctx.code, ctx.dead_qubits,
                use_mr=False, seed=ctx.seed + 701, find_culprits=True,
            )
            if audit_c.get("valid", False):
                culp = set(audit_c.get("culprit_qubits", set()))
                if is_better_audit(audit_c, best_sched.layers(), best_audit, best_sched.layers()):
                    best_audit = audit_c

        if not culp:
            return best_sched, best_audit

        n_tmpl = len(best_sched.templates)
        penalties = [{} for _ in range(n_tmpl)]
        forbids = [[] for _ in range(n_tmpl)]

        cur_sched = best_sched.clone()
        stall_count = 0

        for it in range(1, DEM_MAX_ITERS + 1):
            if ctx.budget.remaining < 0.42:
                break
            if not culp or stall_count >= 2:
                break

            # Score refinable templates by culprit overlap in late ticks
            used_templates = sorted(set(cur_sched.seq))
            heat_list = []
            for t_idx in used_templates:
                tmpl = cur_sched.templates[t_idx]
                if not tmpl.get("refinable", False):
                    continue
                ticks = tmpl["layer"][0]
                n_tk = len(ticks)
                heat = 0
                last_gates = []
                penult_gates = []
                for k, tk in enumerate(ticks):
                    if k == n_tk - 1:
                        w_base = DEM_PENALTY_LAST
                    elif k == n_tk - 2:
                        w_base = DEM_PENALTY_MID
                    else:
                        w_base = DEM_PENALTY_EARLY
                    for u, v in tk:
                        u_in = u in culp
                        v_in = v in culp
                        if u_in or v_in:
                            mult = 1.5 if (u_in and v_in) else 1.0
                            w_add = int(w_base * mult)
                            heat += w_add
                            penalties[t_idx][(k, u, v)] = penalties[t_idx].get((k, u, v), 0) + w_add
                            penalties[t_idx][(k, v, u)] = penalties[t_idx].get((k, v, u), 0) - (w_add // 2)
                            if k == n_tk - 1:
                                last_gates.append((k, u, v))
                            elif k == n_tk - 2:
                                penult_gates.append((k, u, v))
                if heat > 0:
                    heat_list.append((heat, t_idx))
                    if 1 <= len(last_gates) <= 8:
                        forbids[t_idx].append(last_gates)
                    elif stall_count >= 1 and 1 <= len(penult_gates) <= 8:
                        forbids[t_idx].append(penult_gates)

            if not heat_list:
                break

            heat_list.sort(reverse=True)
            chosen_t = [t_idx for _, t_idx in heat_list[:2]]
            rem_iters = max(1.2, DEM_MAX_ITERS - it + 1.2)
            per_step = min(0.45, max(0.18, ctx.budget.remaining / (len(chosen_t) * rem_iters)))

            cand_sched = cur_sched.clone()
            any_changed = False

            # Diversify directional synchronization weights on stall or odd iterations
            seed_shift = 131 * it + (57 if stall_count > 0 else 0)

            for t_idx in chosen_t:
                if ctx.budget.remaining < 0.20:
                    break
                tmpl = cur_sched.templates[t_idx]
                D_t = tmpl["D"]
                sync_w = ctx.sync_weights(D_t, tmpl["sync_idx"], seed_shift)
                for k, v in penalties[t_idx].items():
                    sync_w[k] = sync_w.get(k, 0) + v

                sol = solve_rescue_layer(
                    ctx.code, ctx.ac, tmpl["x_in"], tmpl["z_in"],
                    D=D_t,
                    near_qubits=ctx.near_q | culp,
                    must_x_idx=tmpl["must_x"] or None,
                    must_z_idx=tmpl["must_z"] or None,
                    allow_adaptive_depth=False,
                    edge_tick_weights=sync_w,
                    forbid_sets=forbids[t_idx] or None,
                    w_cx=W_CX,
                    det_time=per_step,
                    seed=ctx.seed + seed_shift + 17 * t_idx,
                    workers=2,
                    budget=ctx.budget,
                )
                new_kx = [tmpl["x_in"][i] for i in sol[3]]
                new_kz = [tmpl["z_in"][j] for j in sol[4]]
                cand_sched.templates[t_idx]["layer"] = sol[:3]
                cand_sched.templates[t_idx]["kept_x"] = new_kx
                cand_sched.templates[t_idx]["kept_z"] = new_kz
                any_changed = True

            if not any_changed:
                break

            # Sub-millisecond GF(2) completeness gate before DEM inspection
            all_xm, all_zm = cand_sched.all_kept_masks()
            if GF2Space.deficit(all_zm, all_xm, ctx.sz_eff_masks) > 0:
                stall_count += 1
                continue
            if GF2Space.deficit(all_xm, all_zm, ctx.sx_eff_masks) > 0:
                stall_count += 1
                continue

            cand_layers = cand_sched.layers()
            audit = quick_dem_inspect(
                cand_layers, ctx.code, ctx.dead_qubits,
                use_mr=False, seed=ctx.seed + 700 + it,
                find_culprits=(it < DEM_MAX_ITERS),
            )
            if not audit.get("valid", False):
                stall_count += 1
                continue

            if is_better_audit(audit, cand_layers, best_audit, best_sched.layers()):
                best_sched = cand_sched
                best_audit = audit
                cur_sched = cand_sched.clone()
                culp = set(audit.get("culprit_qubits", set()))
                stall_count = 0
            else:
                stall_count += 1
                new_culp = set(audit.get("culprit_qubits", set()))
                if new_culp:
                    culp = culp | new_culp

        return best_sched, best_audit


# ---------------------------------------------------------------------------
# Main compiler entry point
# ---------------------------------------------------------------------------

COMPILE_REPORT = {}  # filled by compile_dropout, returned per map by run_compiler (C8)


def simulate_failure_rate(ctx, layers):
    """Short deterministic simulation of a finished schedule: (failure rate per layer, failures)."""
    circ = layers_to_stim_circuit(layers, use_mr=False)
    ticks, n_layers, _ = split_physical_ticks(circ, ctx.code.num_qubits)
    reps = max(1, math.ceil(PICK_LAYERS / n_layers))
    noisy = build_memory_circuit_from_physical_ticks(
        phys_ticks=ticks, code=ctx.code, dead_qubits=ctx.dead_qubits,
        mode="joint_mpp", noise_model="uniform", p=PICK_P, n_repeats=reps,
    )
    # Per layer, because L = 5, 7 and 8 do not divide PICK_LAYERS and simulate extra layers.
    res = measure_bposd_ler(
        noisy, ctx.code, ctx.dead_qubits, "joint_mpp", reps * n_layers,
        shots=PICK_SHOTS, seed=ctx.seed + PICK_SEED_OFFSET,
        osd_method="osd0", osd_order=0, workers=1,
    )
    return float(res["eps_smooth"]), int(res["errors"])


def _simulate_candidate(ctx, cand):
    if cand["rate"] is None:
        cand["rate"], cand["failures"] = simulate_failure_rate(ctx, cand["sched"].layers())
    return cand["rate"]


def pick_by_simulation(ctx, pool, proxy_best):
    """Healthy candidate with the lowest simulated failure rate; ties go to v2's comparator."""
    healthy = [
        c for c in pool
        if c["audit"].get("valid", False)
        and 1 <= len(c["sched"].seq) <= 8
        and not is_starved(c["sched"].layers())
    ]
    if not healthy:
        return proxy_best
    if len(healthy) == 1:
        return healthy[0]
    best = None
    for cand in healthy:
        rate = _simulate_candidate(ctx, cand)
        if best is None or rate < best["rate"] or (
            rate == best["rate"]
            and is_better_audit(
                cand["audit"], cand["sched"].layers(), best["audit"], best["sched"].layers()
            )
        ):
            best = cand
    return best


def compile_dropout(code, dead_qubits, dead_couplers, base_partition, seed, det_budget=None):
    """Return a 1-round physical stim.Circuit measuring all surviving stabilizers.

    det_budget is accepted for compatibility and ignored: this file owns its budgets (C7).
    """
    COMPILE_REPORT.clear()
    SOLVE_CLOCK["slowest"] = 0.0
    ctx = DropoutContext(code, dead_qubits, dead_couplers, base_partition, seed, MAIN_DET_BUDGET)
    planner = CommutingGaugePlanner(ctx)
    builder = ScheduleBuilder(ctx)
    refiner = DemRefiner(ctx)

    plans = planner.select_top_plans(max_plans=2)

    pool = []
    best = None  # best so far under proxy audit ordering

    for p_idx, plan in enumerate(plans):
        if p_idx > 0:
            # Plan #1 already reached a clean L=2 at base depth D: keep the rest for refinement.
            if (
                best["audit"].get("valid", False)
                and len(best["sched"].layers()) <= 2
                and float(best["audit"].get("ticks_per_layer", 99.0)) <= float(2 * ctx.D + 1) + 1e-6
            ):
                break
            if ctx.budget.remaining < 2.0 * BASE_SOLVE_CAP:
                break

        cand_scheds = builder.build_candidates(plan, seed_off=53 * p_idx)
        for c_idx, sched in enumerate(cand_scheds):
            layers = sched.layers()
            audit = quick_dem_inspect(
                layers, ctx.code, ctx.dead_qubits,
                use_mr=False, seed=ctx.seed + 500 + 17 * p_idx + c_idx,
                find_culprits=(p_idx == 0 and c_idx == 0),
            )
            cand = {
                "name": f"plan{p_idx}.{c_idx}", "sched": sched, "audit": audit,
                "rate": None, "failures": None,
            }
            pool.append(cand)
            if best is None or is_better_audit(
                audit, layers, best["audit"], best["sched"].layers()
            ):
                best = cand

    assert best is not None

    if PICK_BY_SIM:
        best = pick_by_simulation(ctx, pool, best)

    refined_sched, refined_audit = refiner.refine(best["sched"], best["audit"])
    if refined_sched is not best["sched"]:
        refined = {
            "name": best["name"] + "+refined", "sched": refined_sched, "audit": refined_audit,
            "rate": None, "failures": None,
        }
        pool.append(refined)
        if not PICK_BY_SIM or _simulate_candidate(ctx, refined) < _simulate_candidate(ctx, best):
            best = refined

    layers = best["sched"].layers()
    COMPILE_REPORT.update(
        version=COMPILER_VERSION,
        picked=best["name"],
        checks_per_layer=checks_per_layer(layers),
        starved=is_starved(layers),
        valid=bool(best["audit"].get("valid", False)),
        det_main=round(ctx.budget.used, 3),
        det_fill=round(ctx.fill_budget.used, 3),
        slowest_solve_seconds=round(SOLVE_CLOCK["slowest"], 2),
        wall_alarm=SOLVE_CLOCK["slowest"] >= SOLVE_WALL_ALARM_S,
        candidates=[
            {
                "name": c["name"],
                "L": len(c["sched"].seq),
                "ticks_per_layer": round(float(c["audit"].get("ticks_per_layer", 99.0)), 4),
                "checks_per_layer": checks_per_layer(c["sched"].layers()),
                "dem_cost": round(float(c["audit"].get("dem_cost", 1e9)), 4),
                "sim_failures": c["failures"],
                "sim_rate_per_layer": c["rate"],
            }
            for c in pool
        ],
    )
    return layers_to_stim_circuit(layers, use_mr=False)


# Runtime imports, qec_lib helpers, and CLI / runner entry points.
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import stim  # noqa: E402
from ortools.sat.python import cp_model  # noqa: E402


def _ensure_qec_lib() -> None:
    candidates = []
    env_dir = os.environ.get("QEC_TASK_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend([Path("/tasks/qec_chip"), Path(__file__).resolve().parent])
    for cand in candidates:
        if (cand / "qec_lib").is_dir():
            s = str(cand.resolve())
            if s not in sys.path:
                sys.path.insert(0, s)
            return


_ensure_qec_lib()

from qec_lib.bench_generators import get_cleanroom_code, load_base_partition  # noqa: E402
from qec_lib.fair_verifier import (  # noqa: E402
    build_memory_circuit_from_physical_ticks,
    split_physical_ticks,
)
from qec_lib.fast_scoring import measure_bposd_ler  # noqa: E402
from qec_lib.primitives import (  # noqa: E402
    DetBudgetTracker,
    bipartite_coloring,
    build_adj,
    build_steiner_tree,
    check_basis_spans_stabilizers,
    connected_components_subset,
    default_contraction_depth,
    defect_neighborhood_qubits,
    edge_vector_weights,
    extract_defect_clusters,
    extract_gauge_checks,
    is_connected_subset,
    layers_to_stim_circuit,
    missing_commuting_stabilizers,
    pack_steiner_layers,
    quick_dem_inspect,
    set_active_det_budget,
    steiner_contraction_ticks,
)
import qec_lib.primitives as _primitives  # noqa: E402

SOLVE_CLOCK = {"slowest": 0.0}


def _timed(solver):
    """Record the slowest single solve, so the wall-clock cutoff in primitives.py cannot go unseen."""

    def call(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return solver(*args, **kwargs)
        finally:
            SOLVE_CLOCK["slowest"] = max(SOLVE_CLOCK["slowest"], time.perf_counter() - t0)

    return call


# solve_layer_robust makes several solves and looks this name up in its own module, so timing each
# solve means wrapping it there. The wrapper only reads the clock; the results are unchanged.
_primitives.solve_contraction_layer = _timed(_primitives.solve_contraction_layer)
solve_contraction_layer = _primitives.solve_contraction_layer
solve_layer_robust = _primitives.solve_layer_robust

BUILD_SECONDS = {}


def run_compiler(map_entries, seed, det_budget, wall_budget_per_map):
    """Compile every map; det_budget and wall_budget_per_map are accepted but ignored (C7)."""
    BUILD_SECONDS.clear()
    circuits = {}
    det_used = {}
    reports = {}
    for idx, entry in enumerate(map_entries):
        map_id = str(entry["map_id"])
        code = get_cleanroom_code(str(entry["code_name"]))
        base_part = load_base_partition(code.name)
        dead_q = [int(q) for q in entry["dead_qubits"]]
        dead_c = [[int(u), int(v)] for u, v in entry["dead_couplers"]]
        # A meter only: every solver call is also limited by the smallest active budget.
        tracker = DetBudgetTracker(1e9)
        set_active_det_budget(tracker)
        t0 = time.perf_counter()
        try:
            circ = compile_dropout(
                code=code,
                dead_qubits=dead_q,
                dead_couplers=dead_c,
                base_partition=base_part,
                seed=int(seed) + 1009 * idx,
            )
        finally:
            set_active_det_budget(None)
        dt = time.perf_counter() - t0
        BUILD_SECONDS[map_id] = round(dt, 3)
        det_used[map_id] = round(tracker.used, 3)
        if not isinstance(circ, stim.Circuit):
            raise TypeError(
                f"map {map_id}: compile_dropout must return stim.Circuit, got {type(circ).__name__}"
            )
        circuits[map_id] = str(circ)
        reports[map_id] = dict(COMPILE_REPORT)
    return {
        "circuits": circuits, "build_seconds": dict(BUILD_SECONDS), "det_used": det_used,
        "reports": reports,
    }
