"""Minimal clean-room textbook benchmark generator (standalone demo only).

Generates the published [[144, 12, 12]] Bivariate Bicycle ("gross") code check
matrices from Bravyi et al., Nature 627, 778–782 (2024):
    G = Z_12 x Z_6,   A = x^3 + y + y^2,   B = y^3 + x + x^2,
    H_X = [A | B],    H_Z = [B^T | A^T].
To support ancilla-free ("middle-out") compilation, this standalone demo pairs
those published checks with our own 6-regular bipartite data-qubit coupling graph
on the 144 data qubits (432 edges, formed by the 6 off-diagonal shifts
{b_j - a_i : i != j} so every weight-6 check is a 6-cycle). Note that Bravyi et
al. (2024) define the checks on a Tanner graph with ancilla qubits rather than an
ancilla-free data-qubit coupling graph; the coupling graph and integer qubit
ordering here are this repository's standalone demo construction.

IMPORTANT — Qubit-ID Provenance Guard:
    The integer qubit IDs produced here (`numbering_scheme="gross_demo_algebraic"`)
    are a standalone demo numbering and do NOT necessarily match the integer
    qubit IDs inside the archived `data/maps/*_{train,r7,r8}.json` files from the
    R7/R8 study. `codes.validate_defect_map_compatibility()` enforces this boundary
    so archived study maps cannot be silently applied to a mismatched qubit order.
    To reproduce exact R7/R8 per-map tables against external baselines, see
    `REPRODUCING_BENCHMARKS.md`.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from codes import BenchmarkCode, build_benchmark_code


def make_bb144_gross_demo(name: str = "bb144_gross_demo") -> BenchmarkCode:
    """Return the standalone textbook [[144, 12, 12]] gross code on a 6-regular bipartite graph."""
    ell, m = 12, 6
    a_shifts: Tuple[Tuple[int, int], ...] = ((3, 0), (0, 1), (0, 2))
    b_shifts: Tuple[Tuple[int, int], ...] = ((0, 3), (1, 0), (2, 0))

    def idx_l(x: int, y: int) -> int:
        return (x % ell) * m + (y % m)

    def idx_r(x: int, y: int) -> int:
        return ell * m + (x % ell) * m + (y % m)

    # 72 X-checks H_X = [A | B] and 72 Z-checks H_Z = [B^T | A^T]
    x_checks: List[Tuple[int, ...]] = []
    z_checks: List[Tuple[int, ...]] = []
    x_labels: List[str] = []
    z_labels: List[str] = []
    for x in range(ell):
        for y in range(m):
            xc = tuple(
                sorted(
                    [idx_l(x + dx, y + dy) for dx, dy in a_shifts]
                    + [idx_r(x + dx, y + dy) for dx, dy in b_shifts]
                )
            )
            zc = tuple(
                sorted(
                    [idx_l(x - dx, y - dy) for dx, dy in b_shifts]
                    + [idx_r(x - dx, y - dy) for dx, dy in a_shifts]
                )
            )
            x_checks.append(xc)
            z_checks.append(zc)
            x_labels.append(f"X_{x}_{y}")
            z_labels.append(f"Z_{x}_{y}")

    # 6-regular bipartite data-qubit graph (432 edges): connect each L(x, y) to R(x + dx, y + dy)
    # for the 6 off-diagonal shifts {b_j - a_i : i != j}, making every X- and Z-check a 6-cycle.
    edge_shifts = {
        ((b_shifts[j][0] - a_shifts[i][0]) % ell, (b_shifts[j][1] - a_shifts[i][1]) % m)
        for i in range(3)
        for j in range(3)
        if i != j
    }
    assert len(edge_shifts) == 6
    edges = sorted(
        (idx_l(x, y), idx_r(x + dx, y + dy))
        for x in range(ell)
        for y in range(m)
        for dx, dy in edge_shifts
    )
    assert len(edges) == 432

    coords: Dict[int, Tuple[float, float]] = {}
    for x in range(ell):
        for y in range(m):
            coords[idx_l(x, y)] = (2.0 * x, 2.0 * y)
            coords[idx_r(x, y)] = (2.0 * x + 1.0, 2.0 * y + 0.5)

    return build_benchmark_code(
        name=name,
        num_qubits=2 * ell * m,
        expected_k=12,
        edges=edges,
        x_checks=x_checks,
        z_checks=z_checks,
        x_labels=x_labels,
        z_labels=z_labels,
        coords=coords,
        numbering_scheme="gross_demo_algebraic",
    )
