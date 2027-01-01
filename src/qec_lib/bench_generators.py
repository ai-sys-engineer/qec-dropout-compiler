"""Clean-room algebraic benchmark code generators for BB144 dropout compilation.

Pure algebraic constructions with zero external benchmark JSONs:
  1. `bb144_gross_demo`: [[144, 12, 12]] gross code (Bravyi et al., Nature 2024)
     on a 6-regular bipartite data-qubit coupling graph (432 edges, 72/72 X & Z
     checks connected as 6-cycles).
  2. `bb144_deg5_clean`: exact 5-regular algebraic pruning of `bb144_gross_demo`
     dropping the pinned even-parity off-diagonal shift `(0, 2)` (360 edges,
     uniform degree 5, 72/72 X & Z checks connected as length-5 paths, clean
     native L=2, D=3 middle-out contraction).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .codes import BenchmarkCode, build_benchmark_code

_CODE_CACHE: Dict[str, BenchmarkCode] = {}
_PARTITIONS_CACHE: Optional[Dict[str, Tuple[List[int], List[int]]]] = None
_PARTITIONS_PATH = Path(__file__).resolve().parent / "base_partitions.json"

DEG5_DROPPED_SHIFT: Tuple[int, int] = (0, 2)


def _build_bb144(
    name: str,
    drop_shift: Optional[Tuple[int, int]],
    numbering_scheme: str,
) -> BenchmarkCode:
    ell, m = 12, 6
    a_shifts: Tuple[Tuple[int, int], ...] = ((3, 0), (0, 1), (0, 2))
    b_shifts: Tuple[Tuple[int, int], ...] = ((0, 3), (1, 0), (2, 0))

    def idx_l(x: int, y: int) -> int:
        return (x % ell) * m + (y % m)

    def idx_r(x: int, y: int) -> int:
        return ell * m + (x % ell) * m + (y % m)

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

    edge_shifts = sorted(
        {
            ((b_shifts[j][0] - a_shifts[i][0]) % ell, (b_shifts[j][1] - a_shifts[i][1]) % m)
            for i in range(3)
            for j in range(3)
            if i != j
        }
    )
    assert len(edge_shifts) == 6
    if drop_shift is not None:
        assert drop_shift in edge_shifts, f"drop_shift {drop_shift} not in {edge_shifts}"
        edge_shifts = [s for s in edge_shifts if s != drop_shift]
        assert len(edge_shifts) == 5

    edges = sorted(
        (idx_l(x, y), idx_r(x + dx, y + dy))
        for x in range(ell)
        for y in range(m)
        for dx, dy in edge_shifts
    )
    assert len(edges) == 72 * len(edge_shifts)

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
        numbering_scheme=numbering_scheme,
    )


def make_bb144_gross_demo(name: str = "bb144_gross_demo") -> BenchmarkCode:
    """Clean-room 6-regular [[144, 12, 12]] gross code (432 edges)."""
    if name in _CODE_CACHE:
        return _CODE_CACHE[name]
    code = _build_bb144(name=name, drop_shift=None, numbering_scheme="gross_demo_algebraic")
    _CODE_CACHE[name] = code
    return code


def make_bb144_deg5_clean(name: str = "bb144_deg5_clean") -> BenchmarkCode:
    """Clean-room 5-regular pruned [[144, 12, 12]] gross code (360 edges)."""
    if name in _CODE_CACHE:
        return _CODE_CACHE[name]
    code = _build_bb144(
        name=name,
        drop_shift=DEG5_DROPPED_SHIFT,
        numbering_scheme="gross_demo_deg5_algebraic",
    )
    _CODE_CACHE[name] = code
    return code


def get_cleanroom_code(name: str) -> BenchmarkCode:
    if name == "bb144_gross_demo":
        return make_bb144_gross_demo()
    if name == "bb144_deg5_clean":
        return make_bb144_deg5_clean()
    raise ValueError(f"Unknown clean-room code {name!r}")


def load_base_partition(code_name: str) -> Tuple[List[int], List[int]]:
    """Load precomputed deterministic 2-layer canonical base partition from base_partitions.json."""
    global _PARTITIONS_CACHE
    if _PARTITIONS_CACHE is None:
        if not _PARTITIONS_PATH.exists():
            raise FileNotFoundError(
                f"Precomputed base partitions missing: {_PARTITIONS_PATH}"
            )
        raw = json.loads(_PARTITIONS_PATH.read_text(encoding="utf-8"))
        _PARTITIONS_CACHE = {
            k: ([int(x) for x in v["x_layers"]], [int(z) for z in v["z_layers"]])
            for k, v in raw.items()
        }
    if code_name not in _PARTITIONS_CACHE:
        raise KeyError(f"No precomputed base partition for {code_name!r}")
    xl, zl = _PARTITIONS_CACHE[code_name]
    return list(xl), list(zl)
