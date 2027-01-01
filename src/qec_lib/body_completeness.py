"""Exact bare-body stabilizer-measurement completeness gate (V1b).

Verifies directly from `stim.Circuit.flow_generators()` on 1 round of the bare
physical body (no t=0 reset/MPP preparation, no final readout) that every
surviving pure stabilizer in `(sx_eff, sz_eff)` is actively measured by the
circuit body itself rather than merely preserved passively between boundaries.

For any valid non-demolition stabilizer extraction (whether `M`/`MX` or
`MR`/`MRX`, commuting gauge-fixed or staggered super-cycle):
  1. Output projection (`1 -> s ^ meas`): starting from an unknown input state,
     the body projects onto `s` with known measurement parity.
  2. Input syndrome readout (`s -> 1 ^ meas` with `meas != 0`): the input
     eigenvalue of `s` is actually recorded in the classical measurement bits.

A trivial circuit that drops stabilizers only has passive `s -> s` flows and
fails both checks immediately.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import stim

from .codes import BenchmarkCode
from .fair_verifier import split_physical_ticks


def _pauli_to_bits(ps: stim.PauliString, n: int) -> int:
    xs, zs = ps.to_numpy()
    v = 0
    for q in np.flatnonzero(xs):
        v |= 1 << int(q)
    for q in np.flatnonzero(zs):
        v |= 1 << (n + int(q))
    return v


def _gf2_add(piv: Dict[int, int], vec: int) -> bool:
    x = int(vec)
    while x:
        b = x.bit_length() - 1
        p = piv.get(b)
        if p is None:
            piv[b] = x
            return True
        x ^= p
    return False


def _gf2_in_span(piv: Dict[int, int], vec: int) -> bool:
    x = int(vec)
    while x:
        b = x.bit_length() - 1
        p = piv.get(b)
        if p is None:
            return False
        x ^= p
    return True


def _extract_one_sided_spans(
    flows: Sequence[stim.Flow], n: int
) -> Tuple[Dict[int, int], Dict[int, int]]:
    """Extract GF(2) bases for:
      - out_piv: `{out : exists meas with (1 -> out ^ meas) in span(flows)}`
      - inp_piv: `{inp : exists meas != 0 with (inp -> 1 ^ meas) in span(flows)}`
    """
    raw: List[Tuple[int, int, int]] = []
    for f in flows:
        inp = _pauli_to_bits(f.input_copy(), n)
        out = _pauli_to_bits(f.output_copy(), n)
        meas = 0
        for mi in f.measurements_copy():
            meas ^= 1 << int(mi)
        raw.append((inp, out, meas))

    # 1. Eliminate input Pauli -> remaining rows have inp == 0 (1 -> out ^ meas)
    in_piv: Dict[int, Tuple[int, int, int]] = {}
    out_piv: Dict[int, int] = {}
    for inp, out, meas in raw:
        x_in, x_out, x_m = inp, out, meas
        while x_in:
            b = x_in.bit_length() - 1
            p = in_piv.get(b)
            if p is None:
                in_piv[b] = (x_in, x_out, x_m)
                break
            x_in ^= p[0]
            x_out ^= p[1]
            x_m ^= p[2]
        else:
            if x_out:
                _gf2_add(out_piv, x_out)

    # 2. Eliminate output Pauli -> remaining rows have out == 0 (inp -> 1 ^ meas).
    # Keep only rows with nonzero measurement bitmask (or any combination with meas != 0;
    # note: if a valid row has inp != 0 and meas == 0, that represents an impossible
    # deterministic constraint on arbitrary inputs unless combined with a meas != 0 flow).
    out_elim: Dict[int, Tuple[int, int, int]] = {}
    inp_piv: Dict[int, int] = {}
    for inp, out, meas in raw:
        x_in, x_out, x_m = inp, out, meas
        while x_out:
            b = x_out.bit_length() - 1
            p = out_elim.get(b)
            if p is None:
                out_elim[b] = (x_out, x_in, x_m)
                break
            x_out ^= p[0]
            x_in ^= p[1]
            x_m ^= p[2]
        else:
            if x_in and x_m:
                _gf2_add(inp_piv, x_in)

    return out_piv, inp_piv


def check_body_stabilizer_completeness(
    circuit: stim.Circuit,
    code: BenchmarkCode,
    dead_qubits: Sequence[int],
) -> Dict[str, Any]:
    """Verify 100% of surviving pure stabilizers `(sx_eff, sz_eff)` are actively
    measured by 1 round of the bare physical body (no t=0 prep, no final readout).
    """
    n = code.num_qubits
    phys_ticks, n_layers, _ = split_physical_ticks(circuit, n)
    if not phys_ticks or n_layers <= 0:
        return {
            "passed": False,
            "reason": "empty physical body or zero measurement layers",
            "x_total": 0,
            "x_measured": 0,
            "z_total": 0,
            "z_measured": 0,
            "missing_x": 0,
            "missing_z": 0,
        }

    body = stim.Circuit()
    for blk in phys_ticks:
        for inst in blk:
            body.append(inst)
        body.append("TICK")
    # Ensure circuit registers all n qubits so PauliStrings have length n
    if body.num_qubits < n:
        body.append("I", [n - 1])

    flows = body.flow_generators()
    out_piv, inp_piv = _extract_one_sided_spans(flows, n)
    sx_eff, sz_eff, _, _ = code.defective_css_subspace(dead_qubits)

    x_rows = [r for r in sx_eff if np.any(r)]
    z_rows = [r for r in sz_eff if np.any(r)]

    x_out_ok = 0
    x_in_ok = 0
    x_both_ok = 0
    for r in x_rows:
        vec = 0
        for q in np.flatnonzero(r):
            vec |= 1 << int(q)
        o_ok = _gf2_in_span(out_piv, vec)
        i_ok = _gf2_in_span(inp_piv, vec)
        x_out_ok += int(o_ok)
        x_in_ok += int(i_ok)
        x_both_ok += int(o_ok and i_ok)

    z_out_ok = 0
    z_in_ok = 0
    z_both_ok = 0
    for r in z_rows:
        vec = 0
        for q in np.flatnonzero(r):
            vec |= 1 << (n + int(q))
        o_ok = _gf2_in_span(out_piv, vec)
        i_ok = _gf2_in_span(inp_piv, vec)
        z_out_ok += int(o_ok)
        z_in_ok += int(i_ok)
        z_both_ok += int(o_ok and i_ok)

    miss_x = len(x_rows) - x_both_ok
    miss_z = len(z_rows) - z_both_ok
    passed = (miss_x == 0) and (miss_z == 0)
    reason = ""
    if not passed:
        reason = (
            f"V1b: physical body failed to actively measure all surviving stabilizers "
            f"(X measured {x_both_ok}/{len(x_rows)} [out={x_out_ok}, in={x_in_ok}], "
            f"Z measured {z_both_ok}/{len(z_rows)} [out={z_out_ok}, in={z_in_ok}])"
        )
    return {
        "passed": passed,
        "reason": reason,
        "x_total": len(x_rows),
        "x_measured": x_both_ok,
        "x_out_ok": x_out_ok,
        "x_in_ok": x_in_ok,
        "z_total": len(z_rows),
        "z_measured": z_both_ok,
        "z_out_ok": z_out_ok,
        "z_in_ok": z_in_ok,
        "missing_x": miss_x,
        "missing_z": miss_z,
    }
