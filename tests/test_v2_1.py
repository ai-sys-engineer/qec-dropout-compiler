"""Tests for compiler v2.1: the frozen files, one small compile, and a recount of its published results.

The recount is written separately from the code that produced the published numbers: it uses neither
`r8_common.py` nor `r8_summarize.py`, only the raw files in `results/`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
V2_1_SHA = "785e9af92e6ab248b08b6be61dc267855265f4961f6560403ccac0241f7f1a36"
BLIND_MAPS = json.loads((RESULTS / "v2_1_vs_family_C" / "maps.json").read_text())["maps"]
Z95 = 1.959963984540054


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_released_files_match_provenance_manifest():
    pins = json.loads((RESULTS / "v2_1_vs_family_C" / "frozen.json").read_text())["pins"]
    manifest = json.loads((RESULTS / "SHA256_SCRUB_MANIFEST.json").read_text())
    by_path = {e["released_path"]: e for e in manifest["files"]}

    assert by_path["src/compiler_v2_1.py"]["original_sha256"] == pins["compiler_v2_1.py"] == V2_1_SHA
    assert _sha(ROOT / "src" / "compiler_v2_1.py") == by_path["src/compiler_v2_1.py"]["released_sha256"]

    assert by_path["src/compiler.py"]["original_sha256"] == pins["family_C/compiler.py"]
    assert _sha(ROOT / "src" / "compiler.py") == by_path["src/compiler.py"]["released_sha256"]

    pinned = {k.split("/")[1]: v for k, v in pins.items() if k.startswith("qec_lib/")}
    shipped_files = sorted(p.name for p in (ROOT / "src" / "qec_lib").iterdir() if p.is_file())
    assert shipped_files == sorted(pinned)
    for name, orig_sha in pinned.items():
        ent = by_path[f"src/qec_lib/{name}"]
        assert ent["original_sha256"] == orig_sha
        assert _sha(ROOT / "src" / "qec_lib" / name) == ent["released_sha256"]


def test_compile_is_valid_and_repeatable():
    """Compile one five-coupler chip (1 dead qubit, 1 dead coupler) in two fresh processes at once."""
    entry = next(m for m in BLIND_MAPS if m["code_name"] == "bb144_deg5_clean" and m["regime"] == "1q1c")
    worker = (
        "import json, sys, compiler_v2_1 as V; e = json.loads(sys.argv[1]); "
        "o = V.run_compiler([e], 50123, None, None); m = e['map_id']; "
        "print(json.dumps([o['circuits'][m], o['reports'][m]]))"
    )
    procs = []
    for hashseed in ("1", "42"):
        env = dict(os.environ, PYTHONHASHSEED=hashseed, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(ROOT / "src"))
        env.pop("QEC_TASK_DIR", None)
        procs.append(subprocess.Popen([sys.executable, "-c", worker, json.dumps(entry)], stdout=subprocess.PIPE, text=True, env=env))
    outs = [p.communicate()[0] for p in procs]
    assert all(p.returncode == 0 for p in procs)
    (circuit, report), (again, _) = (json.loads(o.strip().splitlines()[-1]) for o in outs)
    assert circuit == again
    assert report["valid"] and not report["starved"] and len(report["checks_per_layer"]) == 2

    import stim
    from qec_lib import (
        build_memory_circuit_from_physical_ticks,
        check_detector_completeness,
        check_v1_hardware_validity,
        get_cleanroom_code,
        split_physical_ticks,
    )

    code, dead = get_cleanroom_code(entry["code_name"]), entry["dead_qubits"]
    couplers = [tuple(c) for c in entry["dead_couplers"]]
    ticks, layers, _ = split_physical_ticks(stim.Circuit(circuit), code.num_qubits)
    assert layers == 2
    ok, msg, _ = check_v1_hardware_validity(ticks, code, dead, couplers)
    assert ok, msg
    for mode in ("transversal_z", "transversal_x"):
        mem = build_memory_circuit_from_physical_ticks(ticks, code, dead, mode=mode, noise_model="si1000", p=1e-3, n_repeats=2)
        gate = check_detector_completeness(mem, mode=mode, n_phys=code.num_qubits, dead_qubits=dead)
        assert gate["passed"] and gate["missing_new_body_anchored"] == 0 and gate["obs_rank_preserved"], gate


# --- recount -------------------------------------------------------------------------------------


def _counts(folder: str, compiler: str, track: str, p: float, decoder: str) -> dict:
    """{chip: (failures, runs, layers)}; every chip must be there exactly once."""
    out = {}
    for job in json.loads((RESULTS / folder / "raw_results.json").read_text())["jobs"]:
        if (job["competitor"], job["track_mode"], job["p"]) == (compiler, track, p):
            assert job["map_id"] not in out
            assert job["seed"] == 20261126
            res = job["decoder_results"][decoder]
            assert max(res["errors_by_ch"].values()) <= res["errors"] <= sum(res["errors_by_ch"].values())
            out[job["map_id"]] = (res["errors"], res["shots_done"], job["total_contraction_layers"])
    assert sorted(out) == [f"bb144_r8_{i:02d}" for i in range(20)]
    return out


def _ratio(ours: list, theirs: list) -> tuple:
    """Pooled failure-rate ratio (theirs / ours) with 95% log-normal CI."""
    a, na, b, nb = sum(x[0] for x in ours), sum(x[1] for x in ours), sum(x[0] for x in theirs), sum(x[1] for x in theirs)
    ratio = (b / nb) / (a / na)
    width = Z95 * math.sqrt(1 / a - 1 / na + 1 / b - 1 / nb)
    return a, b, na, round(ratio, 2), round(ratio * math.exp(-width), 2), round(ratio * math.exp(width), 2)


def _range(errors: int, runs: int, layers: int) -> tuple:
    """95% Wilson range of the failure rate per layer."""
    f, z2 = errors / runs, Z95 * Z95
    mid, half = f + z2 / (2 * runs), Z95 * math.sqrt(f * (1 - f) / runs + z2 / (4 * runs * runs))
    return tuple(1 - (1 - max(0.0, (mid + s * half) / (1 + z2 / runs))) ** (1 / layers) for s in (-1, 1))


TRACKS = {  # name: (track, noise, decoder, results folder, lower-failure baseline form)
    "uniform 0.1%": ("uniform", 0.001, "tesseract_sb", "blind_eval", "acid_wrapped"),
    "uniform 0.25%": ("uniform", 0.0025, "relay_bp_s5", "blind_eval", "acid_native"),
    "SI1000-Z": ("si1000_z", 0.001, "tesseract_sb", "si1000_corrected", "acid_wrapped"),
    "SI1000-X": ("si1000_x", 0.001, "tesseract_sb", "si1000_corrected", "acid_wrapped"),
}


@pytest.mark.parametrize(
    "name, against_acid, chips, against_family_c",
    [
        ("uniform 0.1%", (22, 142, 400000, 6.45, 4.12, 10.11), (4, 16, 0), (22, 47, 400000, 2.14, 1.29, 3.54)),
        ("uniform 0.25%", (336, 1715, 20000, 5.10, 4.55, 5.73), (13, 7, 0), (336, 886, 20000, 2.64, 2.33, 2.99)),
        ("SI1000-Z", (24, 174, 400000, 7.25, 4.73, 11.11), (5, 15, 0), (24, 33, 400000, 1.38, 0.81, 2.33)),
        ("SI1000-X", (34, 158, 400000, 4.65, 3.21, 6.73), (2, 18, 0), (34, 17, 400000, 0.50, 0.28, 0.89)),
    ],
)
def test_recount_against_acid(name, against_acid, chips, against_family_c):
    track, p, decoder, folder, acid_form = TRACKS[name]
    ours = _counts("v2_1_vs_acid", "v2_1", track, p, decoder)
    acid = _counts(folder, acid_form, track, p, decoder)
    family_c = _counts(folder, "family_C", track, p, decoder)
    assert _ratio(list(ours.values()), list(acid.values())) == against_acid
    assert _ratio(list(ours.values()), list(family_c.values())) == against_family_c
    lower = sum(_range(*ours[m])[1] < _range(*acid[m])[0] for m in ours)
    higher = sum(_range(*ours[m])[0] > _range(*acid[m])[1] for m in ours)
    assert (lower, 20 - lower - higher, higher) == chips


def test_r8_uniform_difference_concentrated_on_two_chips():
    ours = _counts("v2_1_vs_acid", "v2_1", "uniform", 0.001, "tesseract_sb")
    family_c = _counts("blind_eval", "family_C", "uniform", 0.001, "tesseract_sb")
    acid = _counts("blind_eval", "acid_wrapped", "uniform", 0.001, "tesseract_sb")
    two = {"bb144_r8_16", "bb144_r8_18"}
    assert [sum(c[m][0] for m in two) for c in (family_c, ours)] == [28, 3]
    assert [sum(c[m][0] for m in c if m not in two) for c in (acid, family_c, ours)] == [119, 19, 19]


def test_recount_blind_test_against_family_c():
    data = json.loads((RESULTS / "v2_1_vs_family_C" / "results.json").read_text())
    assert data["compiler_sha256"] == V2_1_SHA
    rows = data["rows"]
    assert [r["map_id"] for r in rows] == [m["map_id"] for m in BLIND_MAPS] and len(rows) == 20

    def total(track, keep=lambda r: True):
        t = [r["tracks"][track] for r in rows if keep(r)]  # v2.1 failures, runs, layers, then family_C's
        assert sum(x[1] for x in t) == sum(x[4] for x in t)
        return sum(x[0] for x in t), sum(x[3] for x in t), sum(x[1] for x in t)

    def six(r):
        return r["code"] == "bb144_gross_demo"

    assert total("uniform") == (1228, 2435, 15000)
    assert total("uniform", six) == (571, 682, 10000)
    assert total("uniform", lambda r: not six(r)) == (657, 1753, 5000)
    assert total("si1000_z") == (491, 603, 5000)
    assert total("si1000_x") == (594, 651, 5000)
    assert total("relay") == (249, 1147, 10000)
    # Higher-failure subset: SI1000-X on six-coupler chips with 3 or 4 dead qubits.
    heavy = {m["map_id"] for m in BLIND_MAPS if m["code_name"] == "bb144_gross_demo" and len(m["dead_qubits"]) >= 3}
    assert len(heavy) == 5
    assert total("si1000_x", lambda r: r["map_id"] in heavy) == (185, 129, 1250)
    assert total("si1000_z", lambda r: r["map_id"] in heavy) == (121, 159, 1250)
