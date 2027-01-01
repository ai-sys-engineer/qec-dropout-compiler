"""Shared constants and statistics for summarizing the held-out (R8) evaluation.

No ACID imports or references to ACID source code; no OR-Tools dependency.
Statistical definitions (the same ones used for the reported results):
  - 95% Wilson CI -> eps_layer (pl_to_eps_layer using each circuit's own contraction layers)
  - Resolution floor 1 / (shots * layers) when ACID has 0 errors
  - ACID comparator (acid_native vs acid_wrapped) chosen once per noise level by lower pooled failure rate (tie keeps acid_native)
  - One-sided Cochran-Mantel-Haenszel (CMH) test stratified by map (R mantelhaen.test, correct=TRUE)
  - Seal guard kept from the blind evaluation: the held-out R8 maps are opened only when
    allow_unseal_r8=True is passed explicitly.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Paths & frozen SHA-256 constants
# ---------------------------------------------------------------------------
SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent

FIXED_COMPILER_PATH = SRC_DIR / "compiler.py"
FIXED_COMPILER_SHA = "d549b2db056b6f1ce82df99a23a9ce9c2e021f6a7a468c5cfe93bbf940f569ad"

FAIR_DIR = SRC_DIR

R7_MAPS_DIR = REPO_ROOT / "data" / "maps"
R8_SEALED_DIR = REPO_ROOT / "data" / "maps"

PINS_PATH = REPO_ROOT / "results" / "SHA256_SCRUB_MANIFEST.json"

# ---------------------------------------------------------------------------
# Pinned experiment & decoder settings
# ---------------------------------------------------------------------------
SEED = 20261126
CONVENTION = "m_only"
BB144_TARGET_LAYERS = 24
SURFACE_TARGET_LAYERS = 14
SI1000_MAX_ROW_GATE = 600
TROPIDIST_SECTOR_CAP_S = 600.0
TROPIDIST_TABLE_GB = 1

PINNED_CLOUD_PACKAGES: Dict[str, str] = {
    "stim": "1.16.0",
    "tesseract-decoder": "0.1.1.dev20261117025421",
    "relay-bp": "0.3.0",
    "ldpc": "2.4.1",
    "PyMatching": "2.4.0",
    "sinter": "1.16.0",
    "numpy": "2.5.5",
    "scipy": "1.18.1",
}

RELAY_BP_S5_CFG: Dict[str, Any] = {
    "alpha": None,
    "gamma0": 0.1,
    "pre_iter": 60,
    "num_sets": 60,
    "set_max_iter": 60,
    "gamma_dist_interval": (-0.24, 0.66),
    "stop_nconv": 5,
    "stopping_criterion": "nconv",
    "seed": SEED,
}

BPOSD_R7_CFG: Dict[str, Any] = {
    "bp_method": "ms",
    "max_iter": 30,
    "osd_method": "osd_cs",
    "osd_order": 7,
}

TESSERACT_PRESET = "tesseract-short-beam"

# Pre-registered headline comparison (named before the held-out R8 maps were unsealed)
HEADLINE_SPEC: Dict[str, Any] = {
    "stage": 1,
    "track_mode": "uniform",
    "p": 1e-3,
    "decoder": "tesseract_sb",
    "description": "Stage 1: BB144 uniform+idle, p=1e-3, primary decoder tesseract_sb",
}

# Parity reference maps (strictly R7 — R8 never used for parity calibration)
PARITY_MAPS = ["bb144_r7_00", "bb144_r7_08", "bb144_r7_16"]
PARITY_SHOTS_P1E3 = 200
PARITY_SHOTS_P25E4 = 50


# ---------------------------------------------------------------------------
# Hash & seal helpers
# ---------------------------------------------------------------------------
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_dataset_map_paths(dataset: str, allow_unseal_r8: bool = False) -> Dict[str, Path]:
    """Return map file paths for 'r7_dryrun' or 'r8'. Hard-blocks R8 unless allow_unseal_r8=True."""
    if dataset == "r7_dryrun":
        return {
            "bb144": R7_MAPS_DIR / "bb144_r7.json",
            "surface_d7": R7_MAPS_DIR / "surface_d7_r7.json",
        }
    if dataset == "r8":
        if not allow_unseal_r8:
            raise RuntimeError(
                "SEAL GUARD BLOCKED: refusing to open the held-out R8 maps without explicit "
                "allow_unseal_r8=True (--allow-unseal-r8)."
            )
        return {
            "bb144": R8_SEALED_DIR / "bb144_r8.json",
            "surface_d7": R8_SEALED_DIR / "surface_d7_r8.json",
        }
    raise ValueError(f"Unknown dataset: {dataset!r} (expected 'r7_dryrun' or 'r8')")


# ---------------------------------------------------------------------------
# Statistics (same definitions as used for the reported results)
# ---------------------------------------------------------------------------
def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def pl_to_eps_layer(p_l: float, total_layers: int) -> float:
    if total_layers <= 0:
        return 1.0
    if p_l <= 0.0:
        return 0.0
    if p_l >= 1.0:
        return 1.0
    return 1.0 - (1.0 - p_l) ** (1.0 / total_layers)


def eps_interval(errors: int, shots: int, layers: int) -> Tuple[float, float, float]:
    lo, hi = wilson_ci(int(errors), int(shots))
    pl = errors / shots if shots > 0 else 1.0
    return (
        pl_to_eps_layer(pl, int(layers)),
        pl_to_eps_layer(lo, int(layers)),
        pl_to_eps_layer(hi, int(layers)),
    )


def eps_layer_resolution_floored(errors: int, shots: int, layers: int) -> float:
    """Return eps_layer when errors > 0, else the exact single-event floor 1/(shots*layers)."""
    if int(errors) > 0 and int(shots) > 0:
        return pl_to_eps_layer(int(errors) / int(shots), int(layers))
    return 1.0 / (max(1, int(shots)) * max(1, int(layers)))


def is_catastrophic_3x(
    cand_errors: int,
    cand_shots: int,
    cand_layers: int,
    acid_errors: int,
    acid_shots: int,
    acid_layers: int,
) -> Dict[str, Any]:
    """True when candidate's 95% Wilson eps_layer CI lies strictly above ACID's AND ratio > 3x."""
    c_eps, c_lo, c_hi = eps_interval(cand_errors, cand_shots, cand_layers)
    a_eps, a_lo, a_hi = eps_interval(acid_errors, acid_shots, acid_layers)
    worse = c_lo > a_hi
    better = c_hi < a_lo
    a_ref = eps_layer_resolution_floored(acid_errors, acid_shots, acid_layers)
    ratio_vs_ref = (c_eps / a_ref) if a_ref > 0 else float("inf")
    catastrophic = bool(worse and (ratio_vs_ref > 3.0))
    return {
        "worse_beyond_chance": worse,
        "better_beyond_chance": better,
        "catastrophic_3x": catastrophic,
        "cand_eps": c_eps,
        "acid_eps": a_eps,
        "acid_ref_floored": a_ref,
        "ratio_cand_over_acid_ref": ratio_vs_ref,
    }


def choose_acid_comparator(
    native: Dict[str, Tuple[int, int]],
    wrapped: Dict[str, Tuple[int, int]],
) -> Dict[str, Any]:
    """Choose acid_native vs acid_wrapped once per noise level by lower pooled failure rate (tie -> acid_native).

    native/wrapped map `map_id -> (errors, shots_done)`.
    Uses exact cross-multiplication `tn * sw <= tw * sn` to avoid floating-point rounding on ties.
    """
    assert set(native) == set(wrapped), "native and wrapped must cover identical map_ids"
    tn = sum(int(v[0]) for v in native.values())
    sn = sum(int(v[1]) for v in native.values())
    tw = sum(int(v[0]) for v in wrapped.values())
    sw = sum(int(v[1]) for v in wrapped.values())
    if sn > 0 and sw > 0:
        choice = "acid_native" if (tn * sw <= tw * sn) else "acid_wrapped"
    elif sn > 0:
        choice = "acid_native"
    elif sw > 0:
        choice = "acid_wrapped"
    else:
        choice = "acid_native"
    return {
        "choice": choice,
        "native_failures": tn,
        "native_shots": sn,
        "native_rate": (tn / sn) if sn > 0 else None,
        "wrapped_failures": tw,
        "wrapped_shots": sw,
        "wrapped_rate": (tw / sw) if sw > 0 else None,
        "n_maps": len(native),
        "tie_rule": "equal pooled failure rates keep acid_native",
    }


def _norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def cmh_less(strata: Sequence[Tuple[int, int, int, int]], correct: bool = True) -> Dict[str, Any]:
    """One-sided Cochran-Mantel-Haenszel test stratified by map (R mantelhaen.test, alternative='less')."""
    delta = 0.0
    var = 0.0
    used = 0
    for a_f, a_n, b_f, b_n in strata:
        t = a_n + b_n
        if t < 2:
            continue
        m = a_n
        n = a_f + b_f
        delta += a_f - m * n / t
        var += m * n * (t - m) * (t - n) / (t * t * (t - 1))
        used += 1
    tot = {
        "a_failures": sum(int(s[0]) for s in strata),
        "a_shots": sum(int(s[1]) for s in strata),
        "b_failures": sum(int(s[2]) for s in strata),
        "b_shots": sum(int(s[3]) for s in strata),
    }
    if var <= 0:
        return {
            "strata": used,
            "delta": delta,
            "variance": var,
            "statistic": None,
            "z": None,
            "p_less": None,
            "note": "no failures in any stratum: test undefined",
            **tot,
        }
    yates = 0.5 if (correct and abs(delta) >= 0.5) else 0.0
    stat = (abs(delta) - yates) ** 2 / var
    z = math.copysign(math.sqrt(stat), delta) if delta != 0 else 0.0
    return {
        "strata": used,
        "delta": delta,
        "variance": var,
        "statistic": stat,
        "z": z,
        "p_less": _norm_cdf(z),
        "continuity_correction": correct,
        **tot,
    }


def pooled_rate_ratio_ci(a_fail: int, a_shots: int, b_fail: int, b_shots: int, z: float = 1.959963984540054) -> Dict[str, Any]:
    """Return ACID/fC rate ratio (b_rate / a_rate) and approximate 95% CI (Katz log method, 0.5 continuity if 0)."""
    if a_shots <= 0 or b_shots <= 0:
        return {"ratio_acid_over_fc": None, "ci_low": None, "ci_high": None}
    ra = a_fail / a_shots
    rb = b_fail / b_shots
    raw_ratio = (rb / ra) if ra > 0 else (float("inf") if rb > 0 else 1.0)
    # Katz log-ratio CI (with Haldane +0.5 adjustment when either failure count is 0)
    af = a_fail + (0.5 if a_fail == 0 or b_fail == 0 else 0.0)
    bf = b_fail + (0.5 if a_fail == 0 or b_fail == 0 else 0.0)
    an = a_shots + (1.0 if a_fail == 0 or b_fail == 0 else 0.0)
    bn = b_shots + (1.0 if a_fail == 0 or b_fail == 0 else 0.0)
    log_rr = math.log((bf / bn) / (af / an))
    se = math.sqrt((1.0 / bf - 1.0 / bn) + (1.0 / af - 1.0 / an))
    return {
        "fc_rate": ra,
        "acid_rate": rb,
        "ratio_acid_over_fc": raw_ratio,
        "reduction_pct": (100.0 * (1.0 - ra / rb)) if rb > 0 else None,
        "ratio_ci_low": math.exp(log_rr - z * se),
        "ratio_ci_high": math.exp(log_rr + z * se),
    }


def geom_mean_positive(vals: Sequence[float]) -> float:
    if not vals:
        return 1.0
    return math.exp(sum(math.log(max(float(v), 1e-15)) for v in vals) / len(vals))
