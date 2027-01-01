#!/usr/bin/env python3
"""Generate summary figures directly from the archived JSON files in results/.

Reads every number directly from results/ (zero hardcoded benchmark values) and writes:
  - figures/bb144_r8_summary.png
  - figures/v2_1_vs_family_c_blind.png

Usage:
    python scripts/generate_figures.py
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"

Z95 = 1.959963984540054

# Colorblind-safe Okabe-Ito inspired palette
COLOR_ACID = "#64748B"      # slate gray
COLOR_FAMC = "#0072B2"      # blue
COLOR_V21 = "#009E73"       # bluish green


def wilson_ci_rate(errors: int, shots: int) -> Tuple[float, float, float]:
    """Return (rate, lo, hi) 95% Wilson confidence interval for a binomial proportion."""
    p = errors / shots
    z2 = Z95 * Z95
    denom = 1.0 + z2 / shots
    mid = (p + z2 / (2.0 * shots)) / denom
    half = (Z95 * math.sqrt(p * (1.0 - p) / shots + z2 / (4.0 * shots * shots))) / denom
    return p, max(0.0, mid - half), min(1.0, mid + half)


def load_r8_track(
    folder: str, competitor: str, track_mode: str, p: float, decoder: str
) -> Tuple[int, int, Counter]:
    """Aggregate pooled (errors, shots, L_counts) across the 20 R8 BB144 maps."""
    data = json.loads((RESULTS_DIR / folder / "raw_results.json").read_text())
    errs = 0
    shots = 0
    layers: Counter = Counter()
    seen = set()
    for job in data["jobs"]:
        if (job["competitor"], job["track_mode"], job["p"]) == (competitor, track_mode, p):
            mid = job["map_id"]
            if mid in seen:
                raise ValueError(f"Duplicate map_id {mid} in {folder}")
            seen.add(mid)
            dr = job["decoder_results"][decoder]
            errs += int(dr["errors"])
            shots += int(dr["shots_done"])
            layers[int(job["L"])] += 1
    if len(seen) != 20:
        raise ValueError(f"Expected 20 maps for {(folder, competitor, track_mode, p)}, got {len(seen)}")
    return errs, shots, layers


def plot_bb144_r8_summary(out_path: Path) -> None:
    """Two-panel summary of the 20 R8 BB144 maps: pooled failure rates and L distribution."""
    tracks = [
        ("Uniform+idle\np=1e-3\n(tesseract_sb)", "uniform", 0.001, "tesseract_sb", "blind_eval", "acid_wrapped"),
        ("SI1000-Z\np=1e-3\n(tesseract_sb)", "si1000_z", 0.001, "tesseract_sb", "si1000_corrected", "acid_wrapped"),
        ("SI1000-X\np=1e-3\n(tesseract_sb)", "si1000_x", 0.001, "tesseract_sb", "si1000_corrected", "acid_wrapped"),
        ("Uniform+idle\np=2.5e-3\n(relay_bp_s5)", "uniform", 0.0025, "relay_bp_s5", "blind_eval", "acid_native"),
    ]

    series_specs = [
        ("ACID (lower-rate form)", COLOR_ACID),
        ("family_C (blind)", COLOR_FAMC),
        ("v2.1 (non-blind)", COLOR_V21),
    ]

    rates: List[List[float]] = [[], [], []]
    err_lo: List[List[float]] = [[], [], []]
    err_hi: List[List[float]] = [[], [], []]
    raw_counts: List[List[Tuple[int, int]]] = [[], [], []]
    layer_dists: Dict[str, Counter] = {}

    for _, tmode, pval, dec, folder, acid_form in tracks:
        e_a, n_a, l_a = load_r8_track(folder, acid_form, tmode, pval, dec)
        e_c, n_c, l_c = load_r8_track(folder, "family_C", tmode, pval, dec)
        e_v, n_v, l_v = load_r8_track("v2_1_vs_acid", "v2_1", tmode, pval, dec)
        if not layer_dists:
            layer_dists["ACID"] = l_a
            layer_dists["family_C"] = l_c
            layer_dists["v2.1"] = l_v

        for idx, (e, n) in enumerate([(e_a, n_a), (e_c, n_c), (e_v, n_v)]):
            r, lo, hi = wilson_ci_rate(e, n)
            rates[idx].append(r)
            err_lo[idx].append(max(0.0, r - lo))
            err_hi[idx].append(max(0.0, hi - r))
            raw_counts[idx].append((e, n))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.2, 4.7), gridspec_kw={"width_ratios": [1.65, 1.0]}
    )
    fig.patch.set_facecolor("white")

    # --- Panel A: Pooled shot failure rate (log scale) ---
    x = np.arange(len(tracks))
    w = 0.25
    offsets = [-w, 0.0, w]

    for s_idx, (label, color) in enumerate(series_specs):
        bars = ax1.bar(
            x + offsets[s_idx],
            rates[s_idx],
            width=w * 0.90,
            color=color,
            alpha=0.90,
            label=label,
            zorder=3,
        )
        ax1.errorbar(
            x + offsets[s_idx],
            rates[s_idx],
            yerr=[err_lo[s_idx], err_hi[s_idx]],
            fmt="none",
            ecolor="#0F172A",
            elinewidth=1.0,
            capsize=2.5,
            zorder=4,
        )
        for b, (e, _n), hi in zip(bars, raw_counts[s_idx], err_hi[s_idx]):
            top = b.get_height() + hi
            ax1.text(
                b.get_x() + b.get_width() / 2.0,
                top * 1.15,
                f"{e:,}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color="#1E293B",
            )

    ax1.set_yscale("log")
    ax1.set_ylim(1.5e-5, 0.35)
    ax1.set_xticks(x)
    ax1.set_xticklabels([t[0] for t in tracks], fontsize=8.5)
    ax1.set_ylabel("Pooled shot failure rate (log scale)")
    ax1.set_title("A. Pooled Failure Rate on 20 R8 BB144 Maps", fontsize=10.5, fontweight="bold", pad=10)
    ax1.grid(axis="y", which="major", linestyle="--", alpha=0.4, color="#94A3B8", zorder=0)
    ax1.grid(axis="y", which="minor", linestyle=":", alpha=0.22, color="#CBD5E1", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.3, loc="upper left")

    # --- Panel B: Contraction layers per cycle (L) ---
    l_vals = [2, 3, 4, 5]
    xl = np.arange(len(l_vals))
    w2 = 0.26
    l_series = [
        ("ACID", layer_dists["ACID"], COLOR_ACID, -w2),
        ("family_C (blind)", layer_dists["family_C"], COLOR_FAMC, 0.0),
        ("v2.1 (non-blind)", layer_dists["v2.1"], COLOR_V21, w2),
    ]
    for label, cnt, color, off in l_series:
        vals = [cnt.get(lv, 0) for lv in l_vals]
        bars = ax2.bar(xl + off, vals, width=w2 * 0.90, color=color, alpha=0.90, label=label, zorder=3)
        for b, v in zip(bars, vals):
            if v > 0:
                ax2.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 0.35,
                    str(v),
                    ha="center",
                    va="bottom",
                    fontsize=8.2,
                    color="#1E293B",
                )

    ax2.set_xticks(xl)
    ax2.set_xticklabels([f"L = {lv}" for lv in l_vals], fontsize=9.0)
    ax2.set_ylim(0, 19.5)
    ax2.set_yticks([0, 4, 8, 12, 16])
    ax2.set_ylabel("Number of maps (out of 20)")
    ax2.set_title("B. Contraction Layers per Cycle (L)", fontsize=10.5, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.4, color="#94A3B8", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.text(
        0.5,
        0.01,
        "Raw failure counts annotated above bars (400,000 shots/track at p=1e-3; 20,000 shots at p=2.5e-3). "
        "Error bars: 95% Wilson CI. Source: results/ (generated by scripts/generate_figures.py).",
        ha="center",
        fontsize=7.8,
        color="#475569",
    )
    plt.tight_layout(rect=[0.0, 0.045, 1.0, 1.0])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_v21_vs_family_c_blind(out_path: Path) -> None:
    """Two-panel blind comparison of v2.1 vs family_C on 20 fresh BB144 maps (p=2.5e-3)."""
    data = json.loads((RESULTS_DIR / "v2_1_vs_family_C" / "results.json").read_text())
    rows = data["rows"]

    track_specs = [
        ("uniform", "Uniform\n(BP+OSD)"),
        ("relay", "Uniform\n(Relay-BP)"),
        ("si1000_z", "SI1000-Z\n(BP+OSD)"),
        ("si1000_x", "SI1000-X\n(BP+OSD)"),
    ]
    panels = [
        ("A. 6-Coupler Layout (10 blind maps, p = 2.5e-3)", "bb144_gross_demo"),
        ("B. 5-Coupler Layout (10 blind maps, p = 2.5e-3)", "bb144_deg5_clean"),
    ]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
    })

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5), sharey=True)
    fig.patch.set_facecolor("white")

    x = np.arange(len(track_specs))
    w = 0.34

    for ax, (title, code_name) in zip(axes, panels):
        sub = [r for r in rows if r["code"] == code_name]
        fc_vals, fc_lo, fc_hi, fc_raw = [], [], [], []
        v2_vals, v2_lo, v2_hi, v2_raw = [], [], [], []

        for tkey, _tlabel in track_specs:
            # Track format: [v21_err, v21_shots, v21_layers, fc_err, fc_shots, fc_layers]
            ev = sum(int(r["tracks"][tkey][0]) for r in sub)
            nv = sum(int(r["tracks"][tkey][1]) for r in sub)
            ec = sum(int(r["tracks"][tkey][3]) for r in sub)
            nc = sum(int(r["tracks"][tkey][4]) for r in sub)

            rc, loc, hic = wilson_ci_rate(ec, nc)
            rv, lov, hiv = wilson_ci_rate(ev, nv)

            fc_vals.append(100.0 * rc)
            fc_lo.append(100.0 * max(0.0, rc - loc))
            fc_hi.append(100.0 * max(0.0, hic - rc))
            fc_raw.append((ec, nc))

            v2_vals.append(100.0 * rv)
            v2_lo.append(100.0 * max(0.0, rv - lov))
            v2_hi.append(100.0 * max(0.0, hiv - rv))
            v2_raw.append((ev, nv))

        b_fc = ax.bar(x - w / 2, fc_vals, width=w * 0.88, color=COLOR_FAMC, alpha=0.90, label="family_C", zorder=3)
        b_v2 = ax.bar(x + w / 2, v2_vals, width=w * 0.88, color=COLOR_V21, alpha=0.90, label="v2.1", zorder=3)

        ax.errorbar(x - w / 2, fc_vals, yerr=[fc_lo, fc_hi], fmt="none", ecolor="#0F172A", elinewidth=1.0, capsize=2.5, zorder=4)
        ax.errorbar(x + w / 2, v2_vals, yerr=[v2_lo, v2_hi], fmt="none", ecolor="#0F172A", elinewidth=1.0, capsize=2.5, zorder=4)

        for b, (e, _n), hi in zip(b_fc, fc_raw, fc_hi):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                b.get_height() + hi + 0.9,
                f"{e:,}",
                ha="center",
                va="bottom",
                fontsize=8.1,
                color="#1E293B",
            )
        for b, (e, _n), hi in zip(b_v2, v2_raw, v2_hi):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                b.get_height() + hi + 0.9,
                f"{e:,}",
                ha="center",
                va="bottom",
                fontsize=8.1,
                color="#1E293B",
            )

        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{t[1]}\n({n:,} shots)" for t, (_e, n) in zip(track_specs, fc_raw)],
            fontsize=8.4,
        )
        ax.set_title(title, fontsize=10.2, fontweight="bold", pad=10)
        ax.grid(axis="y", linestyle="--", alpha=0.4, color="#94A3B8", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Pooled shot failure rate (%)")
    axes[0].set_ylim(0, 42.5)
    axes[1].legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.8, loc="upper right")

    fig.text(
        0.5,
        0.01,
        "Blind 20-map comparison on fresh defect maps (results/v2_1_vs_family_C/). "
        "Raw failure counts annotated above bars; error bars show 95% Wilson CI.",
        ha="center",
        fontsize=7.8,
        color="#475569",
    )
    plt.tight_layout(rect=[0.0, 0.045, 1.0, 1.0])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> int:
    plot_bb144_r8_summary(FIGURES_DIR / "bb144_r8_summary.png")
    plot_v21_vs_family_c_blind(FIGURES_DIR / "v2_1_vs_family_c_blind.png")
    print(f"Wrote figures to {FIGURES_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
