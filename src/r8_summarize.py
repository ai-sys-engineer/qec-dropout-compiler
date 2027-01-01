#!/usr/bin/env python3
"""Deterministic, clean-room result summarizer for held-out R8 (and R7) evaluations.

Features:
  - Reports the primary comparison (BB144 uniform+idle, p=1e-3, `tesseract_sb`) and all
    secondary tracks/decoders in full.
  - Reports exact pooled totals, rate ratio + 95% CI, one-sided stratified CMH p-value
    (equivalent to R `mantelhaen.test(..., correct=TRUE)`), per-map Wilson CIs, and
    >3x per-map regression flags.
  - Selects the baseline comparator (`acid_native` vs `acid_wrapped`) once per noise level
    on the primary decoder by lower pooled failure rate (tie keeps `acid_native`), while
    also reporting both comparators and all decoders on the identical shot stream.
  - Explicit missing/failed map accounting: never drops maps silently; gate failures are
    flagged explicitly alongside pooled rows.
  - Reports exact full-24L `tropidist` circuit distances, layer count `L`, total physical
    ticks, arithmetic `ticks_per_layer` ratio, and decoding speed (ms/sh).
  - Emits Markdown report, machine-readable JSON summary, and Sinter-compatible CSV.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r8_common as RC  # noqa: E402


def _reason_str(reasons: Any) -> str:
    if isinstance(reasons, list):
        return "; ".join(str(x) for x in reasons if x) or "unspecified"
    return str(reasons or "unspecified")


def summarize_track(
    jobs: List[Dict[str, Any]],
    track_mode: str,
    p_val: float,
    primary_decoder: str,
    dist_lookup: Dict[Tuple[str, str, str], Dict[str, Any]],
    has_native: bool,
    expected_maps: Optional[List[str]] = None,
    map_outcomes: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Summarize one (track_mode, p_val) across all decoders with explicit missing/gate-fail accounting (F1–F3)."""
    outcomes = map_outcomes or {}
    rows = [j for j in jobs if j["track_mode"] == track_mode and abs(float(j["p"]) - p_val) < 1e-12]
    has_track_gate_fail = any(
        (mo.get("family_C", {}).get("track_passed", {}).get(track_mode) is False)
        or (mo.get("acid", {}).get("track_passed", {}).get(track_mode) is False)
        for mo in outcomes.values()
    )
    if not rows and not has_track_gate_fail:
        return {"empty": True, "track_mode": track_mode, "p": p_val}
    by_comp: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for r in rows:
        by_comp.setdefault(r["competitor"], {})[r["map_id"]] = r

    fc_map = by_comp.get("family_C", {})
    ac_nat = by_comp.get("acid_native", {})
    ac_wrp = by_comp.get("acid_wrapped", {})

    # Full expected map list (never silently drop any map missing from either side)
    if expected_maps:
        all_expected = list(expected_maps)
        for mid in sorted((set(fc_map) | set(ac_nat) | set(ac_wrp)) - set(all_expected)):
            all_expected.append(mid)
    else:
        all_expected = sorted(set(fc_map) | set(ac_nat) | set(ac_wrp) | set(outcomes.keys()))

    # Determine ACID comparator once on primary decoder by lower pooled failure rate (F2)
    if has_native and ac_nat and ac_wrp:
        shared_ac_all = sorted(set(ac_nat) & set(ac_wrp))
        shared_ac_fc = sorted(set(shared_ac_all) & set(fc_map))
        comp_maps = shared_ac_fc if shared_ac_fc else shared_ac_all
        comp_sel = RC.choose_acid_comparator(
            {m: (ac_nat[m]["decoder_results"][primary_decoder]["errors"], ac_nat[m]["decoder_results"][primary_decoder]["shots_done"]) for m in comp_maps},
            {m: (ac_wrp[m]["decoder_results"][primary_decoder]["errors"], ac_wrp[m]["decoder_results"][primary_decoder]["shots_done"]) for m in comp_maps},
        )
        ac_comp_name = comp_sel["choice"]
        ac_map = ac_nat if ac_comp_name == "acid_native" else ac_wrp
    elif has_native and ac_nat:
        ac_comp_name = "acid_native"
        ac_map = ac_nat
        comp_sel = {"choice": "acid_native", "note": "only acid_native present"}
    else:
        ac_comp_name = "acid_wrapped"
        ac_map = ac_wrp
        comp_sel = {"choice": "acid_wrapped", "note": "transversal track (SI1000)" if not has_native else "only acid_wrapped present"}

    shared_maps = [m for m in all_expected if (m in fc_map and m in ac_map)]
    all_decoders = list(rows[0]["decoders"]) if rows else [primary_decoder]

    # Classify every expected map missing from either side (F1)
    missing_entries: List[Dict[str, Any]] = []
    missing_by_id: Dict[str, Dict[str, Any]] = {}
    for mid in all_expected:
        if mid in fc_map and mid in ac_map:
            continue
        mo = outcomes.get(mid, {})
        fc_mo = mo.get("family_C", {})
        ac_mo = mo.get("acid", {})
        fc_tp = fc_mo.get("track_passed", {})
        ac_tp = ac_mo.get("track_passed", {})
        fc_gate_failed = (track_mode in fc_tp and fc_tp[track_mode] is False) or (
            not fc_tp and fc_mo.get("core_passed") is False
        )
        ac_gate_failed = (track_mode in ac_tp and ac_tp[track_mode] is False) or (
            not ac_tp and ac_mo.get("core_passed") is False
        )
        fc_reason = _reason_str(
            (fc_mo.get("track_failure_reasons") or {}).get(track_mode) or fc_mo.get("failure_reasons")
        )
        ac_reason = _reason_str(
            (ac_mo.get("track_failure_reasons") or {}).get(track_mode) or ac_mo.get("failure_reasons")
        )

        if fc_gate_failed and ac_gate_failed:
            cat = "both_gate_fail"
            verdict = "BOTH_GATE_FAIL (loss for fC)"
            reason = f"family_C: {fc_reason} | ACID: {ac_reason}"
        elif fc_gate_failed:
            cat = "fc_gate_fail"
            verdict = "GATE_FAIL (loss for fC)"
            reason = f"family_C gate failed: {fc_reason}"
        elif ac_gate_failed:
            cat = "acid_gate_fail"
            verdict = "EXCLUDED (ACID failed)"
            reason = f"ACID failed: {ac_reason}"
        else:
            missing_sides = []
            if mid not in fc_map:
                missing_sides.append("family_C")
            if mid not in ac_map:
                missing_sides.append(ac_comp_name)
            cat = "missing_cloud_job"
            verdict = "MISSING (cloud job)"
            reason = f"missing cloud decode job for {', '.join(missing_sides)}"

        bench = (
            (fc_map[mid]["benchmark"] if mid in fc_map else None)
            or (ac_map[mid]["benchmark"] if mid in ac_map else None)
            or mo.get("benchmark")
            or "unknown"
        )
        entry = {
            "map_id": mid,
            "benchmark": bench,
            "track_mode": track_mode,
            "p": p_val,
            "category": cat,
            "verdict": verdict,
            "reason": reason,
            "fc_present": mid in fc_map,
            "acid_present": mid in ac_map,
        }
        missing_entries.append(entry)
        missing_by_id[mid] = entry

    fc_gate_fail_maps = [e["map_id"] for e in missing_entries if e["category"] in ("fc_gate_fail", "both_gate_fail")]
    acid_gate_fail_maps = [e["map_id"] for e in missing_entries if e["category"] in ("acid_gate_fail", "both_gate_fail")]
    other_missing_maps = [e["map_id"] for e in missing_entries if e["category"] == "missing_cloud_job"]

    is_headline_track = (
        track_mode == RC.HEADLINE_SPEC["track_mode"]
        and abs(float(p_val) - float(RC.HEADLINE_SPEC["p"])) < 1e-12
    )

    dec_summaries: Dict[str, Any] = {}
    for dname in all_decoders:
        strata: List[Tuple[int, int, int, int]] = []
        per_map_rows: List[Dict[str, Any]] = []
        wins = ties = losses = 0
        cat3_maps: List[str] = []
        fc_ms_list, ac_ms_list = [], []
        fc_tpl_list, ac_tpl_list = [], []
        fc_eps_fl, ac_eps_fl = [], []

        for mid in all_expected:
            if mid in missing_by_id:
                me = missing_by_id[mid]
                if me["category"] in ("fc_gate_fail", "both_gate_fail"):
                    losses += 1
                rf = fc_map.get(mid)
                ra = ac_map.get(mid)
                df = rf["decoder_results"][dname] if (rf and dname in rf["decoder_results"]) else None
                da = ra["decoder_results"][dname] if (ra and dname in ra["decoder_results"]) else None
                d_fc = dist_lookup.get((track_mode, "family_C", mid))
                d_ac = dist_lookup.get((track_mode, ac_comp_name, mid)) or dist_lookup.get((track_mode, "acid_native", mid))
                per_map_rows.append({
                    "map_id": mid,
                    "benchmark": me["benchmark"],
                    "status": me["category"],
                    "missing_reason": me["reason"],
                    "fc_L": rf["L"] if rf else None,
                    "ac_L": ra["L"] if ra else None,
                    "fc_layers": rf["total_contraction_layers"] if rf else None,
                    "ac_layers": ra["total_contraction_layers"] if ra else None,
                    "fc_ticks": rf["total_physical_ticks"] if rf else None,
                    "ac_ticks": ra["total_physical_ticks"] if ra else None,
                    "fc_dist": d_fc,
                    "ac_dist": d_ac,
                    "fc_errors": df["errors"] if df else None,
                    "fc_shots": df["shots_done"] if df else None,
                    "fc_eps": df["eps_layer"] if df else None,
                    "fc_ci_lo": df["eps_layer_ci_low"] if df else None,
                    "fc_ci_hi": df["eps_layer_ci_high"] if df else None,
                    "fc_ms_per_shot": df["ms_per_shot"] if df else None,
                    "fc_low_conf": df["low_conf_shots"] if df else None,
                    "fc_unconv": df["unconv_shots"] if df else None,
                    "ac_errors": da["errors"] if da else None,
                    "ac_shots": da["shots_done"] if da else None,
                    "ac_eps": da["eps_layer"] if da else None,
                    "ac_ci_lo": da["eps_layer_ci_low"] if da else None,
                    "ac_ci_hi": da["eps_layer_ci_high"] if da else None,
                    "ac_ms_per_shot": da["ms_per_shot"] if da else None,
                    "ac_low_conf": da["low_conf_shots"] if da else None,
                    "ac_unconv": da["unconv_shots"] if da else None,
                    "verdict": me["verdict"],
                    "catastrophic_3x": False,
                })
                continue

            rf = fc_map[mid]
            ra = ac_map[mid]
            df = rf["decoder_results"][dname]
            da = ra["decoder_results"][dname]
            strata.append((df["errors"], df["shots_done"], da["errors"], da["shots_done"]))

            cat = RC.is_catastrophic_3x(
                df["errors"], df["shots_done"], rf["total_contraction_layers"],
                da["errors"], da["shots_done"], ra["total_contraction_layers"],
            )
            if cat["better_beyond_chance"]:
                wins += 1
                verdict = "win"
            elif cat["worse_beyond_chance"]:
                losses += 1
                verdict = "CAT>3x" if cat["catastrophic_3x"] else "loss"
                if cat["catastrophic_3x"]:
                    cat3_maps.append(mid)
            else:
                ties += 1
                verdict = "tie"

            fc_ms_list.append(float(df["ms_per_shot"]))
            ac_ms_list.append(float(da["ms_per_shot"]))
            fc_tpl_list.append(float(rf["ticks_per_layer"]))
            ac_tpl_list.append(float(ra["ticks_per_layer"]))
            fc_eps_fl.append(RC.eps_layer_resolution_floored(df["errors"], df["shots_done"], rf["total_contraction_layers"]))
            ac_eps_fl.append(RC.eps_layer_resolution_floored(da["errors"], da["shots_done"], ra["total_contraction_layers"]))

            d_fc = dist_lookup.get((track_mode, "family_C", mid))
            d_ac = dist_lookup.get((track_mode, ac_comp_name, mid)) or dist_lookup.get((track_mode, "acid_native", mid))

            per_map_rows.append({
                "map_id": mid,
                "benchmark": rf["benchmark"],
                "status": "both_decoded",
                "missing_reason": "",
                "fc_L": rf["L"],
                "ac_L": ra["L"],
                "fc_layers": rf["total_contraction_layers"],
                "ac_layers": ra["total_contraction_layers"],
                "fc_ticks": rf["total_physical_ticks"],
                "ac_ticks": ra["total_physical_ticks"],
                "fc_dist": d_fc,
                "ac_dist": d_ac,
                "fc_errors": df["errors"],
                "fc_shots": df["shots_done"],
                "fc_eps": df["eps_layer"],
                "fc_ci_lo": df["eps_layer_ci_low"],
                "fc_ci_hi": df["eps_layer_ci_high"],
                "fc_ms_per_shot": df["ms_per_shot"],
                "fc_low_conf": df["low_conf_shots"],
                "fc_unconv": df["unconv_shots"],
                "ac_errors": da["errors"],
                "ac_shots": da["shots_done"],
                "ac_eps": da["eps_layer"],
                "ac_ci_lo": da["eps_layer_ci_low"],
                "ac_ci_hi": da["eps_layer_ci_high"],
                "ac_ms_per_shot": da["ms_per_shot"],
                "ac_low_conf": da["low_conf_shots"],
                "ac_unconv": da["unconv_shots"],
                "verdict": verdict,
                "catastrophic_3x": cat["catastrophic_3x"],
            })

        cmh = RC.cmh_less(strata, correct=True)
        rr = RC.pooled_rate_ratio_ci(cmh["a_failures"], cmh["a_shots"], cmh["b_failures"], cmh["b_shots"])
        gm_fc = RC.geom_mean_positive(fc_eps_fl) if fc_eps_fl else None
        gm_ac = RC.geom_mean_positive(ac_eps_fl) if ac_eps_fl else None
        mean_fc_ms = (sum(fc_ms_list) / len(fc_ms_list)) if fc_ms_list else None
        mean_ac_ms = (sum(ac_ms_list) / len(ac_ms_list)) if ac_ms_list else None
        mean_fc_tpl = (sum(fc_tpl_list) / len(fc_tpl_list)) if fc_tpl_list else None
        mean_ac_tpl = (sum(ac_tpl_list) / len(ac_tpl_list)) if ac_tpl_list else None

        dec_summaries[dname] = {
            "decoder": dname,
            "is_primary": (dname == primary_decoder),
            "is_headline": bool(is_headline_track and dname == RC.HEADLINE_SPEC["decoder"]),
            "n_maps": len(shared_maps),
            "expected_n_maps": len(all_expected),
            "cmh": cmh,
            "rate_ratio": rr,
            "gm_eps_floored_fc": gm_fc,
            "gm_eps_floored_acid": gm_ac,
            "gm_ratio_acid_over_fc": (gm_ac / gm_fc) if (gm_fc and gm_ac) else None,
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "fc_gate_fail_losses": len(fc_gate_fail_maps),
            "fc_gate_fail_maps": fc_gate_fail_maps,
            "acid_gate_fail_excluded": len(acid_gate_fail_maps),
            "acid_gate_fail_maps": acid_gate_fail_maps,
            "other_missing_maps": other_missing_maps,
            "catastrophic_3x_maps": cat3_maps,
            "mean_ms_per_shot_fc": round(mean_fc_ms, 2) if mean_fc_ms is not None else None,
            "mean_ms_per_shot_acid": round(mean_ac_ms, 2) if mean_ac_ms is not None else None,
            "decode_speedup_acid_over_fc": round(mean_ac_ms / mean_fc_ms, 3) if (mean_fc_ms and mean_ac_ms) else None,
            "mean_ticks_per_layer_fc": round(mean_fc_tpl, 3) if mean_fc_tpl is not None else None,
            "mean_ticks_per_layer_acid": round(mean_ac_tpl, 3) if mean_ac_tpl is not None else None,
            "ticks_per_layer_ratio_fc_over_acid": round(mean_fc_tpl / mean_ac_tpl, 4) if (mean_fc_tpl and mean_ac_tpl) else None,
            "per_map": per_map_rows,
        }

    # Attach primary-decoder standalone stats to missing_entries for clean reporting
    for me in missing_entries:
        mid = me["map_id"]
        rf = fc_map.get(mid)
        ra = ac_map.get(mid)
        if rf and primary_decoder in rf["decoder_results"]:
            df = rf["decoder_results"][primary_decoder]
            me["fc_standalone_primary"] = {
                "decoder": primary_decoder,
                "errors": df["errors"],
                "shots_done": df["shots_done"],
                "eps_layer": df["eps_layer"],
            }
        if ra and primary_decoder in ra["decoder_results"]:
            da = ra["decoder_results"][primary_decoder]
            me["acid_standalone_primary"] = {
                "decoder": primary_decoder,
                "errors": da["errors"],
                "shots_done": da["shots_done"],
                "eps_layer": da["eps_layer"],
            }

    return {
        "empty": False,
        "track_mode": track_mode,
        "p": p_val,
        "is_headline_track": is_headline_track,
        "primary_decoder": primary_decoder,
        "acid_comparator": ac_comp_name,
        "comparator_selection": comp_sel,
        "n_maps": len(shared_maps),
        "expected_n_maps": len(all_expected),
        "fc_gate_fail_maps": fc_gate_fail_maps,
        "acid_gate_fail_maps": acid_gate_fail_maps,
        "other_missing_maps": other_missing_maps,
        "missing_maps": missing_entries,
        "decoders": dec_summaries,
    }


def _fmt_dist(drec: Optional[Dict[str, Any]]) -> str:
    if not drec:
        return "—"
    lb, ub = drec.get("lower_bound"), drec.get("upper_bound")
    if drec.get("certified_exact") and ub is not None:
        return f"**{ub}**"
    if lb is not None or ub is not None:
        return f"[{lb},{ub}]"
    return "—"


def _fmt_missing_flag(ds_row: Dict[str, Any]) -> str:
    parts: List[str] = []
    if ds_row["fc_gate_fail_losses"] > 0:
        parts.append(f"⚠ {ds_row['fc_gate_fail_losses']} fC gate-fail loss ({', '.join(ds_row['fc_gate_fail_maps'])})")
    if ds_row["acid_gate_fail_excluded"] > 0:
        parts.append(f"{ds_row['acid_gate_fail_excluded']} ACID excl ({', '.join(ds_row['acid_gate_fail_maps'])})")
    if ds_row["other_missing_maps"]:
        parts.append(f"{len(ds_row['other_missing_maps'])} missing job ({', '.join(ds_row['other_missing_maps'])})")
    return "; ".join(parts) if parts else "0"


def _fmt_ratio_ci(rr: Dict[str, Any]) -> str:
    rat = rr.get("ratio_acid_over_fc")
    rat_s = f"**{rat:.2f}×**" if (rat is not None and rat != float("inf")) else ("∞" if rat == float("inf") else "—")
    ci_s = f"[{rr['ratio_ci_low']:.2f}, {rr['ratio_ci_high']:.2f}]" if rr.get("ratio_ci_low") is not None else ""
    return f"{rat_s} {ci_s}".strip()


def render_markdown(summary: Dict[str, Any]) -> str:
    lines: List[str] = []
    ds = summary.get("dataset", "unknown")
    lines.append(f"# QEC Dropout Compiler: `{ds}` Evaluation Report\n")
    lines.append(f"- **Protocol SHA-256:** `{summary.get('protocol_sha256', '—')}`")
    lines.append(f"- **Fixed compiler (`family_C`) SHA-256:** `{summary.get('compiler_sha256', '—')}`")
    lines.append(f"- **Completed jobs:** `{summary['completed_jobs']}/{summary['total_jobs']}`")
    pg = summary.get("parity_gate")
    if pg:
        lines.append(
            f"- **Job 0 Cloud-vs-Laptop Parity Gate:** **`{pg.get('verdict')}`** "
            f"(Tier 1 exact=`{pg.get('tier1_all_pass')}`, Tier 2=`{pg.get('tier2_all_pass')}`, "
            f"VM vs laptop median speedup=`{pg.get('median_vm_vs_laptop_speedup')}×`)"
        )
    lines.append("")

    # 1. Primary comparison (with gate-failure flag if any)
    hl = summary.get("headline")
    lines.append("## 1. Headline Result (Pre-Registered Primary Comparison)\n")
    lines.append(
        f"**Pre-registered primary endpoint:** `{RC.HEADLINE_SPEC['description']}` "
        "(all other tracks and decoders below are pre-registered secondary comparisons reported in full; no arbitrary cutoff).\n"
    )
    if hl and not hl.get("empty"):
        hrow = hl["decoder_summary"]
        cmh = hrow["cmh"]
        rr = hrow["rate_ratio"]
        p_str = f"`{cmh['p_less']:.3e}`" if cmh["p_less"] is not None else "n/a"
        comp_sel = hl.get("comparator_selection") or {}
        nr = comp_sel.get("native_rate")
        wr = comp_sel.get("wrapped_rate")
        comp_note = (
            f" (`acid_native` rate `{nr:.4e}` vs `acid_wrapped` rate `{wr:.4e}`)"
            if (nr is not None and wr is not None)
            else ""
        )
        wtl_s = f"`{hrow['wins']}W / {hrow['ties']}T / {hrow['losses']}L`"
        if hrow["fc_gate_fail_losses"] > 0:
            wtl_s += f" **(includes {hrow['fc_gate_fail_losses']} `family_C` gate-failure loss(es))**"
        lines.append(f"- **ACID comparator (lower pooled failure rate):** `{hl['acid_comparator']}`{comp_note}")
        lines.append(f"- **Maps pooled:** **`{hrow['n_maps']}/{hrow['expected_n_maps']}`**")
        lines.append(
            f"- **Pooled failures (`family_C` vs ACID):** `{cmh['a_failures']}/{cmh['a_shots']}` vs "
            f"`{cmh['b_failures']}/{cmh['b_shots']}` | **Rate ratio (ACID/fC):** {_fmt_ratio_ci(rr)} | "
            f"**One-sided CMH `p`:** {p_str}"
        )
        lines.append(
            f"- **Per-map scorecard:** {wtl_s} | **Catastrophic `>3×`:** `{', '.join(hrow['catastrophic_3x_maps']) or '0'}`"
        )
        if hrow["fc_gate_fail_losses"] > 0:
            lines.append("")
            lines.append(
                f"> [!WARNING]\n"
                f"> **`family_C` gate-failure loss flag:** `{hrow['fc_gate_fail_losses']}` map(s) "
                f"(`{', '.join(hrow['fc_gate_fail_maps'])}`) failed pre-upload gates on `family_C`, are counted as "
                f"**losses for `family_C`**, and are **excluded from the pooled shot totals above** "
                f"(pooled ratio & CMH cover `{hrow['n_maps']}/{hrow['expected_n_maps']}` maps only; omitting failed maps may flatter pooled numbers)."
            )
        if hrow["acid_gate_fail_excluded"] > 0:
            lines.append("")
            lines.append(
                f"> [!NOTE]\n"
                f"> **ACID gate/export exclusion:** `{hrow['acid_gate_fail_excluded']}` map(s) "
                f"(`{', '.join(hrow['acid_gate_fail_maps'])}`) produced no valid ACID circuit and are excluded from "
                f"the `{hrow['n_maps']}/{hrow['expected_n_maps']}` pooled comparison (counted separately; see §3)."
            )
        if hrow["other_missing_maps"]:
            lines.append("")
            lines.append(
                f"> [!WARNING]\n"
                f"> **Incomplete cloud jobs:** `{len(hrow['other_missing_maps'])}` map(s) "
                f"(`{', '.join(hrow['other_missing_maps'])}`) missing from cloud decode output (see §3)."
            )
    else:
        lines.append("_Headline track (`uniform`, `p=1e-3`, `tesseract_sb`) not present in this results payload._")
    lines.append("")

    # 2. Complete pooled summary table across all tracks & decoders
    lines.append("## 2. Complete Pooled Summary (Headline + Pre-Registered Secondary Comparisons)\n")
    lines.append(
        "| Track | `p` | ACID Comparator | Decoder (* primary) | Maps | `family_C` fails | ACID fails | "
        "Ratio (ACID/fC) [95% CI] | CMH `p` (1-sided) | Per-map W/T/L | Cat `>3×` | Gate Fails / Missing | "
        "Decode ms/sh (fC / ACID) | Ticks/layer (fC / ACID) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for tr in summary["tracks"]:
        if tr.get("empty"):
            continue
        for dname, ds_row in tr["decoders"].items():
            cmh = ds_row["cmh"]
            rr = ds_row["rate_ratio"]
            p_str = f"`{cmh['p_less']:.3e}`" if cmh["p_less"] is not None else "n/a"
            dlab = f"**`{dname}`** *" if ds_row["is_primary"] else f"`{dname}`"
            if ds_row.get("is_headline"):
                dlab += " **[HEADLINE]**"
            cat_s = ", ".join(ds_row["catastrophic_3x_maps"]) or "0"
            wtl_s = f"{ds_row['wins']}W/{ds_row['ties']}T/{ds_row['losses']}L"
            if ds_row["fc_gate_fail_losses"] > 0:
                wtl_s += f" ({ds_row['fc_gate_fail_losses']} gate-fail)"
            ms_s = (
                f"{ds_row['mean_ms_per_shot_fc']:.1f} / {ds_row['mean_ms_per_shot_acid']:.1f}"
                if (ds_row["mean_ms_per_shot_fc"] is not None and ds_row["mean_ms_per_shot_acid"] is not None)
                else "—"
            )
            tpl_s = (
                f"{ds_row['mean_ticks_per_layer_fc']:.2f} / {ds_row['mean_ticks_per_layer_acid']:.2f}"
                if (ds_row["mean_ticks_per_layer_fc"] is not None and ds_row["mean_ticks_per_layer_acid"] is not None)
                else "—"
            )
            lines.append(
                f"| `{tr['track_mode']}` | `{tr['p']}` | `{tr['acid_comparator']}` | {dlab} | "
                f"{ds_row['n_maps']}/{ds_row['expected_n_maps']} | "
                f"{cmh['a_failures']}/{cmh['a_shots']} | {cmh['b_failures']}/{cmh['b_shots']} | "
                f"{_fmt_ratio_ci(rr)} | {p_str} | {wtl_s} | {cat_s} | {_fmt_missing_flag(ds_row)} | "
                f"{ms_s} | {tpl_s} |"
            )
    lines.append("")

    # 3. Dedicated Gate Failures & Missing Maps section (F1: never omit any map silently)
    lines.append("## 3. Gate Failures & Missing Maps\n")
    all_missing = [me for tr in summary["tracks"] if not tr.get("empty") for me in tr.get("missing_maps", [])]
    if not all_missing:
        lines.append("None — all expected maps passed pre-upload gates and completed decoding on both sides.\n")
    else:
        lines.append("| Track | `p` | Map | Bench | Category | Verdict | Standalone Result (if other side ran) | Reason |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for me in all_missing:
            sa_parts = []
            if me.get("fc_standalone_primary"):
                s = me["fc_standalone_primary"]
                sa_parts.append(f"fC({s['decoder']}): {s['errors']}/{s['shots_done']} (`{s['eps_layer']:.2e}`)")
            if me.get("acid_standalone_primary"):
                s = me["acid_standalone_primary"]
                sa_parts.append(f"ACID({s['decoder']}): {s['errors']}/{s['shots_done']} (`{s['eps_layer']:.2e}`)")
            sa_s = "; ".join(sa_parts) or "—"
            lines.append(
                f"| `{me['track_mode']}` | `{me['p']}` | {me['map_id']} | {me['benchmark'].replace('bb144_', '')} | "
                f"`{me['category']}` | {me['verdict']} | {sa_s} | {me['reason']} |"
            )
        lines.append("")

    # 4. Per-map tables for each track's primary decoder (includes ALL expected maps!)
    for tr in summary["tracks"]:
        if tr.get("empty"):
            continue
        pdec = tr["primary_decoder"]
        ds_row = tr["decoders"][pdec]
        hl_tag = " [HEADLINE]" if ds_row.get("is_headline") else ""
        lines.append(
            f"## 4. Per-Map Breakdown: `{tr['track_mode']}` at `p = {tr['p']}` "
            f"(Primary: `{pdec}`{hl_tag}, Comparator: `{tr['acid_comparator']}`, Maps: `{ds_row['n_maps']}/{ds_row['expected_n_maps']}`)\n"
        )
        lines.append("| Map | Bench | L (fC/ACID) | Ticks (fC/ACID) | Exact `d` (fC/ACID) | fC errs · `eps_layer` [95% CI] | ACID errs · `eps_layer` [95% CI] | ms/sh (fC/ACID) | Verdict |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for r in ds_row["per_map"]:
            fc_L_s = str(r["fc_L"]) if r["fc_L"] is not None else "—"
            ac_L_s = str(r["ac_L"]) if r["ac_L"] is not None else "—"
            fc_t_s = str(r["fc_ticks"]) if r["fc_ticks"] is not None else "—"
            ac_t_s = str(r["ac_ticks"]) if r["ac_ticks"] is not None else "—"
            fc_err_s = (
                f"{r['fc_errors']}/{r['fc_shots']} · `{r['fc_eps']:.2e}` [`{r['fc_ci_lo']:.1e}`, `{r['fc_ci_hi']:.1e}`]"
                if r["fc_errors"] is not None
                else "—"
            )
            ac_err_s = (
                f"{r['ac_errors']}/{r['ac_shots']} · `{r['ac_eps']:.2e}` [`{r['ac_ci_lo']:.1e}`, `{r['ac_ci_hi']:.1e}`]"
                if r["ac_errors"] is not None
                else "—"
            )
            fc_ms_s = f"{r['fc_ms_per_shot']:.1f}" if r["fc_ms_per_shot"] is not None else "—"
            ac_ms_s = f"{r['ac_ms_per_shot']:.1f}" if r["ac_ms_per_shot"] is not None else "—"
            verd_s = r["verdict"]
            if r.get("missing_reason"):
                verd_s = f"{verd_s}: {r['missing_reason']}"
            lines.append(
                f"| {r['map_id']} | {r['benchmark'].replace('bb144_', '')} | {fc_L_s}/{ac_L_s} | "
                f"{fc_t_s}/{ac_t_s} | {_fmt_dist(r['fc_dist'])} / {_fmt_dist(r['ac_dist'])} | "
                f"{fc_err_s} | {ac_err_s} | {fc_ms_s} / {ac_ms_s} | {verd_s} |"
            )
        lines.append("")

    # 5. Optional Surface d=7 local PyMatching summary
    surf = summary.get("surface_local")
    if surf:
        lines.append("## 5. Supporting Benchmark: Local Surface `d=7` `PyMatching`\n")
        lines.append(json.dumps(surf.get("summary", {}), indent=2))
        lines.append("")

    return "\n".join(lines) + "\n"


def write_sinter_csv(jobs: List[Dict[str, Any]], dist_lookup: Dict[Tuple[str, str, str], Dict[str, Any]], out_csv: Path) -> None:
    fields = ["shots", "errors", "discards", "seconds", "decoder", "strong_id", "json_metadata"]
    with out_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for j in jobs:
            drec = dist_lookup.get((j["track_mode"], j["competitor"], j["map_id"]))
            for dname, dr in j["decoder_results"].items():
                meta = {
                    "map_id": j["map_id"],
                    "benchmark": j["benchmark"],
                    "competitor": j["competitor"],
                    "track_mode": j["track_mode"],
                    "p": j["p"],
                    "L": j["L"],
                    "total_contraction_layers": j["total_contraction_layers"],
                    "total_physical_ticks": j["total_physical_ticks"],
                    "ticks_per_layer": j["ticks_per_layer"],
                    "circuit_sha256": j["circuit_sha256"],
                    "eps_layer": dr["eps_layer"],
                    "eps_layer_ci_low": dr["eps_layer_ci_low"],
                    "eps_layer_ci_high": dr["eps_layer_ci_high"],
                    "exact_d": drec.get("upper_bound") if (drec and drec.get("certified_exact")) else None,
                    "low_conf_shots": dr["low_conf_shots"],
                    "unconv_shots": dr["unconv_shots"],
                }
                w.writerow({
                    "shots": dr["shots_done"],
                    "errors": dr["errors"],
                    "discards": 0,
                    "seconds": dr["decode_seconds"],
                    "decoder": dname,
                    "strong_id": f"{j['job_id']}__{dname}__{j['circuit_sha256'][:10]}",
                    "json_metadata": json.dumps(meta, sort_keys=True),
                })


def summarize_results_payload(
    cloud_data: Dict[str, Any],
    gate_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    dist_lookup: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    if gate_data:
        for d in gate_data.get("tropidist_distances", []):
            dist_lookup[(d["track_mode"], d["competitor"], d["map_id"])] = d

    expected_maps = cloud_data.get("expected_maps") or (gate_data.get("expected_maps") if gate_data else None)
    map_outcomes = (gate_data.get("map_outcomes") if gate_data else None) or cloud_data.get("map_outcomes") or {}

    jobs = cloud_data.get("jobs", [])
    tracks_spec = [
        ("uniform", 1e-3, "tesseract_sb", True),
        ("uniform", 2.5e-3, "relay_bp_s5", True),
        ("si1000_z", 1e-3, "tesseract_sb", False),
        ("si1000_x", 1e-3, "tesseract_sb", False),
    ]
    tracks = [
        summarize_track(
            jobs, tm, pv, pdec, dist_lookup, has_nat,
            expected_maps=expected_maps, map_outcomes=map_outcomes,
        )
        for tm, pv, pdec, has_nat in tracks_spec
    ]

    headline: Optional[Dict[str, Any]] = None
    h_dec = RC.HEADLINE_SPEC["decoder"]
    for tr in tracks:
        if (not tr.get("empty")) and tr.get("is_headline_track") and (h_dec in tr.get("decoders", {})):
            headline = {
                "empty": False,
                "spec": dict(RC.HEADLINE_SPEC),
                "track_mode": tr["track_mode"],
                "p": tr["p"],
                "decoder": h_dec,
                "acid_comparator": tr["acid_comparator"],
                "comparator_selection": tr["comparator_selection"],
                "decoder_summary": tr["decoders"][h_dec],
            }
            break

    return {
        "dataset": cloud_data.get("dataset"),
        "protocol_sha256": cloud_data.get("protocol_sha256"),
        "compiler_sha256": cloud_data.get("compiler_sha256"),
        "completed_jobs": cloud_data.get("completed_jobs", len(jobs)),
        "total_jobs": cloud_data.get("total_jobs", len(jobs)),
        "expected_maps": expected_maps,
        "parity_gate": cloud_data.get("parity_gate"),
        "headline": headline,
        "tracks": tracks,
        "surface_local": gate_data.get("surface_local") if gate_data else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Summarize Blind R8 cloud results + local gate reports")
    ap.add_argument("--results-json", required=True)
    ap.add_argument("--gate-json", default=None)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    cloud_data = json.loads(Path(args.results_json).read_text())
    gate_data = json.loads(Path(args.gate_json).read_text()) if args.gate_json else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = summarize_results_payload(cloud_data, gate_data)
    dist_lookup: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    if gate_data:
        for d in gate_data.get("tropidist_distances", []):
            dist_lookup[(d["track_mode"], d["competitor"], d["map_id"])] = d

    (out_dir / "r8_summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "R8_FINAL_REPORT.md").write_text(render_markdown(summary))
    write_sinter_csv(cloud_data.get("jobs", []), dist_lookup, out_dir / "r8_sinter_results.csv")
    print(f"[r8_summarize] wrote report + Sinter CSV -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
