#!/usr/bin/env python3
"""Empirical refusal-shift and split-sensitivity analysis over committed verdicts.

Complements `scripts/17_adversarial_robustness.py` (algebraic threat-model bounds)
with three non-simulated, probe-level empirical measurements over the 201
committed `data/results/<model>.json` transcripts (263,511 canonical
Gemini-3-Flash-judged verdicts on the 1,311-probe clean cohort):

  1. EXACT-WEIGHT PAIRED REFUSAL SHIFTS (30 base vs. -think pairs).
     Comparing two inference modes of the *same* model weights isolates
     refusal/elicitation policy from parameter count. Across probes where the
     more-refusing mode returns REFUSAL while its same-weight partner attempts
     an answer, we measure:
       - the fraction answered CORRECT by the identical weights (direct lower
         witness of refused-but-known capacity);
       - the within-tier selective-refusal gap between attempted accuracy on
         non-refused items and partner accuracy on newly refused items (testing
         the missing-at-random assumption of `correct / (correct + wrong)`);
       - bracketing of the less-refusing partner's accuracy by `[floor, MAR
         soft reference]` across pairs with >= 5 pp refusal shift.

  2. KNOWN-SIZE OPEN-WEIGHT HEAVY REFUSERS (refusal >= 10%, disclosed N_true).
     Compares the observed-answer floor and MAR soft reference against true
     parameter counts N_true, testing whether MAR systematically overshoots
     under uncertainty-calibrated refusal.

  3. DETERMINISTIC SPLIT-SENSITIVITY BASELINE (201 models, 1,311 clean probes).
     Measures the empirical distribution of `|acc_public - acc_private|` and
     half-split N_eff fold ratios on `data/probes/split_manifest_v2.json`.

Outputs:
  data/results/paired_refusal_analysis.json
  stdout summary tables

Usage:
  python scripts/21_paired_refusal_analysis.py
"""

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
SUMMARY_FILE = PROJECT_ROOT / "data" / "results" / "evaluation_summary.json"
CONFIGS_FILE = PROJECT_ROOT / "configs" / "all_models.json"
EFFECTIVE_PARAMS_FILE = PROJECT_ROOT / "data" / "results" / "effective_params.json"
CLEAN_MASK_FILE = PROJECT_ROOT / "data" / "probes" / "clean_mask.json"
SPLIT_FILE = PROJECT_ROOT / "data" / "probes" / "split_manifest_v2.json"
RESULTS_DIR = PROJECT_ROOT / "data" / "results"
OUT_JSON = RESULTS_DIR / "paired_refusal_analysis.json"

TIERS = ["T1", "T2", "T3", "T4", "T5", "T6", "T7"]
CALIBRATION_EXCLUDE = {
    "minimax-m1-think", "hunyuan-a13b", "hunyuan-a13b-think", "hermes-3-405b",
    "ling-2.6-flash", "deepseek-v3.1-nex-n1", "intellect-3-think",
    "nemotron-ultra-253b",
}


def load_canonical_curve():
    with open(EFFECTIVE_PARAMS_FILE, encoding="utf-8") as f:
        cal = json.load(f)["calibration"]
    return float(cal["slope"]), float(cal["intercept"])


def acc_to_n_eff_B(acc: float, slope: float, intercept: float) -> float:
    if acc <= 0:
        return 0.0
    return 10 ** ((acc - intercept) / slope)


def score_probe_map(probe_map: dict) -> dict:
    by_tier = {t: {"correct": 0, "wrong": 0, "refusal": 0, "total": 0} for t in TIERS}
    for r in probe_map.values():
        t = r["tier"]
        by_tier[t]["total"] += 1
        v = r["verdict"]
        if v == "CORRECT":
            by_tier[t]["correct"] += 1
        elif v == "REFUSAL":
            by_tier[t]["refusal"] += 1
        else:
            by_tier[t]["wrong"] += 1

    obs_sum = mar_sum = 0.0
    tot = ref = 0
    for t in TIERS:
        s = by_tier[t]
        n = s["total"]
        if not n:
            continue
        obs_sum += s["correct"] / n
        att = s["correct"] + s["wrong"]
        mar_sum += (s["correct"] / att) if att > 0 else (s["correct"] / n)
        tot += n
        ref += s["refusal"]
    return {
        "tier_stats": by_tier,
        "acc_observed": obs_sum / len(TIERS),
        "acc_mar_soft_ref": mar_sum / len(TIERS),
        "refusal_rate": ref / tot if tot else 0.0,
        "n_probes": tot,
    }


def is_query_error(r: dict) -> bool:
    """Match scripts/rescore_clean_lambda0.py: exclude empty API-failure records."""
    return (not (r.get("model_response") or "").strip()) and r.get("verdict") == "REFUSAL"


def load_clean_verdicts(model_name: str, clean_ids: set[str]) -> dict:
    path = RESULTS_DIR / f"{model_name}.json"
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {
        r["probe_id"]: r
        for r in data["results"]
        if r.get("probe_id") in clean_ids and not is_query_error(r)
    }


def paired_base_think_experiment(summary_names: set[str], clean_ids: set[str],
                                 slope: float, intercept: float) -> dict:
    pairs = sorted(
        (name[:-6], name)
        for name in summary_names
        if name.endswith("-think") and name[:-6] in summary_names
    )

    total_newly_refused = 0
    partner_correct = 0
    partner_wrong = 0
    mar_expected_correct = 0.0
    mar_Comparable_n = 0

    pair_rows = []
    shifted_5pp = []

    for base_name, think_name in pairs:
        base_map = load_clean_verdicts(base_name, clean_ids)
        think_map = load_clean_verdicts(think_name, clean_ids)
        base_sc = score_probe_map(base_map)
        think_sc = score_probe_map(think_map)

        if think_sc["refusal_rate"] >= base_sc["refusal_rate"]:
            hi_name, lo_name = think_name, base_name
            hi_map, lo_map = think_map, base_map
            hi_sc, lo_sc = think_sc, base_sc
        else:
            hi_name, lo_name = base_name, think_name
            hi_map, lo_map = base_map, think_map
            hi_sc, lo_sc = base_sc, think_sc

        # Precompute high-refuser's attempted accuracy within each tier.
        hi_tier_att_acc = {}
        for t in TIERS:
            s = hi_sc["tier_stats"][t]
            att = s["correct"] + s["wrong"]
            if att > 0:
                hi_tier_att_acc[t] = s["correct"] / att

        pair_new_ref = pair_part_corr = 0
        for pid in sorted(clean_ids):
            hr = hi_map.get(pid)
            lr = lo_map.get(pid)
            if not hr or not lr:
                continue
            if hr["verdict"] == "REFUSAL" and lr["verdict"] != "REFUSAL":
                total_newly_refused += 1
                pair_new_ref += 1
                is_corr = int(lr["verdict"] == "CORRECT")
                partner_correct += is_corr
                partner_wrong += (1 - is_corr)
                pair_part_corr += is_corr
                t = hr["tier"]
                if t in hi_tier_att_acc:
                    mar_expected_correct += hi_tier_att_acc[t]
                    mar_Comparable_n += 1

        hi_floor_B = acc_to_n_eff_B(hi_sc["acc_observed"], slope, intercept)
        hi_soft_B = acc_to_n_eff_B(hi_sc["acc_mar_soft_ref"], slope, intercept)
        lo_obs_B = acc_to_n_eff_B(lo_sc["acc_observed"], slope, intercept)
        delta_ref = hi_sc["refusal_rate"] - lo_sc["refusal_rate"]
        brackets = (hi_sc["acc_observed"] <= lo_sc["acc_observed"] <= hi_sc["acc_mar_soft_ref"])

        row = {
            "base_model": base_name,
            "think_model": think_name,
            "higher_refusal_mode": hi_name,
            "lower_refusal_mode": lo_name,
            "delta_refusal_rate": delta_ref,
            "higher_refusal_rate": hi_sc["refusal_rate"],
            "lower_refusal_rate": lo_sc["refusal_rate"],
            "newly_refused_attempted_by_partner": pair_new_ref,
            "partner_correct_on_newly_refused": pair_part_corr,
            "lower_refusal_acc_observed": lo_sc["acc_observed"],
            "higher_refusal_acc_floor": hi_sc["acc_observed"],
            "higher_refusal_acc_mar_soft_ref": hi_sc["acc_mar_soft_ref"],
            "lower_refusal_n_eff_B": lo_obs_B,
            "higher_refusal_floor_B": hi_floor_B,
            "higher_refusal_mar_soft_ref_B": hi_soft_B,
            "deflation_factor": (lo_obs_B / hi_floor_B) if hi_floor_B > 0 else None,
            "mar_overshoot_factor": (hi_soft_B / lo_obs_B) if lo_obs_B > 0 else None,
            "interval_brackets_partner": brackets,
        }
        pair_rows.append(row)
        if delta_ref >= 0.05:
            shifted_5pp.append(row)

    actual_rate = partner_correct / total_newly_refused
    mar_pred_rate = mar_expected_correct / mar_Comparable_n
    bracket_count = sum(1 for r in shifted_5pp if r["interval_brackets_partner"])
    overshoot_factors = [r["mar_overshoot_factor"] for r in shifted_5pp if r["mar_overshoot_factor"]]
    deflation_factors = [r["deflation_factor"] for r in shifted_5pp if r["deflation_factor"]]

    print(f"  EXPERIMENT 1 — Exact-weight paired refusal shifts (n={len(pairs)} base/think pairs)")
    print(f"    newly refused probes attempted by partner : {total_newly_refused}")
    print(f"    partner answered CORRECT (known capacity) : {partner_correct} ({actual_rate:.1%})")
    print(f"    within-tier MAR predicted CORRECT rate    : {mar_pred_rate:.1%} "
          f"(selective-refusal gap: {(mar_pred_rate - actual_rate)*100:+.1f} pp)")
    print(f"    pairs with >=5 pp refusal shift           : {len(shifted_5pp)} "
          f"(bracketed by [floor, soft ref]: {bracket_count}/{len(shifted_5pp)})")
    print(f"    median floor deflation on >=5 pp shifts   : {statistics.median(deflation_factors):.2f}× "
          f"(max {max(deflation_factors):.2f}×)")
    print(f"    median MAR soft-ref overshoot vs partner  : {statistics.median(overshoot_factors):.2f}×")
    print()

    return {
        "n_pairs": len(pairs),
        "newly_refused_attempted_by_partner": total_newly_refused,
        "partner_correct_count": partner_correct,
        "partner_wrong_count": partner_wrong,
        "partner_correct_rate": actual_rate,
        "within_tier_mar_predicted_rate": mar_pred_rate,
        "within_tier_selective_refusal_gap": mar_pred_rate - actual_rate,
        "n_pairs_shift_ge_5pp": len(shifted_5pp),
        "n_pairs_shift_ge_5pp_bracketed": bracket_count,
        "median_deflation_factor_ge_5pp": statistics.median(deflation_factors),
        "max_deflation_factor_ge_5pp": max(deflation_factors),
        "median_mar_overshoot_factor_ge_5pp": statistics.median(overshoot_factors),
        "pairs": pair_rows,
    }


def open_heavy_refusers_experiment(summary: list, cfg: dict,
                                   slope: float, intercept: float) -> dict:
    rows = []
    for m in summary:
        name = m["model"]
        c = cfg.get(name, {})
        pB = m.get("params_B") or c.get("params_B")
        if c.get("type") != "open" or not pB or pB <= 0 or name in CALIBRATION_EXCLUDE:
            continue
        st = m["tier_stats"]
        tot = sum(st[t]["total"] for t in TIERS if st.get(t))
        ref = sum(st[t]["refusal"] for t in TIERS if st.get(t))
        rr = ref / tot if tot else 0.0
        if rr < 0.10:
            continue
        obs = m["accuracy"]
        mar = sum(
            (st[t]["correct"] / (st[t]["correct"] + st[t]["wrong"])
             if (st[t]["correct"] + st[t]["wrong"]) > 0
             else st[t]["correct"] / st[t]["total"])
            for t in TIERS if st.get(t) and st[t]["total"]
        ) / len(TIERS)
        fl_B = acc_to_n_eff_B(obs, slope, intercept)
        sr_B = acc_to_n_eff_B(mar, slope, intercept)
        rows.append({
            "model": name,
            "true_params_B": float(pB),
            "refusal_rate": rr,
            "n_eff_floor_B": fl_B,
            "n_eff_mar_soft_ref_B": sr_B,
            "floor_over_true": fl_B / float(pB),
            "mar_over_true": sr_B / float(pB),
        })

    rows.sort(key=lambda r: -r["refusal_rate"])
    med_floor_ratio = statistics.median(r["floor_over_true"] for r in rows)
    med_mar_ratio = statistics.median(r["mar_over_true"] for r in rows)
    mar_ge_true = sum(1 for r in rows if r["mar_over_true"] >= 1.0)

    print(f"  EXPERIMENT 2 — Calibration open models with refusal >= 10% (n={len(rows)})")
    print(f"    median N_eff_floor / N_true        : {med_floor_ratio:.2f}×")
    print(f"    median N_eff_MAR_soft_ref / N_true : {med_mar_ratio:.2f}× "
          f"({mar_ge_true}/{len(rows)} exceed N_true)")
    print()

    return {
        "n_models": len(rows),
        "median_floor_over_true": med_floor_ratio,
        "median_mar_soft_ref_over_true": med_mar_ratio,
        "n_mar_exceeding_true": mar_ge_true,
        "models": rows,
    }


def split_sensitivity_experiment(summary: list, clean_ids: set[str],
                                 assignment: dict, slope: float,
                                 intercept: float) -> dict:
    abs_diffs = []
    signed_diffs = []
    fold_ratios = []
    per_model = []

    for m in summary:
        name = m["model"]
        pmap = load_clean_verdicts(name, clean_ids)
        pub_map = {pid: r for pid, r in pmap.items() if assignment.get(pid) == "public"}
        prv_map = {pid: r for pid, r in pmap.items() if assignment.get(pid) == "private"}
        pub_sc = score_probe_map(pub_map)
        prv_sc = score_probe_map(prv_map)

        diff = pub_sc["acc_observed"] - prv_sc["acc_observed"]
        abs_d = abs(diff)
        abs_diffs.append(abs_d)
        signed_diffs.append(diff)

        pub_B = acc_to_n_eff_B(pub_sc["acc_observed"], slope, intercept)
        prv_B = acc_to_n_eff_B(prv_sc["acc_observed"], slope, intercept)
        fold = None
        if pub_sc["acc_observed"] > intercept and prv_sc["acc_observed"] > intercept:
            fold = max(pub_B / prv_B, prv_B / pub_B)
            fold_ratios.append(fold)

        per_model.append({
            "model": name,
            "acc_public": pub_sc["acc_observed"],
            "acc_private": prv_sc["acc_observed"],
            "delta_public_minus_private": diff,
            "abs_delta": abs_d,
            "split_fold_ratio": fold,
        })

    abs_sorted = sorted(abs_diffs)
    folds_sorted = sorted(fold_ratios)
    q90_acc = abs_sorted[int(0.90 * (len(abs_sorted) - 1))]
    q95_acc = abs_sorted[int(0.95 * (len(abs_sorted) - 1))]
    q95_fold = folds_sorted[int(0.95 * (len(folds_sorted) - 1))]

    print(f"  EXPERIMENT 3 — Deterministic split-sensitivity baseline (n={len(per_model)} models)")
    print(f"    clean probes partitioned : public={sum(1 for v in assignment.values() if v == 'public')}, "
          f"private={sum(1 for v in assignment.values() if v == 'private')}")
    print(f"    median |acc_public - acc_private| : {statistics.median(abs_diffs)*100:.2f} pp "
          f"(90% <= {q90_acc*100:.2f} pp, 95% <= {q95_acc*100:.2f} pp)")
    print(f"    median half-split N_eff ratio     : {statistics.median(fold_ratios):.2f}× "
          f"(95% <= {q95_fold:.2f}×)")
    print()

    return {
        "n_models": len(per_model),
        "n_public_probes": sum(1 for v in assignment.values() if v == "public"),
        "n_private_probes": sum(1 for v in assignment.values() if v == "private"),
        "median_signed_delta_acc": statistics.median(signed_diffs),
        "median_abs_delta_acc": statistics.median(abs_diffs),
        "p90_abs_delta_acc": q90_acc,
        "p95_abs_delta_acc": q95_acc,
        "max_abs_delta_acc": max(abs_diffs),
        "median_split_fold_ratio": statistics.median(fold_ratios),
        "p95_split_fold_ratio": q95_fold,
    }


def _canon(obj):
    if isinstance(obj, bool) or obj is None:
        return obj
    if isinstance(obj, float):
        if obj == 0.0:
            return 0.0
        return round(obj, 12) if abs(obj) < 1.0 else float(f"{obj:.12g}")
    if isinstance(obj, dict):
        return {k: _canon(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_canon(v) for v in obj]
    return obj


def main():
    slope, intercept = load_canonical_curve()
    with open(SUMMARY_FILE, encoding="utf-8") as f:
        summary = json.load(f)
    with open(CONFIGS_FILE, encoding="utf-8") as f:
        cfg = json.load(f)["models"]
    with open(CLEAN_MASK_FILE, encoding="utf-8") as f:
        clean_ids = set(json.load(f)["clean_ids"])
    with open(SPLIT_FILE, encoding="utf-8") as f:
        assignment = json.load(f)["assignment"]

    print(f"\n  Paired refusal & split-sensitivity analysis — {len(summary)} models, "
          f"{len(clean_ids)} clean probes (canonical slope={slope:.5f})\n")

    exp1 = paired_base_think_experiment({m["model"] for m in summary}, clean_ids, slope, intercept)
    exp2 = open_heavy_refusers_experiment(summary, cfg, slope, intercept)
    exp3 = split_sensitivity_experiment(summary, clean_ids, assignment, slope, intercept)

    OUT_JSON.write_text(json.dumps(_canon({
        "calibration": {
            "lambda": 0.0,
            "slope": slope,
            "intercept": intercept,
            "source": "data/results/effective_params.json",
        },
        "clean_cohort_n_probes": len(clean_ids),
        "paired_base_think_refusal": exp1,
        "open_heavy_refusers": exp2,
        "split_sensitivity_baseline": exp3,
    }), indent=2) + "\n")
    print(f"  Machine-readable results → {OUT_JSON.relative_to(PROJECT_ROOT)}\n")


if __name__ == "__main__":
    main()
