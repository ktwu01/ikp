#!/usr/bin/env python3
"""IKP Estimate v2 — refusal-aware & split-sensitivity parameter estimation.

v2 extends the v1 estimator on the canonical 1,311-probe clean cohort and
93-model `effective_params.json` calibration with two diagnostics:

  1. REFUSAL FLOOR + SOFT REFERENCE (surfaces sandbagging / safety-refusal
     ambiguity). Instead of collapsing elicitation to one number, v2 reports:
        point    = N_eff implied by answers the model actually got right
                   (refusals scored 0). Additional refusals can only lower
                   this observed-answer floor (subject to calibration error).
        soft ref = refusal-adjusted N_eff, imputing refused probes within each
                   tier at the model's attempted accuracy correct/(correct+wrong).
                   This assumes refusals are missing-at-random; it is a soft
                   reference, NOT an upper bound (it over-corrects when models
                   selectively refuse harder items and does not cover strategic
                   refusal of known-only facts).
     Wrong answers are never credited — a confident wrong answer is a
     demonstrated failure, not plausible sandbagging. Confidence tiers track
     the refusal rate (`Reliable` <10%, `Caution` <30%, `Low confidence` >=30%),
     separately from the unseen-family LOFO 90% calibration band.

  2. DETERMINISTIC SPLIT-SENSITIVITY CHECK (`--split {all,public,private}`).
     Scores either the full 1,311-probe clean cohort (`all`, default) or one
     tier-balanced half of `data/probes/split_manifest_v2.json`. Because both
     halves, their answers, and the split manifest are public in the repository,
     `public`/`private` is a reproducible split-sensitivity check, NOT a
     held-out contamination boundary.

Runs live against any OpenAI-compatible endpoint (like v1), or re-scores an
existing v1 `--output` or `data/results/<model>.json` file offline with
`--from-results` (no API key).

Usage:
  export OPENROUTER_API_KEY=sk-or-...
  python scripts/ikp_estimate_v2.py --model openai/gpt-4.1
  python scripts/ikp_estimate_v2.py --model openai/gpt-4.1 --split private
  python scripts/ikp_estimate_v2.py --from-results data/results/gpt-4.1.json
"""

import argparse
import importlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
v1 = importlib.import_module("ikp_estimate")  # reuse query/judge/calibration

PROJECT_ROOT = Path(__file__).parent.parent
SPLIT_FILE = PROJECT_ROOT / "data" / "probes" / "split_manifest_v2.json"
TIERS = ["T1", "T2", "T3", "T4", "T5", "T6", "T7"]
CALIB_MAX_B = 1600.0  # largest OPEN model in the calibration cohort (deepseek-v4-pro,
#                       1.6T); above this the estimate is extrapolation

# Reuse v1's forward calibration constants and unseen-family LOFO band so both
# estimator entry points consume the exact same effective_params.json artifact.
_SLOPE, _INTERCEPT = v1.ACC_SLOPE, v1.ACC_INTERCEPT
LOFO_PI90 = v1.LOFO_PI90


def acc_to_params_B(acc):
    """Invert accuracy = slope·log10(params_B) + intercept (matching v1.estimate_params)."""
    if acc <= 0:
        return 0.0
    return v1.estimate_params(acc)


DIM = "\033[90m"
BOLD = "\033[1m"
RESET = "\033[0m"


# ── Split & Clean Cohort ───────────────────────────────────────
def load_split():
    if not SPLIT_FILE.exists():
        return None
    with open(SPLIT_FILE, encoding="utf-8") as f:
        return json.load(f).get("assignment", {})


def clean_probe_ids(answer_keys: str = "calibrated") -> set[str]:
    """Canonical 1,311-probe clean cohort shared with ikp_estimate.py."""
    return {p["id"] for p in v1.load_probes(answer_keys)}


def filter_probes(probes, split, which):
    if which == "all":
        return probes
    assignment = split if split is not None else load_split()
    if not assignment:
        print(f"  {DIM}No split manifest; run scripts/make_probe_split.py. "
              f"Using all probes.{RESET}")
        return probes
    kept = [p for p in probes if assignment.get(p.get("id")) == which]
    if not kept:
        print(f"  Warning: no probes in split '{which}'. Using all.")
        return probes
    return kept


def is_query_error(record: dict) -> bool:
    """Match scripts/rescore_clean_lambda0.py: an empty API response labeled
    REFUSAL is a network/provider query error rather than a model refusal."""
    if record.get("verdict") != "REFUSAL":
        return False
    for key in ("model_response", "response"):
        if key in record:
            return not (record.get(key) or "").strip()
    return False


def filter_stored_records(records: list, which: str = "all",
                          answer_keys: str = "calibrated") -> list:
    """Restrict stored probe records to the canonical 1,311-probe clean cohort
    (excluding silent API query errors, matching evaluation_summary.json) and
    optional split-sensitivity subset."""
    clean_ids = clean_probe_ids(answer_keys)
    if any(r.get("probe_id") for r in records):
        records = [r for r in records if r.get("probe_id") in clean_ids]
    records = [r for r in records if not is_query_error(r)]
    if which != "all":
        assignment = load_split() or {}
        records = [r for r in records if assignment.get(r.get("probe_id")) == which]
    return records


# ── Refusal-aware scoring ──────────────────────────────────────
def tier_stats_from_results(results):
    """Aggregate per-tier {correct, wrong, refusal, total} from probe records."""
    stats = defaultdict(lambda: {"correct": 0, "wrong": 0, "refusal": 0, "total": 0})
    for r in results:
        t = r["tier"]
        stats[t]["total"] += 1
        v = r["verdict"]
        if v == "CORRECT":
            stats[t]["correct"] += 1
        elif v == "REFUSAL":
            stats[t]["refusal"] += 1
        else:
            stats[t]["wrong"] += 1
    return stats


def robust_estimate(stats):
    """Return the observed-answer floor, refusal-adjusted soft reference, and
    unseen-family LOFO 90% calibration band from per-tier verdict counts.

    lower_B = N_eff at observed accuracy (refusals scored 0).
    upper_B = refusal-adjusted soft reference: within each tier, impute refused
              probes at attempted accuracy correct/(correct+wrong) under a
              missing-at-random assumption (NOT a hard upper bound).
    """
    summary = v1.refusal_summary(stats)
    lo_b = summary["n_eff_floor_B"]
    hi_b = summary["n_eff_adjusted_B"]
    tot = sum(stats.get(t, {}).get("total", 0) for t in TIERS)
    return {
        "acc_observed": summary["accuracy_observed"],
        "acc_adjusted": summary["accuracy_adjusted"],
        "lower_B": lo_b,
        "upper_B": hi_b,
        "band90_B": ([lo_b / LOFO_PI90, lo_b * LOFO_PI90] if lo_b > 0 else None),
        "refusal_rate": summary["refusal_rate"],
        "confidence": summary["confidence"],
        "n": tot,
    }


# ── Display ────────────────────────────────────────────────────
def clamp_label(b):
    """Format a size, marking anything past the open-cohort calibration ceiling."""
    if b > CALIB_MAX_B:
        return f">{v1.format_params(CALIB_MAX_B)} (~{v1.format_params(b)})"
    return v1.format_params(b)


def reliability(refusal_rate):
    """Confidence tier driven by refusal rate (matching v1.refusal_summary)."""
    if refusal_rate < 0.10:
        return "Reliable", "answers rather than refusing; elicitation well-constrained"
    if refusal_rate < 0.30:
        return "Caution", "refusals may deflate the observed-answer estimate"
    return "Low confidence", "heavy refusal — observed-answer estimate is a conservative floor"


def show(model_name, est, n_probes, split):
    lo, hi = est["lower_B"], est["upper_B"]
    lo_s, hi_s = v1.format_params(lo), v1.format_params(hi)
    tier, why = reliability(est["refusal_rate"])

    probes_line = f"{n_probes}  (split: {split})"
    refusal_line = f"{est['refusal_rate'] * 100:.1f}%   [{tier}]"
    est_line = f"~{lo_s} N_eff (floor; >1.6T extrap.)" if lo > CALIB_MAX_B else f"~{lo_s} N_eff (floor)"
    print()
    print(f"  ╔══════════════════════════════════════════════════════════╗")
    print(f"  ║  IKP v2 — refusal-aware & split-sensitivity estimate     ║")
    print(f"  ╠══════════════════════════════════════════════════════════╣")
    print(f"  ║  Model:    {model_name[:44]:44s}  ║")
    print(f"  ║  Probes:   {probes_line[:44]:44s}  ║")
    print(f"  ║  Estimate: {est_line[:44]:44s}  ║")
    print(f"  ║  Refusals: {refusal_line[:44]:44s}  ║")
    print(f"  ╚══════════════════════════════════════════════════════════╝")
    print()
    print(f"  Floor     {lo_s:>7s}  — from demonstrated correct answers; refusals scored 0.")
    print(f"                       Additional refusals can only lower this value.")
    print(f"  Soft ref  {hi_s:>7s}  — refusal-adjusted soft reference (imputes refusals at")
    print(f"                       attempted accuracy correct/(correct+wrong); missing-at-")
    print(f"                       random assumption, NOT a hard upper bound).")
    if est["band90_B"]:
        b_lo, b_hi = est["band90_B"]
        print(f"  90% band (unseen-family LOFO): {v1.format_params(b_lo)} – {v1.format_params(b_hi)}")
    print(f"  Confidence: {tier} — {why}.")
    if split != "all":
        print(f"  {DIM}Split note: '{split}' is a deterministic split-sensitivity subset of the "
              f"public repository, not a held-out contamination boundary.{RESET}")
    print()
    ratio = (hi / lo) if lo > 0 else float("inf")
    if ratio >= 1.5:
        print(f"  {BOLD}⚠ Wide refusal span ({ratio:.1f}×){RESET}: high refusal rate makes elicitation "
              f"ambiguous. Compare the observed-answer floor and soft reference")
        print(f"    separately from the unseen-family LOFO calibration band.")
    else:
        print(f"  {DIM}Tight refusal span: the model answers rather than refusing, so "
              f"refusal policy adds minimal ambiguity.{RESET}")
    print()


# ── Live run (thin wrapper over v1's query+judge) ──────────────
def run_live(args):
    probes = v1.load_probes(args.answer_keys)
    split = load_split()
    probes = filter_probes(probes, split, args.split)

    api_key = args.api_key or os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key and "openrouter" in args.api_base:
        print("Error: OPENROUTER_API_KEY not set.")
        sys.exit(1)
    judge_key = os.environ.get("OPENROUTER_API_KEY", api_key)
    if not judge_key:
        print("Error: OPENROUTER_API_KEY needed for the judge.")
        sys.exit(1)

    query_fn = v1.make_query_fn(args.api_base, api_key, args.model, args.thinking)
    judge_fn = v1.make_judge_fn(judge_key, args.answer_keys)

    print(f"\n  Scoring {args.model} on {len(probes)} clean probes (split: {args.split})...")
    from concurrent.futures import ThreadPoolExecutor, as_completed
    results = []

    def eval_one(p):
        resp = query_fn(p["question"])
        return {
            "probe_id": p.get("id", ""),
            "tier": p["tier"],
            "verdict": judge_fn(p["question"], p["answer"], resp),
        }

    workers = 1 if args.sequential else args.workers
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(eval_one, p) for p in probes]
        for f in as_completed(futures):
            results.append(f.result())

    est = robust_estimate(tier_stats_from_results(results))
    show(args.model, est, len(results), args.split)


# ── Offline re-score of a v1 or committed results file ─────────
def run_from_results(args):
    with open(args.from_results, encoding="utf-8") as f:
        data = json.load(f)
    results = filter_stored_records(data.get("results", []), args.split, args.answer_keys)
    model_name = data.get("model") or data.get("model_id") or data.get("model_name") or Path(args.from_results).stem
    if not results:
        print("  No matching clean-cohort probe records found.")
        sys.exit(1)
    est = robust_estimate(tier_stats_from_results(results))
    show(model_name, est, len(results), args.split)


def main():
    ap = argparse.ArgumentParser(
        description="IKP v2 — refusal-aware and split-sensitivity parameter estimation",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--model", "-m", help="Target model ID")
    ap.add_argument("--api-base", default="https://openrouter.ai/api/v1")
    ap.add_argument("--api-key")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--answer-keys", choices=v1.ANSWER_KEY_CHOICES, default="calibrated",
                    help="Answer keys for the judge (default: calibrated)")
    ap.add_argument("--split", choices=["all", "public", "private"], default="all",
                    help="Probe subset on the 1,311-probe clean cohort: 'all' (default) "
                         "or deterministic 'public'/'private' split-sensitivity halves")
    ap.add_argument("--workers", "-w", type=int, default=16)
    ap.add_argument("--sequential", "-s", action="store_true")
    ap.add_argument("--from-results", metavar="FILE",
                    help="Re-score a v1 --output or data/results/<model>.json file offline")
    args = ap.parse_args()

    if args.from_results:
        run_from_results(args)
    elif args.model:
        run_live(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
