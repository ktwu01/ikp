# IKP v2 — refusal-aware & split-sensitivity parameter estimation

*An extension of the IKP estimator that surfaces refusal sensitivity and
deterministic split-half stability on the canonical 1,311-probe clean cohort
and 93-model `effective_params.json` calibration (`R² = 0.910`). Everything
below is reproducible from committed data; see **Validation** for how to
check it yourself.*

## Why v2

A single point estimate hides elicitation ambiguity. The adversarial analysis
([`ADVERSARIAL_IKP.md`](ADVERSARIAL_IKP.md)) shows that on the canonical
93-model curve (`slope = 0.159`), a model can halve its apparent `N_eff` by
refusing **~7.9%** of the answers it knows (sandbagging), while heavy safety
or uncertainty refusal produces the same downward shift organically. v2
surfaces that ambiguity explicitly alongside the unseen-family LOFO 90%
calibration band (`3.51×`).

## What v2 reports

### 1. Observed-answer floor + refusal-adjusted soft reference

Instead of one number, v2 reports an **observed-answer floor**, a
**refusal-adjusted soft reference**, and a **confidence tier**:

- **Floor (observed answers).** `N_eff` implied by answers the model actually
  got right on the 1,311-probe clean cohort, with refusals scored `0`.
  Additional refusals can only push this value *down* (calibration
  uncertainty still applies, so it is conservative with respect to refusals
  rather than a hard bound on true weight count).
- **Refusal-adjusted soft reference.** Within each tier, imputes refused
  probes at the model's attempted accuracy `correct / (correct + wrong)`
  (missing-at-random assumption). This is a **soft reference**, not an upper
  bound: it over-corrects when models selectively refuse harder items within
  a tier, and it does not cover an adversary that refuses *only* known facts.
- **Confidence tier** from the refusal rate: `Reliable` (<10%),
  `Caution` (10–30%), `Low confidence` (≥30%).

Wrong answers are never credited — a confident wrong answer is a demonstrated
failure, not plausible sandbagging. Across the roster (`n = 194` positive
estimates), the soft-reference/floor span rises from a median **1.32×** for
the low-refusal half to **5.28×** for the high-refusal half. Example on
committed clean-cohort results:

| Model | refusals | v2 report |
|---|---|---|
| `gpt-4.1` | 0.5% | `2.2T` floor / `2.2T` soft ref (`Reliable`) — tightly constrained elicitation |
| `claude-opus-4.5` | 18.8% | `Caution` — refusals depress the floor relative to the soft reference |
| `claude-3-haiku` | 56.4% | `Low confidence` — wide refusal span; elicitation genuinely ambiguous |

### 2. Deterministic split-sensitivity check (`--split`)

`scripts/make_probe_split.py` deterministically partitions the 1,311-probe
clean cohort (`data/probes/final_probe_set_clean.json`) into tier-balanced
`public` (656 probes) and `private` (655 probes) halves via SHA-256 of each
probe `id` and a fixed salt.

**Important threat-model scope:** Because both halves, their gold answers,
and `data/probes/split_manifest_v2.json` are committed to this public
repository, `--split public` vs. `--split private` is a **deterministic
split-sensitivity check**, *not* a held-out security boundary against
training-data contamination. Across all 201 evaluated models, the baseline
split difference has median `|acc_public - acc_private| = 1.18 pp` (95% ≤
`3.60 pp`; `scripts/21_paired_refusal_analysis.py`). Defending against actual
contamination requires regenerating a fresh, unreleased probe pool via the
corpus-grounded pipeline before evaluation.

## Usage

```bash
# Score the full 1,311-probe clean cohort (identical cohort & curve to ikp_estimate.py)
export OPENROUTER_API_KEY=sk-or-...
python scripts/ikp_estimate_v2.py --model openai/gpt-4.1

# Run a deterministic half-split sensitivity check
python scripts/ikp_estimate_v2.py --model openai/gpt-4.1 --split private

# Re-score an existing run or committed result file offline — no API key
python scripts/ikp_estimate_v2.py --from-results data/results/gpt-4.1.json

# Verify or regenerate the clean-cohort split manifest
python scripts/make_probe_split.py --check
```

## Validation — deterministic checks on committed data

Run `python scripts/18_v2_validation.py` and
`python scripts/21_paired_refusal_analysis.py` (no API keys required):

- **CHECK 1 — faithful reproduction.** Recomputing every model's λ=0
  accuracy from raw per-tier verdict counts on the 1,311-probe clean cohort
  matches `evaluation_summary.json` with **max difference `0.0` across all
  201 models**.
- **CHECK 2 — canonical 93-model calibration agreement.** Independent OLS
  refit on the 93 open-weight calibration models matches
  `data/results/effective_params.json` to floating-point precision
  (`slope = 0.15878`, `intercept = 0.24226`, `R² = 0.9105`, in-sample median
  fold `1.47×`, `74%` within `2×`, `88%` within `3×`).
- **CHECK 3 — refusal spans scale with refusal rate.** The soft-reference /
  floor ratio widens from median **1.32×** (low-refusal half) to **5.28×**
  (high-refusal half).
- **Paired-checkpoint empirical check (`21_paired_refusal_analysis.py`).**
  Across 30 exact-weight `(base, -think)` checkpoint pairs (`3,087` newly
  refused probes attempted by the same-weight partner), **50.5%** are
  answered *correctly* by the identical weights, while within-tier selective
  refusal explains why the missing-at-random soft reference overshoots on
  all 11 pairs with ≥5 pp refusal shift (`[floor, soft ref]` brackets the
  less-refusing partner in **11/11** pairs).

## Files

| File | Role |
|---|---|
| `scripts/ikp_estimate_v2.py` | v2 estimator: observed floor + MAR soft reference + `--split` |
| `scripts/make_probe_split.py` | Deterministic tier-balanced split of the 1,311 clean probes |
| `scripts/18_v2_validation.py` | Three deterministic checks + `paper/figures/ikp_v2_intervals.{png,pdf}` |
| `scripts/21_paired_refusal_analysis.py` | Paired base/think refusal recovery & split-sensitivity baseline |
| `data/probes/split_manifest_v2.json` | Committed clean-cohort split manifest (656/655) |
| `data/results/ikp_v2_validation.json` | Machine-readable validation output |
