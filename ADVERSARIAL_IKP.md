# Adversarial robustness of IKP

*A companion analysis to Incompressible Knowledge Probes (IKP). Reproduce
with `python scripts/17_adversarial_robustness.py` and
`python scripts/21_paired_refusal_analysis.py`.*

IKP estimates a black-box model's effective knowledge size (`N_eff`) from its
factual accuracy on the 1,311-probe clean cohort. An estimator is only
decision-useful if we understand how cheaply the party being measured can
move it. This note quantifies both directions of gaming on the canonical
93-model calibration (`data/results/effective_params.json`, `slope = 0.15878`,
`intercept = 0.24226`, `R² = 0.910`, `λ = 0`) across all 201 evaluated models,
and pairs the threat-model bounds with probe-level empirical measurements on
30 exact-weight `(base, -think)` checkpoint pairs.

## Threat model

A model *operator* controls what the API returns and wants to misreport
scale. Two attacks:

- **Sandbagging (appear smaller).** Return "I don't know" on a fraction `p`
  of questions the model actually knows (strategic underperformance; van der
  Weij et al., [arXiv:2406.07358](https://arxiv.org/abs/2406.07358)).
  Motivations: evade capability-disclosure or scaling-based thresholds, hide
  a teacher/distillation lineage, or understate compute.
- **Contamination (appear larger).** Having seen the probe set, convert a
  fraction `q` of otherwise-wrong/refused answers into correct ones (rote
  memorization / benchmark leakage). Motivation: market a small model as
  frontier-scale.

Because IKP scores `accuracy = mean_tier(correct/total)`, uniform sandbagging
scales accuracy by `(1 − p)` and the induced size shift has a closed form:

```
Δ log10(N_eff) = − accuracy · p / slope        (slope = 0.15878 at λ=0)
```

## Result 1 — sandbagging is cheap, and *cheaper* the bigger you are

On the canonical 93-model curve, making a model look **2× smaller** requires
suppressing a roster-wide median of **~7.9%** (`7.85%`) of the answers it
knows; looking **5× smaller** requires **~18.2%**. Because `p = log10(k) ·
slope / accuracy`, the fractional suppression needed falls monotonically with
accuracy (and therefore with scale):

| IKP-estimated `N_eff` | suppress to look 2× smaller |
|---|---|
| ~1 B (`acc ≈ 24%`) | ~20% |
| ~10 B (`acc ≈ 40%`) | ~12% |
| ~300 B (`acc ≈ 64%`) | ~7.5% |
| frontier (`>2 T`, `acc ≈ 77–86%`) | ~5.6–6.2% |

![Sandbagging cost vs. scale](paper/figures/adversarial_ikp.png)

**Empirical validation on exact-weight checkpoint pairs.** Beyond algebraic
re-scoring, `scripts/21_paired_refusal_analysis.py` examines 30 `(base,
-think)` pairs that share identical model weights (`78,660` paired clean
probe verdicts). Across `3,087` instances where the more refusal-conservative
mode refuses an item that its same-weight partner attempts, **50.5%
(`1,558 / 3,087`) are answered correctly by the identical weights** — direct
behavioral proof that refusal shifts hide stored parametric knowledge. On
1.6T `deepseek-v4-pro`, a `+25.5 pp` refusal shift lowers observed `N_eff`
by **12.2×** (`2.21T → 181B`) without changing a single weight.

## Result 2 — inflation is possible but needs probe-set access

Making a model look **2× larger** requires converting a median of **~12.4%**
of its non-correct answers to correct — which requires *prior access to the
probe answers* and is bounded by the accuracy ceiling (`100%`), leaving
frontier models little headroom to inflate.

## Defenses and honest reporting

1. **Unreleased regenerated probe pools (against contamination).** Because
   all 1,400/1,311 probes, gold answers, and `split_manifest_v2.json` in this
   repository are public, the committed `public`/`private` split is a
   deterministic **split-sensitivity diagnostic** (baseline median
   `|Δacc| = 1.18 pp`, 95% ≤ `3.60 pp`), *not* a security boundary. Actual
   contamination defense requires running the Wikidata/OpenAlex pipeline to
   draw a fresh, unreleased entity pool prior to evaluation.
2. **Observed floor + refusal-adjusted soft reference (against silent
   refusal deflation).** Both `ikp_estimate.py` and `ikp_estimate_v2.py`
   report the observed-answer floor alongside a missing-at-random
   refusal-adjusted **soft reference** (`correct / (correct + wrong)` within
   each tier) and a refusal confidence tier (`Reliable` / `Caution` /
   `Low confidence`), kept separate from the `3.51×` unseen-family LOFO 90%
   calibration band. Across all 11 base/think pairs with ≥5 pp refusal shift,
   `[floor, soft reference]` brackets the less-refusing partner's score
   (`11/11`), while the soft reference overshoots (median `4.71×` in `N_eff`)
   because natural refusals concentrate on harder items even within a tier.
3. **Cross-checking against orthogonal signals.** Combining IKP knowledge
   fingerprints with single-token output distributions (`scripts/20_single_token_complementarity.py`)
   or inference-economics latency bounds constrains active and total capacity
   through channels that refusals alone cannot spoof.
