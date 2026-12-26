# scripts/

## Public entrypoints — use these

| Script | Purpose |
|---|---|
| `ikp_estimate.py` | Score one model against the 1,311-probe clean cohort and print an estimated `N_eff` + refusal floor/soft reference + unseen-family LOFO band. See `../TOOLKIT.md`. |
| `ikp_estimate_v2.py` | Refusal-aware & split-sensitivity estimate on the 1,311-probe clean cohort (`--split {all,public,private}`, `--from-results`). See `../IKP_V2.md`. |
| `ikp_budget.py` | Estimate the $ cost of a 1,311-probe run before spending a token (no API key). See `../TOOLKIT.md`. |
| `make_probe_split.py` | Generate the deterministic tier-balanced `public`/`private` split-sensitivity manifest on `final_probe_set_clean.json`. |
| `run_all_models.py` | Batch-score every model in `configs/all_models.json` (idempotent, resumable). |
| `run_evaluation.py` | Score a single model by name; called from `run_all_models.py` but runnable standalone. |

## Dataset pipeline (numbered, reproducible)

Run in order if you want to regenerate the probe set and re-score every
model from scratch. Most users never need to run these — the data
already ships in `data/`.

| Stage | Script | Output |
|---|---|---|
| Probe gen (T1–T4) | `01_generate_probes.py`, `01b_generate_t6_t7.py` | Tier candidates |
| Calibration eval | `02_run_calibration.py` | Per-calibration-model raw answers |
| Calibration fit | `03_fit_calibration.py` | `data/calibration/calibration_fit.json` |
| Target eval | `04_run_targets.py` | Per-target-model raw answers |
| Chinese probes | `08_chinese_probes.py` | Chinese-language subset |
| Researcher probes | `09_researcher_probes.py` | T4–T7 researcher subset |
| Web-grounded | `10_web_grounded_probes.py` | Web-frequency grounded probes |
| Corpus-grounded | `11_corpus_grounded_t5t7.py` | T5–T7 corpus-grounded probes |
| Fingerprint probes | `12_fingerprint_probes.py` | Extended-phrasing subset for §D |
| Distillation det. | `13_distillation_detection.py` | Early fingerprint analysis |
| Fingerprinting | `14_comprehensive_fingerprinting.py` | Fig 9 + `results/tables/fp_*.tex` (committed outputs predate the PR #11 answer normalisation; see the script docstring) |
| Densing analysis | `15_densing_law_analysis.py` | `data/densing_analysis_data.csv` + appendix stats |
| Dataset assembly | `assemble_final_dataset.py` | `data/probes/final_probe_set_v8.json` |
| Metadata | `add_release_dates.py` | Augments `configs/all_models.json` |

## Analysis / post-hoc

| Script | Purpose |
|---|---|
| `analyze_results.py` | Aggregates per-tier accuracy, builds `data/results/evaluation_summary.json`, fits scaling curves. |
| `loo_cv_analysis.py` | Leave-one-out CV + writes Fig 7 (`paper/figures/fig7_loo_validation.pdf`). |
| `17_adversarial_robustness.py` | Quantifies how cheaply a black-box operator can game its IKP estimate (sandbagging vs. contamination) across the 201-model roster on the canonical 93-model calibration; writes `data/results/adversarial_ikp.json` + `paper/figures/adversarial_ikp.{png,pdf}`. Findings in `../ADVERSARIAL_IKP.md`. |
| `18_v2_validation.py` | Validates IKP v2 against `effective_params.json`: reproduces recorded accuracy (0 diff across 201 models), verifies exact 93-model calibration agreement, and checks refusal-span behavior. Writes `data/results/ikp_v2_validation.json` + `paper/figures/ikp_v2_intervals.{png,pdf}`. |
| `19_effective_params.py` | Issue #5 accuracy/interpretability harness: leave-one-family-out CV (the honest band for unseen model families), per-model knowledge-density ledger ρ = N_eff/N_true, and the continuous MoE exponent γ-fit with bootstrap CI. Deterministic across `PYTHONHASHSEED`, no API calls. Writes `data/results/effective_params.json`. Policy in `../PARAM_POLICY.md`. |
| `20_single_token_complementarity.py` | Joins IKP knowledge fingerprints to Bruckner's released single-token JSD matrix by exact model ID; writes `results/single_token_complementarity.json` and the appendix table. Requires the Zenodo artifact from DOI `10.5281/zenodo.21278557` and verifies the source matrix against its pinned SHA-256. |
| `21_paired_refusal_analysis.py` | Probe-level empirical refusal-shift & split-sensitivity analysis across 30 exact-weight `(base, -think)` pairs (3,087 refusal transitions), known-size open heavy refusers, and the 201-model 656/655 split baseline. Deterministic, no API calls. Writes `data/results/paired_refusal_analysis.json`. |
| `22_prompted_sandbagging_experiment.py` | Controlled baseline / prompted-sandbagging / anti-refusal deprobing runner on OpenRouter using the canonical Gemini 3 Flash Preview judge (`--offline-smoke` for zero-API verification). |
| `show_progress.py` | Quick text progress dump across `data/results/`. |

## legacy/

Older one-off scripts from earlier dataset iterations, batch retries,
and superseded analyses. None are required to reproduce any figure or
table in the paper; they are kept for audit/reference. `PROJECT_ROOT`
in every file under `legacy/` is written as `.parent.parent.parent`
(three `..`), so the scripts still find `data/`, `configs/`, `src/`,
etc. after the move.
