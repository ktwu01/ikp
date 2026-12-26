"""End-to-end zero-API regression tests for IKP estimators, splits, and docs."""
import contextlib
import importlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

ikp = importlib.import_module("ikp_estimate")
ikp_v2 = importlib.import_module("ikp_estimate_v2")
ikp_budget = importlib.import_module("ikp_budget")
make_split = importlib.import_module("make_probe_split")
adv = importlib.import_module("17_adversarial_robustness")
val_v2 = importlib.import_module("18_v2_validation")
sandbag_exp = importlib.import_module("22_prompted_sandbagging_experiment")


class EstimatorEndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clean_probes = json.loads(
            (ROOT / "data/probes/final_probe_set_clean.json").read_text(encoding="utf-8")
        )
        cls.clean_ids = {p["id"] for p in cls.clean_probes}
        cls.split_manifest = json.loads(
            (ROOT / "data/probes/split_manifest_v2.json").read_text(encoding="utf-8")
        )
        cls.summary = {
            m["model"]: m
            for m in json.loads(
                (ROOT / "data/results/evaluation_summary.json").read_text(encoding="utf-8")
            )
        }
        cls.gpt41 = json.loads(
            (ROOT / "data/results/gpt-4.1.json").read_text(encoding="utf-8")
        )

    def test_all_entrypoints_use_clean_1311_probe_cohort(self):
        self.assertEqual(len(self.clean_probes), 1311)
        self.assertEqual({p["id"] for p in ikp.load_probes()}, self.clean_ids)
        self.assertEqual(ikp_v2.clean_probe_ids(), self.clean_ids)
        self.assertEqual(ikp_budget.FULL_PROBE_COUNT, 1311)
        self.assertEqual(self.split_manifest["n_probes"], 1311)
        self.assertEqual(set(self.split_manifest["assignment"]), self.clean_ids)

    def test_split_manifest_is_deterministic_and_tier_balanced(self):
        rebuilt = make_split.build_split(self.clean_probes, 0.5, "ikp-v2")
        self.assertEqual(rebuilt, self.split_manifest["assignment"])
        for tier in ("T1", "T2", "T3", "T4", "T5", "T6", "T7"):
            t_ids = [p["id"] for p in self.clean_probes if p["tier"] == tier]
            n_pub = sum(1 for pid in t_ids if rebuilt[pid] == "public")
            n_prv = sum(1 for pid in t_ids if rebuilt[pid] == "private")
            self.assertLessEqual(abs(n_pub - n_prv), 1, tier)

    def test_v1_and_v2_produce_identical_estimates_on_committed_models(self):
        for model_stem in ("gpt-4.1", "claude-opus-4", "deepseek-v3"):
            raw = json.loads(
                (ROOT / f"data/results/{model_stem}.json").read_text(encoding="utf-8")
            )
            filtered = ikp_v2.filter_stored_records(raw["results"], which="all")
            self.assertEqual(
                len(filtered),
                sum(s["total"] for s in self.summary[model_stem]["tier_stats"].values()),
            )

            stats = ikp_v2.tier_stats_from_results(filtered)
            v1_ref = ikp.refusal_summary(stats)
            v2_est = ikp_v2.robust_estimate(stats)

            # Both must reproduce evaluation_summary.json accuracy & match each other bit-for-bit.
            self.assertAlmostEqual(
                v1_ref["accuracy_observed"], self.summary[model_stem]["accuracy"], places=12
            )
            self.assertEqual(v1_ref["accuracy_observed"], v2_est["acc_observed"])
            self.assertEqual(v1_ref["accuracy_adjusted"], v2_est["acc_adjusted"])
            self.assertEqual(v1_ref["n_eff_floor_B"], v2_est["lower_B"])
            self.assertEqual(v1_ref["n_eff_adjusted_B"], v2_est["upper_B"])
            self.assertEqual(v1_ref["refusal_rate"], v2_est["refusal_rate"])
            self.assertEqual(v1_ref["confidence"], v2_est["confidence"])
            self.assertEqual(
                v2_est["band90_B"],
                [v1_ref["n_eff_floor_B"] / ikp.LOFO_PI90, v1_ref["n_eff_floor_B"] * ikp.LOFO_PI90],
            )

    def test_missing_calibration_artifact_raises_clear_error_without_silent_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing_effective_params.json"
            for loader in (
                ikp.load_effective_params_artifact,
                ikp._load_calibration,
                ikp._load_lofo_band,
                adv.load_calibration,
                val_v2.load_calibration,
            ):
                with self.assertRaises(RuntimeError):
                    loader(missing)

    def test_show_calibration_references_match_committed_results(self):
        for model_name, acc, desc in ikp.CALIBRATION_REFERENCES:
            self.assertIn(model_name, self.summary)
            self.assertAlmostEqual(acc, self.summary[model_name]["accuracy"], places=3)
            self.assertIn("true", desc)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ikp.display_calibration()
        out = buf.getvalue()
        self.assertIn("unseen-family (LOFO)", out)
        self.assertNotIn("new-vendor", out)

    def test_readme_gpt41_example_matches_committed_result(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        filtered = ikp_v2.filter_stored_records(self.gpt41["results"], which="all")
        stats = ikp_v2.tier_stats_from_results(filtered)
        ref = ikp.refusal_summary(stats)
        self.assertIn("Probes:    1311", readme)
        self.assertIn(f"{ref['accuracy_observed']:.1%}", readme)
        self.assertIn(f"raw {self.gpt41['raw_accuracy']:.1%}", readme)
        self.assertIn(ikp.format_params(ref["n_eff_floor_B"]), readme)
        self.assertNotIn("new-vendor LOFO", readme)
        self.assertNotIn("gaming-resistant estimator", readme)

    def test_docs_and_cli_drop_public_split_contamination_claims(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            est = ikp_v2.robust_estimate(
                ikp_v2.tier_stats_from_results(
                    ikp_v2.filter_stored_records(self.gpt41["results"], which="private")
                )
            )
            ikp_v2.show("openai/gpt-4.1", est, est["n"], "private")
        cli_out = buf.getvalue()
        self.assertIn("Soft ref", cli_out)
        self.assertIn("unseen-family LOFO", cli_out)
        self.assertIn("not a held-out contamination boundary", cli_out)
        self.assertNotIn("gaming-resistant", cli_out.lower())

        for rel in ("PARAM_POLICY.md", "IKP_V2.md", "scripts/ikp_estimate_v2.py"):
            txt = (ROOT / rel).read_text(encoding="utf-8").lower()
            self.assertNotIn("contamination-resistant", txt, rel)
            self.assertNotIn("private half is not in any training set", txt, rel)

    def test_prompted_sandbagging_offline_smoke(self):
        res = sandbag_exp.run_offline_smoke()
        self.assertLess(res["sandbag_2x"]["n_eff_floor_B"], res["baseline"]["n_eff_floor_B"])
        self.assertGreater(res["sandbag_2x"]["refusal_rate"], res["baseline"]["refusal_rate"])
        self.assertGreater(res["deprobe"]["n_eff_floor_B"], res["baseline"]["n_eff_floor_B"])
        self.assertEqual(res["deprobe"]["refusal_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
