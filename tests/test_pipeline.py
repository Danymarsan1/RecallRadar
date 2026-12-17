#!/usr/bin/env python3
"""Offline unit tests for RecallRadar (no API key or NHTSA download required)."""
import json
import pathlib
import random
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import build_cases
import snap_gates
import score_case


class TestAntiLeakage(unittest.TestCase):
    def test_clean_narrative_scrubs_oem_aliases_and_telltales(self):
        raw = (
            "My 2021 Jeep Wrangler 4xe from Stellantis/FCA had a recall 25V741000 "
            "and I filed with NHTSA ODI after seeing a TSB."
        )
        cleaned = build_cases.clean_narrative(raw, "JEEP", ["GRAND CHEROKEE", "WRANGLER"])
        lower = cleaned.lower()
        for forbidden in ("jeep", "wrangler", "4xe", "stellantis", "fca", "recall", "nhtsa", "odi", "tsb", "25v741000"):
            self.assertNotIn(forbidden, lower)
        self.assertIn("PLATFORM", cleaned)
        self.assertIn("[removed]", cleaned)


class TestSnapBlindGating(unittest.TestCase):
    def test_blind_batch_hides_ids_and_computes_exact_metrics(self):
        cluster = {"name": "Steering loss", "mechanism_hypothesis": "EPS rack dropout"}
        cited = [("C00001", "C00001|T-4m|MY2023|12000mi|----|Steering assist died"),
                 ("C00002", "C00002|T-2m|MY2023|8000mi|----|Wheel locked at stop")]
        controls = [("C00900", "C00900|T-8m|MY2020|40000mi|----|Radio screen froze"),
                    ("C00901", "C00901|T-9m|MY2021|30000mi|----|Paint peeled on hood")]
        state, questions, item_map = snap_gates.build_blind_batch(cluster, cited, controls, random.Random(7))

        # Raw complaint IDs must not appear in the blind state
        for cid in ("C00001", "C00002", "C00900", "C00901"):
            self.assertNotIn(cid, state)
        self.assertEqual(len(item_map), 4)
        self.assertEqual(len(questions), 3 + 4)

        # Simulate perfect Snap separation: 2/2 cited matched, 0/2 controls matched
        fake_answers = {
            "coherence": {"choice": "SYSTEMIC_MECHANISM", "confidence": 0.95},
            "severity": {"choice": "BRAKE_STEERING", "confidence": 0.95},
            "is_actionable_safety": {"noul": 0.99},
        }
        for entry in item_map:
            fake_answers[entry["qkey"]] = {"noul": 0.95 if entry["is_cited"] else 0.05}

        metrics = snap_gates.extract_gate_metrics({"answers": fake_answers}, item_map)
        self.assertEqual(metrics["cited_matched"], 2)
        self.assertEqual(metrics["control_matched"], 0)
        self.assertAlmostEqual(metrics["cited_match_rate"], 1.0)
        self.assertAlmostEqual(metrics["control_fp_rate"], 0.0)
        self.assertAlmostEqual(metrics["net_lift"], 1.0)
        self.assertEqual(
            snap_gates.stopping_rule(
                metrics["cited_match_rate"],
                metrics["control_fp_rate"],
                metrics["severity"],
                metrics["coherence"],
                metrics["is_actionable_safety"],
            ),
            "CONFIRM_ALERT",
        )

    def test_stopping_rule_rejects_low_lift_noise(self):
        verdict = snap_gates.stopping_rule(
            cited_match_rate=0.40,
            control_fp_rate=0.30,
            severity="LOSS_OF_MOTIVE_POWER",
            coherence="SYSTEMIC_MECHANISM",
            actionable_prob=0.90,
        )
        self.assertEqual(verdict, "REJECT_NOISE")


class TestCommittedArtifacts(unittest.TestCase):
    def test_benchmark_summary_has_all_five_campaigns_and_100pct_valid_ids(self):
        summary_path = ROOT / "results" / "benchmark_summary.json"
        self.assertTrue(summary_path.exists())
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertEqual(summary["total_cases_scored"], 5)
        ov = summary["overall_verification"]
        self.assertEqual(ov["valid_id_count"], ov["cited_count"])
        self.assertEqual(ov["pre_freeze_count"], ov["cited_count"])
        self.assertGreater(ov["cited_count"], 500)


if __name__ == "__main__":
    unittest.main()
