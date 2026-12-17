#!/usr/bin/env python3
"""Offline unit tests for RecallRadar (no API key or NHTSA download required)."""
import json
import pathlib
import random
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import baseline_chunked
import build_cases
import export_web_data
import run_case
import score_case
import snap_gates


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

    def test_clean_narrative_scrubs_plurals_and_preserves_possessives(self):
        ford_text = "Many Fords, Explorers, and Focuses fail; my Explorer's roof rail flew off."
        ford_clean = build_cases.clean_narrative(ford_text, "FORD", ["EXPLORER", "FOCUS"])
        for forbidden in ("ford", "explorer", "focus"):
            self.assertNotIn(forbidden, ford_clean.lower())
        self.assertIn("PLATFORM's", ford_clean)

        jeep_text = "Multiple Jeeps, Wranglers, and Cherokees stalled in traffic."
        jeep_clean = build_cases.clean_narrative(jeep_text, "JEEP", ["GRAND CHEROKEE", "WRANGLER"])
        for forbidden in ("jeep", "wrangler", "cherokee"):
            self.assertNotIn(forbidden, jeep_clean.lower())

        tesla_text = "Several Teslas lost steering power assist."
        tesla_clean = build_cases.clean_narrative(tesla_text, "TESLA", ["MODEL 3", "MODEL Y"])
        self.assertNotIn("tesla", tesla_clean.lower())
        self.assertIn("PLATFORM", tesla_clean)

        ram_text = "Older Rams and 1500 trucks had rear axle leaks."
        ram_clean = build_cases.clean_narrative(ram_text, "RAM", ["1500"])
        self.assertNotIn("ram", ram_clean.lower())
        self.assertNotIn("1500", ram_clean)
        self.assertIn("PLATFORM", ram_clean)


class TestJsonRecoveryAndTrimming(unittest.TestCase):
    def test_parse_json_payload_recovers_truncated_signals(self):
        truncated = (
            '```json\n'
            '{"nuisance_clusters": [{"name": "Rattle", "est_size": 20}], '
            '"safety_signals": ['
            '{"rank": 1, "name": "Steering lock", "cited_ids": ["C00001", "C00002"]}, '
            '{"rank": 2, "name": "Brake loss", "cited_ids": ["C00003"]}, '
            '{"rank": 3, "name": "Truncated mid-signal", "cited_ids": ["C000'
        )
        for mod in (score_case, snap_gates, baseline_chunked):
            recovered = mod.parse_json_payload(truncated)
            self.assertEqual(len(recovered["nuisance_clusters"]), 1)
            self.assertEqual(len(recovered["safety_signals"]), 2)
            self.assertEqual([s["rank"] for s in recovered["safety_signals"]], [1, 2])
            self.assertEqual(recovered["safety_signals"][0]["name"], "Steering lock")
            self.assertEqual(recovered["safety_signals"][1]["name"], "Brake loss")

    def test_parse_json_payload_raises_when_unrecoverable(self):
        for bad in ("no json at all", '{"safety_signals": [{"rank": 1, "name": "unclosed'):
            for mod in (score_case, snap_gates, baseline_chunked):
                with self.assertRaises(ValueError):
                    mod.parse_json_payload(bad)

    def test_trim_recent_lines_preserves_tail_and_supports_unlimited(self):
        corpus = "\n".join(f"C{i:05d}|T-{10 - i}m|MY2023|1000mi|----|Narrative {i}" for i in range(1, 6))
        for mod in (run_case, snap_gates, baseline_chunked):
            self.assertEqual(mod.trim_recent_lines(corpus, max_chars=0), corpus)
            trimmed = mod.trim_recent_lines(corpus, max_chars=95)
            lines = trimmed.splitlines()
            self.assertEqual(len(lines), 2)
            self.assertTrue(lines[0].startswith("C00004|"))
            self.assertTrue(lines[1].startswith("C00005|"))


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

    def test_two_batch_sequential_gate_pools_control_counts(self):
        cited_ids = [f"C{i:05d}" for i in range(1, 6)]
        control_ids = [f"C{i:05d}" for i in range(100, 120)]
        corpus_lines = {
            cid: f"{cid}|T-2m|MY2023|10000mi|----|Steering rack locked up"
            for cid in cited_ids
        }
        for cid in control_ids:
            corpus_lines[cid] = f"{cid}|T-8m|MY2020|40000mi|----|Infotainment lag"
        all_ids = list(corpus_lines.keys())
        cluster = {
            "rank": 1,
            "name": "Steering loss",
            "mechanism_hypothesis": "EPS dropout while driving",
            "severity_class": "BRAKE_STEERING",
            "cited_ids": cited_ids,
        }

        call_num = 0

        def fake_snap_decide(state_text, questions, timeout=300):
            nonlocal call_num
            call_num += 1
            # Identify which ITEM_XX lines correspond to cited vs control narratives
            item_is_cited = {}
            for line in state_text.splitlines():
                if line.startswith("ITEM_"):
                    slot = line.split("|", 1)[0].strip()
                    item_is_cited[f"match_{slot.lower()}"] = "Steering rack locked up" in line

            answers = {
                "coherence": {"choice": "SYSTEMIC_MECHANISM", "confidence": 0.99},
                "severity": {"choice": "BRAKE_STEERING", "confidence": 0.98},
                "is_actionable_safety": {"noul": 0.98},
            }
            ctrl_fp_budget = 1 if call_num == 1 else 0  # Batch 1: 1/5 (20% > 15% -> 2nd batch); Batch 2: 0/5 -> 1/10 (10%)
            for qkey, is_cited in item_is_cited.items():
                if is_cited:
                    answers[qkey] = {"noul": 0.96}
                elif ctrl_fp_budget > 0:
                    answers[qkey] = {"noul": 0.85}
                    ctrl_fp_budget -= 1
                else:
                    answers[qkey] = {"noul": 0.02}
            return {"answers": answers, "usage": {"input_tokens": 500, "output_tokens": 0}}

        with mock.patch.object(snap_gates, "snap_decide", side_effect=fake_snap_decide):
            res = snap_gates.evaluate_cluster(cluster, 1, corpus_lines, all_ids, seed_base=42)

        self.assertEqual(res["batches_run"], 2)
        self.assertEqual(res["batches"][0]["stopping_rule"], "REQUEST_SECOND_BATCH")
        self.assertEqual(res["verdict"], "CONFIRM_ALERT")
        fm = res["final_metrics"]
        self.assertEqual(fm["cited_matched"], 5)
        self.assertEqual(fm["cited_total"], 5)
        self.assertEqual(fm["control_matched"], 1)
        self.assertEqual(fm["control_total"], 10)
        self.assertAlmostEqual(fm["control_fp_rate"], fm["control_matched"] / fm["control_total"], places=4)
        self.assertAlmostEqual(fm["net_lift"], fm["cited_match_rate"] - fm["control_fp_rate"], places=4)
        # Ensure non-overlapping control IDs across batch 1 and batch 2
        self.assertTrue(set(res["batches"][0]["control_ids"]).isdisjoint(res["batches"][1]["control_ids"]))


class TestScoringAndBaseline(unittest.TestCase):
    def test_months_between_and_score_one(self):
        self.assertAlmostEqual(score_case.months_between("2024-08-14", "2025-02-14"), 6.05, places=2)
        self.assertIsNone(score_case.months_between(None, "2025-02-14"))
        self.assertIsNone(score_case.months_between("2024-08-14", None))

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = pathlib.Path(tmpdir) / "25V092000_score_test.json"
            report = score_case.score_one("25V092000", output_path=out_path, quiet=True)
            self.assertTrue(out_path.exists())
            self.assertEqual(report["campaign"], "25V092000")
            self.assertEqual(report["total_signals"], 10)
            self.assertAlmostEqual(report["lead_time_months_vs_recall"], 6.05, places=2)
            self.assertEqual(report["aggregate_verification"]["valid_id_rate"], 1.0)
            self.assertEqual(report["aggregate_verification"]["pre_freeze_rate"], 1.0)
            self.assertEqual(report["signals"][0]["top_component_count"], 13)
            self.assertEqual(report["signals"][0]["top_component_rate"], 1.0)

    def test_baseline_cluster_pure_python(self):
        records = []
        for i in range(24):
            if i % 2 == 0:
                narr = "steering wheel locked power steering assist failed suddenly while turning"
            else:
                narr = "battery thermal runaway smoke flames fire under hood while parked"
            records.append({"id": f"C{i + 1:05d}", "narrative": narr})

        labels, cluster_terms, cluster_top_indices = baseline_chunked.cluster_pure_python(
            records, n_clusters=2, seed=42
        )
        self.assertEqual(len(labels), len(records))
        self.assertEqual(len(cluster_terms), 2)
        self.assertEqual(len(cluster_top_indices), 2)
        self.assertEqual(len(set(labels)), 2)
        even_labels = {labels[i] for i in range(0, len(records), 2)}
        odd_labels = {labels[i] for i in range(1, len(records), 2)}
        self.assertEqual(len(even_labels), 1)
        self.assertEqual(len(odd_labels), 1)
        self.assertNotEqual(even_labels, odd_labels)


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

    def test_export_web_data_build_export_populates_snap_summary_and_pooled_controls(self):
        exported = export_web_data.build_export()
        self.assertEqual(len(exported["cases"]), 6)
        by_camp = {c["campaign"]: c for c in exported["cases"]}
        tesla = by_camp["25V092000"]

        self.assertTrue(tesla["snap_run"]["verdict_counts"])
        self.assertEqual(tesla["snap_run"]["verdict_counts"], tesla["snap_run"]["summary"])
        self.assertEqual(tesla["snap_run"]["verdict_counts"]["CONFIRM_ALERT"], 7)

        rank1 = tesla["savant"]["signals"][0]
        self.assertEqual(rank1["rank"], 1)
        self.assertEqual(rank1["valid_id_count"], 13)
        self.assertEqual(rank1["pre_freeze_count"], 13)
        self.assertEqual(rank1["affected_year_count"], 7)
        self.assertEqual(rank1["top_component_count"], 13)
        self.assertEqual(rank1["snap"]["batches_run"], 2)
        self.assertEqual(rank1["snap"]["control_matched"], 2)
        self.assertEqual(rank1["snap"]["control_total"], 26)
        self.assertAlmostEqual(rank1["snap"]["control_fp_rate"], 2 / 26, places=4)

        live = by_camp["LIVE2026"]
        self.assertTrue(live["prospective"])
        self.assertEqual(live["savant"]["aggregate_verification"]["valid_id_rate"], 1.0)
        self.assertEqual(live["savant"]["aggregate_verification"]["cited_count"], 130)
        live_r1 = live["savant"]["signals"][0]
        self.assertEqual(live_r1["snap"]["verdict"], "CONFIRM_ALERT")
        self.assertAlmostEqual(live_r1["snap"]["net_lift"], 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
