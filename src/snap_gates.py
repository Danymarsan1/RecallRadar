#!/usr/bin/env python3
"""Snap 1.3 gates over Savant's candidate safety clusters.

For each cluster:
  - Gate 1 (coherence): cited complaints mixed with random controls ->
    SYSTEMIC_MECHANISM / UNRELATED / CRASH_OR_USER_ERROR / COSMETIC_NUISANCE
  - Gate 2 (precision): 0..4 score normalized to 0.0..1.0
  - Gate 3 (severity): FMVSS-aligned severity class or NON_SAFETY
  - Gate 4 (is_actionable_safety): noul probability [0.0..1.0]
  - Sequential stopping rule: CONFIRM_ALERT / REJECT_NOISE / REQUEST_SECOND_BATCH.
    If REQUEST_SECOND_BATCH, samples a fresh set of random controls (different
    seed), re-evaluates via Snap 1.3, and finalizes to CONFIRM_ALERT, WATCHLIST,
    or REJECT_NOISE.

Calls POST https://api.subq.ai/v1/systemone with model "subq-snap-1.3".
Reads SUBQ_API_KEY only from environment.
Saves structured results to results/<camp>_snap_gates.json.
"""
import argparse
import json
import os
import pathlib
import random
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
API = "https://api.subq.ai/v1/systemone"
MODEL = "subq-snap-1.3"

CRITICAL_SEVERITIES = {
    "FIRE_THERMAL",
    "BRAKE_STEERING",
    "RESTRAINT_AIRBAG",
    "LOSS_OF_MOTIVE_POWER",
    "DETACHMENT_ROAD_HAZARD",
    "UNINTENDED_MOVEMENT",
}

QUESTIONS = {
    "coherence": {
        "type": "choice",
        "instructions": (
            "Given the mixed set of vehicle complaints (some cited for a candidate "
            "defect cluster, some random controls) and the claimed mechanism, classify "
            "whether the cited complaints reflect a genuine systemic defect mechanism."
        ),
        "criteria": {
            "SYSTEMIC_MECHANISM": (
                "Multiple cited complaints share a coherent, recurring physical or "
                "software failure mechanism consistent with the claimed mechanism."
            ),
            "UNRELATED": (
                "The cited complaints are miscellaneous, unrelated issues with no "
                "shared underlying failure mechanism."
            ),
            "CRASH_OR_USER_ERROR": (
                "The complaints primarily describe driver error, external collision "
                "damage, aftermarket modification, or normal maintenance neglect."
            ),
            "COSMETIC_NUISANCE": (
                "The complaints describe minor cosmetic, trim, rattle, comfort, or "
                "infotainment annoyances without safety impact."
            ),
        },
    },
    "precision": {
        "type": "score",
        "instructions": (
            "Estimate the fraction of the non-control (cited) complaints in the "
            "context that genuinely match the claimed defect mechanism."
        ),
        "criteria": [
            "0% - none match",
            "25% - few match",
            "50% - about half match",
            "75% - most match",
            "100% - nearly all match",
        ],
    },
    "severity": {
        "type": "choice",
        "instructions": (
            "Classify the worst plausible FMVSS-aligned safety consequence of the "
            "claimed mechanism based on the evidence in the complaints."
        ),
        "criteria": {
            "FIRE_THERMAL": "Vehicle fire, smoke, melting, battery thermal runaway, or fuel leak ignition risk.",
            "BRAKE_STEERING": "Loss or degradation of braking or steering control while driving.",
            "RESTRAINT_AIRBAG": "Airbag non-deployment/inadvertent deployment, seat belt, or occupant restraint failure.",
            "LOSS_OF_MOTIVE_POWER": "Sudden stalling, shutdown, or loss of propulsion at speed or in traffic.",
            "DETACHMENT_ROAD_HAZARD": "Exterior/structural component detaching in motion and creating a road hazard.",
            "UNINTENDED_MOVEMENT": "Unintended acceleration, rollaway, or unexpected vehicle movement.",
            "OTHER_SAFETY": "Other safety-related defect not in the categories above.",
            "NON_SAFETY": "No credible safety risk; purely cosmetic, comfort, or convenience issue.",
        },
    },
    "is_actionable_safety": {
        "type": "noul",
        "instructions": (
            "Assess whether this cluster represents an actionable safety defect "
            "warranting engineering investigation or recall screening."
        ),
        "criteria": {
            "true": "Actionable safety defect with coherent mechanism and safety consequence.",
            "false": "Not an actionable safety defect (noise, nuisance, or unsubstantiated).",
        },
    },
}


def snap_decide(state_text: str, questions: dict | None = None, timeout: int = 300) -> dict:
    """Call SubQ Snap 1.3 /v1/systemone endpoint."""
    key = os.environ.get("SUBQ_API_KEY")
    if not key:
        sys.exit("SUBQ_API_KEY not set in environment — cannot call SubQ API.")
    payload = {
        "model": MODEL,
        "state": state_text,
        "questions": questions or QUESTIONS,
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        API,
        data=body,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Snap API HTTP {exc.code}: {err_body}") from exc


def parse_json_payload(text: str) -> dict:
    """Extract JSON object from raw model response text."""
    start = text.index("{")
    end = text.rindex("}") + 1
    return json.loads(text[start:end])


def build_context(cluster: dict, cited_lines: list[str], control_lines: list[str], rng: random.Random) -> str:
    """Build mixed cited + control complaint context for Snap 1.3."""
    mixed = list(cited_lines) + list(control_lines)
    rng.shuffle(mixed)
    return (
        "Complaints (some belong to the candidate defect cluster, some are random controls):\n"
        + "\n".join(mixed)
        + f"\n\nCluster name: {cluster.get('name', '')}"
        + f"\nClaimed mechanism: {cluster.get('mechanism_hypothesis', '')}"
    )


def extract_gate_metrics(resp: dict) -> dict:
    """Extract normalized metrics from Snap 1.3 response."""
    answers = resp.get("answers", {})
    coherence_ans = answers.get("coherence", {})
    precision_ans = answers.get("precision", {})
    severity_ans = answers.get("severity", {})
    actionable_ans = answers.get("is_actionable_safety", {})

    raw_score = float(precision_ans.get("score", 0.0))
    precision_norm = max(0.0, min(1.0, raw_score / 4.0))
    coherence = coherence_ans.get("choice", "UNRELATED")
    severity = severity_ans.get("choice", "NON_SAFETY")
    actionable_prob = float(actionable_ans.get("noul", 0.0))

    return {
        "coherence": coherence,
        "coherence_confidence": coherence_ans.get("confidence"),
        "coherence_probabilities": coherence_ans.get("probabilities"),
        "precision_raw_score": raw_score,
        "precision_norm": round(precision_norm, 4),
        "precision_confidence": precision_ans.get("confidence"),
        "severity": severity,
        "severity_confidence": severity_ans.get("confidence"),
        "severity_probabilities": severity_ans.get("probabilities"),
        "is_actionable_safety": round(actionable_prob, 4),
    }


def stopping_rule(
    precision_norm: float,
    severity: str,
    coherence: str,
    actionable_prob: float,
) -> str:
    """Sequential stopping rule for Gate 1-4 outputs."""
    if (
        coherence in {"UNRELATED", "CRASH_OR_USER_ERROR", "COSMETIC_NUISANCE"}
        or severity == "NON_SAFETY"
        or precision_norm < 0.35
        or actionable_prob < 0.25
    ):
        return "REJECT_NOISE"
    if (
        coherence == "SYSTEMIC_MECHANISM"
        and severity in CRITICAL_SEVERITIES
        and precision_norm >= 0.80
        and actionable_prob >= 0.70
    ):
        return "CONFIRM_ALERT"
    return "REQUEST_SECOND_BATCH"


def finalize_second_batch(batch1: dict, batch2: dict) -> str:
    """Finalize verdict after second-batch verification."""
    avg_precision = (batch1["precision_norm"] + batch2["precision_norm"]) / 2.0
    avg_actionable = (batch1["is_actionable_safety"] + batch2["is_actionable_safety"]) / 2.0
    coherence2 = batch2["coherence"]
    severity2 = batch2["severity"]

    if (
        coherence2 in {"UNRELATED", "CRASH_OR_USER_ERROR", "COSMETIC_NUISANCE"}
        or severity2 == "NON_SAFETY"
        or avg_precision < 0.35
        or avg_actionable < 0.30
    ):
        return "REJECT_NOISE"
    if (
        coherence2 == "SYSTEMIC_MECHANISM"
        and severity2 in CRITICAL_SEVERITIES
        and avg_precision >= 0.70
        and avg_actionable >= 0.65
    ):
        return "CONFIRM_ALERT"
    return "WATCHLIST"


def merge_usage(usages: list[dict | None]) -> dict:
    """Sum numeric fields across API usage dicts."""
    totals: dict[str, float | int] = {}
    for u in usages:
        if not isinstance(u, dict):
            continue
        for k, v in u.items():
            if isinstance(v, (int, float)):
                totals[k] = totals.get(k, 0) + v
    return totals


def evaluate_cluster(
    cluster: dict,
    cluster_idx: int,
    corpus_lines: dict[str, str],
    all_ids: list[str],
    seed_base: int = 42,
) -> dict:
    """Run Snap 1.3 gates (with optional second-batch verification) on one cluster."""
    cited_ids = [cid for cid in cluster.get("cited_ids", []) if cid in corpus_lines]
    cited_set = set(cited_ids)
    cited_lines = [corpus_lines[cid] for cid in cited_ids]

    pool_ids = [cid for cid in all_ids if cid not in cited_set]
    if not pool_ids:
        pool_ids = list(all_ids)
    n_controls = min(max(len(cited_lines), 5), len(pool_ids))

    # Batch 1
    rng1 = random.Random(seed_base + cluster_idx)
    ctrl1_ids = rng1.sample(pool_ids, n_controls)
    ctrl1_lines = [corpus_lines[cid] for cid in ctrl1_ids]
    ctx1 = build_context(cluster, cited_lines, ctrl1_lines, rng1)

    t0 = time.time()
    resp1 = snap_decide(ctx1)
    b1_secs = time.time() - t0
    metrics1 = extract_gate_metrics(resp1)
    rule1 = stopping_rule(
        metrics1["precision_norm"],
        metrics1["severity"],
        metrics1["coherence"],
        metrics1["is_actionable_safety"],
    )

    usages = [resp1.get("usage")]
    batches = [
        {
            "batch": 1,
            "seed": seed_base + cluster_idx,
            "control_ids": ctrl1_ids,
            "seconds": round(b1_secs, 3),
            "metrics": metrics1,
            "stopping_rule": rule1,
            "usage": resp1.get("usage"),
        }
    ]

    verdict = rule1
    total_secs = b1_secs

    if rule1 == "REQUEST_SECOND_BATCH":
        rng2 = random.Random(seed_base + 10000 + cluster_idx)
        remaining_pool = [cid for cid in pool_ids if cid not in set(ctrl1_ids)]
        if len(remaining_pool) < n_controls:
            remaining_pool = pool_ids
        ctrl2_ids = rng2.sample(remaining_pool, min(n_controls, len(remaining_pool)))
        ctrl2_lines = [corpus_lines[cid] for cid in ctrl2_ids]
        ctx2 = build_context(cluster, cited_lines, ctrl2_lines, rng2)

        t1 = time.time()
        resp2 = snap_decide(ctx2)
        b2_secs = time.time() - t1
        metrics2 = extract_gate_metrics(resp2)
        rule2 = stopping_rule(
            metrics2["precision_norm"],
            metrics2["severity"],
            metrics2["coherence"],
            metrics2["is_actionable_safety"],
        )
        verdict = finalize_second_batch(metrics1, metrics2)
        total_secs += b2_secs
        usages.append(resp2.get("usage"))
        batches.append(
            {
                "batch": 2,
                "seed": seed_base + 10000 + cluster_idx,
                "control_ids": ctrl2_ids,
                "seconds": round(b2_secs, 3),
                "metrics": metrics2,
                "stopping_rule": rule2,
                "usage": resp2.get("usage"),
            }
        )

    final_metrics = batches[-1]["metrics"]
    return {
        "rank": cluster.get("rank"),
        "cluster": cluster.get("name"),
        "savant_severity_class": cluster.get("severity_class"),
        "cited_count": len(cited_ids),
        "verdict": verdict,
        "second_batch_triggered": len(batches) > 1,
        "final_metrics": final_metrics,
        "batches": batches,
        "seconds": round(total_secs, 3),
        "usage": merge_usage(usages),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Snap 1.3 verification gates on a case.")
    parser.add_argument("campaign", help="Campaign ID, e.g. 26V448000")
    parser.add_argument(
        "--input",
        help="Optional path to discovery response JSON/txt (defaults to results/<camp>_savant_response.txt)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base random seed for control sampling")
    args = parser.parse_args()

    camp = args.campaign
    resp_path = pathlib.Path(args.input) if args.input else (ROOT / "results" / f"{camp}_savant_response.txt")
    data = parse_json_payload(resp_path.read_text(encoding="utf-8"))

    corpus_lines: dict[str, str] = {}
    corpus_path = ROOT / "data" / "cases" / camp / "corpus.txt"
    for line in corpus_path.read_text(encoding="utf-8").splitlines():
        if "|" in line:
            cid = line.split("|", 1)[0]
            corpus_lines[cid] = line
    all_ids = list(corpus_lines.keys())

    t_all = time.time()
    results = []
    all_usages = []
    for idx, cluster in enumerate(data.get("safety_signals", [])):
        res = evaluate_cluster(cluster, idx, corpus_lines, all_ids, seed_base=args.seed)
        results.append(res)
        all_usages.append(res["usage"])
        fm = res["final_metrics"]
        print(
            f"#{res.get('rank')} {res['cluster']} -> {res['verdict']} "
            f"(coherence={fm['coherence']}, prec={fm['precision_norm']:.2f}, "
            f"sev={fm['severity']}, noul={fm['is_actionable_safety']:.2f}, "
            f"batches={len(res['batches'])}, {res['seconds']:.2f}s)"
        )

    output = {
        "campaign": camp,
        "model": MODEL,
        "input_file": str(resp_path),
        "total_seconds": round(time.time() - t_all, 3),
        "total_usage": merge_usage(all_usages),
        "summary": {
            "total_clusters": len(results),
            "CONFIRM_ALERT": sum(1 for r in results if r["verdict"] == "CONFIRM_ALERT"),
            "WATCHLIST": sum(1 for r in results if r["verdict"] == "WATCHLIST"),
            "REJECT_NOISE": sum(1 for r in results if r["verdict"] == "REJECT_NOISE"),
        },
        "clusters": results,
    }

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"{camp}_snap_gates.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
