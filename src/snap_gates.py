#!/usr/bin/env python3
"""Snap 1.3 blind per-complaint verification gates over Savant's candidate clusters.

For each candidate cluster:
  1. Takes Savant's cited complaints and an equal-sized random sample of
     non-cited control complaints from the same frozen corpus.
  2. Shuffles them into unlabeled slots (ITEM_01 .. ITEM_N) so Snap 1.3 does
     NOT know which complaints were cited by Savant and which are controls.
  3. Sends a single POST https://api.subq.ai/v1/systemone call (model
     "subq-snap-1.3") containing:
       - Cluster-level questions: coherence (choice), severity (choice),
         is_actionable_safety (noul).
       - Per-item blind questions: one `noul` question per ITEM_XX asking
         whether that complaint matches the claimed defect mechanism.
  4. Programmatically unblinds ITEM_XX -> cited vs control in Python to compute:
       - cited_match_rate  = fraction of cited complaints with noul >= 0.50
       - control_fp_rate   = fraction of random controls with noul >= 0.50
       - net_lift          = cited_match_rate - control_fp_rate
  5. Applies a sequential stopping rule:
       - CONFIRM_ALERT / REJECT_NOISE / REQUEST_SECOND_BATCH.
       - If REQUEST_SECOND_BATCH, draws a fresh non-overlapping control batch
         and finalizes to CONFIRM_ALERT, WATCHLIST, or REJECT_NOISE.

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
MATCH_THRESHOLD = 0.50

CRITICAL_SEVERITIES = {
    "FIRE_THERMAL",
    "BRAKE_STEERING",
    "RESTRAINT_AIRBAG",
    "LOSS_OF_MOTIVE_POWER",
    "DETACHMENT_ROAD_HAZARD",
    "UNINTENDED_MOVEMENT",
}

CLUSTER_QUESTIONS = {
    "coherence": {
        "type": "choice",
        "instructions": (
            "Given the candidate defect mechanism and the anonymized complaint items, "
            "classify whether the matching complaints reflect a genuine systemic defect "
            "mechanism (ignoring unrelated background control items)."
        ),
        "criteria": {
            "SYSTEMIC_MECHANISM": (
                "Multiple complaints share a coherent, recurring physical or "
                "software failure mechanism consistent with the claimed mechanism."
            ),
            "UNRELATED": (
                "The complaints are miscellaneous, unrelated issues with no "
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
    "severity": {
        "type": "choice",
        "instructions": (
            "Classify the worst plausible FMVSS-aligned safety consequence of the "
            "claimed mechanism based on the evidence in the matching complaints."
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
            "Assess whether the claimed defect mechanism represents an actionable "
            "safety defect warranting engineering investigation or recall screening."
        ),
        "criteria": {
            "true": "Actionable safety defect with coherent mechanism and safety consequence.",
            "false": "Not an actionable safety defect (noise, nuisance, or unsubstantiated).",
        },
    },
}


def snap_decide(state_text: str, questions: dict, timeout: int = 300) -> dict:
    """Call SubQ Snap 1.3 /v1/systemone endpoint with retry on transient errors."""
    key = os.environ.get("SUBQ_API_KEY")
    if not key:
        sys.exit("SUBQ_API_KEY not set in environment — cannot call SubQ API.")
    payload = {
        "model": MODEL,
        "state": state_text,
        "questions": questions,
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
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:400]
            if exc.code in (429, 502, 503, 504) and attempt < 4:
                time.sleep(3 * (attempt + 1))
                continue
            raise RuntimeError(f"Snap API HTTP {exc.code}: {err_body}") from exc
    raise RuntimeError("Snap API exhausted retries")


def trim_recent_lines(corpus: str, max_chars: int = 10_200_000) -> str:
    """Keep the most recent lines fitting within max_chars (0 = no limit)."""
    if max_chars <= 0 or len(corpus) <= max_chars:
        return corpus
    lines = corpus.splitlines()
    kept, total = [], 0
    for line in reversed(lines):
        if total + len(line) + 1 > max_chars and kept:
            break
        kept.append(line)
        total += len(line) + 1
    kept.reverse()
    return "\n".join(kept)


def parse_json_payload(text: str) -> dict:
    """Extract JSON object from raw model response text.

    Falls back to salvaging complete objects inside top-level arrays (such as
    ``safety_signals`` or ``nuisance_clusters``) when a response was truncated
    mid-entry due to ``max_tokens``.
    """
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in response text")

    end = text.rfind("}")
    if end >= start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    try:
        obj, _ = json.JSONDecoder().raw_decode(text, start)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    s = text[start:]
    stack: list[str] = []
    in_string = False
    escape = False
    candidates: list[tuple[int, str]] = []

    for i, ch in enumerate(s):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if not stack:
                break
            top = stack[-1]
            if (top == "{" and ch == "}") or (top == "[" and ch == "]"):
                stack.pop()
                if not stack:
                    candidates.append((i + 1, ""))
                elif stack == ["{", "["] and ch == "}":
                    candidates.append((i + 1, "]}"))
                elif stack == ["{"]:
                    candidates.append((i + 1, "}"))
            else:
                break

    for pos, closing in reversed(candidates):
        try:
            obj = json.loads(s[:pos] + closing)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    raise ValueError("Could not parse or recover a valid JSON object from response text")


def strip_complaint_id(line: str) -> str:
    """Strip leading C00xxx ID so Snap evaluates purely on timing/flags/narrative."""
    parts = line.split("|", 1)
    return parts[1] if len(parts) == 2 else line


def build_blind_batch(
    cluster: dict,
    cited_pairs: list[tuple[str, str]],
    control_pairs: list[tuple[str, str]],
    rng: random.Random,
) -> tuple[str, dict, list[dict]]:
    """Build blind shuffled ITEM_01..ITEM_N state and per-item noul questions."""
    tagged = [(cid, line, True) for cid, line in cited_pairs] + [
        (cid, line, False) for cid, line in control_pairs
    ]
    rng.shuffle(tagged)

    item_lines = []
    item_map = []
    questions = dict(CLUSTER_QUESTIONS)
    cluster_name = cluster.get("name", "")
    mechanism = cluster.get("mechanism_hypothesis", "")

    for idx, (cid, raw_line, is_cited) in enumerate(tagged, start=1):
        slot = f"ITEM_{idx:02d}"
        qkey = f"match_{slot.lower()}"
        item_lines.append(f"{slot} | {strip_complaint_id(raw_line)}")
        item_map.append({"slot": slot, "qkey": qkey, "id": cid, "is_cited": is_cited})
        questions[qkey] = {
            "type": "noul",
            "instructions": (
                f"Does {slot} describe a vehicle failure consistent with the claimed "
                f"defect mechanism ('{cluster_name}')?"
            ),
            "criteria": {
                "true": f"{slot} reports symptoms or failure mode matching the claimed mechanism.",
                "false": f"{slot} is an unrelated complaint or does not support the claimed mechanism.",
            },
        }

    state_text = (
        f"Claimed defect cluster: {cluster_name}\n"
        f"Claimed mechanism: {mechanism}\n\n"
        "Anonymized complaints (shuffled; evaluate each ITEM independently):\n"
        + "\n".join(item_lines)
    )
    return state_text, questions, item_map


def extract_gate_metrics(resp: dict, item_map: list[dict], threshold: float = MATCH_THRESHOLD) -> dict:
    """Compute programmatic blind precision/FPR/lift from Snap 1.3 per-item answers."""
    answers = resp.get("answers", {})
    coherence_ans = answers.get("coherence", {})
    severity_ans = answers.get("severity", {})
    actionable_ans = answers.get("is_actionable_safety", {})

    cited_probs = []
    control_probs = []
    item_scores = []
    for entry in item_map:
        prob = float(answers.get(entry["qkey"], {}).get("noul", 0.0))
        matched = prob >= threshold
        if entry["is_cited"]:
            cited_probs.append(prob)
        else:
            control_probs.append(prob)
        item_scores.append({
            "id": entry["id"],
            "is_cited": entry["is_cited"],
            "match_prob": round(prob, 4),
            "matched": matched,
        })

    cited_total = len(cited_probs)
    control_total = len(control_probs)
    cited_matched = sum(1 for p in cited_probs if p >= threshold)
    control_matched = sum(1 for p in control_probs if p >= threshold)

    cited_match_rate = cited_matched / cited_total if cited_total else 0.0
    control_fp_rate = control_matched / control_total if control_total else 0.0
    net_lift = cited_match_rate - control_fp_rate
    mean_cited_prob = sum(cited_probs) / cited_total if cited_total else 0.0
    mean_control_prob = sum(control_probs) / control_total if control_total else 0.0

    return {
        "coherence": coherence_ans.get("choice", "UNRELATED"),
        "coherence_confidence": coherence_ans.get("confidence"),
        "severity": severity_ans.get("choice", "NON_SAFETY"),
        "severity_confidence": severity_ans.get("confidence"),
        "is_actionable_safety": round(float(actionable_ans.get("noul", 0.0)), 4),
        "cited_total": cited_total,
        "cited_matched": cited_matched,
        "cited_match_rate": round(cited_match_rate, 4),
        "control_total": control_total,
        "control_matched": control_matched,
        "control_fp_rate": round(control_fp_rate, 4),
        "net_lift": round(net_lift, 4),
        "mean_cited_prob": round(mean_cited_prob, 4),
        "mean_control_prob": round(mean_control_prob, 4),
        # Backward-compatible alias equal to programmatic blind cited_match_rate
        "precision_norm": round(cited_match_rate, 4),
        "item_scores": item_scores,
    }


def stopping_rule(
    cited_match_rate: float,
    control_fp_rate: float,
    severity: str,
    coherence: str,
    actionable_prob: float,
) -> str:
    """Sequential stopping rule over programmatic blind Snap 1.3 metrics."""
    net_lift = cited_match_rate - control_fp_rate
    if (
        coherence in {"UNRELATED", "CRASH_OR_USER_ERROR", "COSMETIC_NUISANCE"}
        or severity == "NON_SAFETY"
        or cited_match_rate < 0.50
        or net_lift < 0.30
        or actionable_prob < 0.35
    ):
        return "REJECT_NOISE"
    if (
        coherence == "SYSTEMIC_MECHANISM"
        and severity in CRITICAL_SEVERITIES
        and cited_match_rate >= 0.80
        and control_fp_rate <= 0.15
        and net_lift >= 0.65
        and actionable_prob >= 0.75
    ):
        return "CONFIRM_ALERT"
    return "REQUEST_SECOND_BATCH"


def finalize_second_batch(batch1: dict, batch2: dict) -> str:
    """Finalize verdict after second-batch verification with fresh controls."""
    avg_cited = (batch1["cited_match_rate"] + batch2["cited_match_rate"]) / 2.0
    avg_fp = (batch1["control_fp_rate"] + batch2["control_fp_rate"]) / 2.0
    avg_lift = avg_cited - avg_fp
    avg_actionable = (batch1["is_actionable_safety"] + batch2["is_actionable_safety"]) / 2.0
    coherence2 = batch2["coherence"]
    severity2 = batch2["severity"]

    if (
        coherence2 in {"UNRELATED", "CRASH_OR_USER_ERROR", "COSMETIC_NUISANCE"}
        or severity2 == "NON_SAFETY"
        or avg_cited < 0.50
        or avg_lift < 0.30
        or avg_actionable < 0.35
    ):
        return "REJECT_NOISE"
    if (
        coherence2 == "SYSTEMIC_MECHANISM"
        and severity2 in CRITICAL_SEVERITIES
        and avg_cited >= 0.75
        and avg_fp <= 0.20
        and avg_lift >= 0.55
        and avg_actionable >= 0.70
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
    """Run blind per-complaint Snap 1.3 gates (with sequential second batch)."""
    cited_ids = [cid for cid in cluster.get("cited_ids", []) if cid in corpus_lines]
    cited_set = set(cited_ids)
    cited_pairs = [(cid, corpus_lines[cid]) for cid in cited_ids]

    pool_ids = [cid for cid in all_ids if cid not in cited_set] or list(all_ids)
    n_controls = min(max(len(cited_pairs), 5), len(pool_ids))

    # Batch 1
    rng1 = random.Random(seed_base + cluster_idx)
    ctrl1_ids = rng1.sample(pool_ids, n_controls)
    ctrl1_pairs = [(cid, corpus_lines[cid]) for cid in ctrl1_ids]
    ctx1, q1, map1 = build_blind_batch(cluster, cited_pairs, ctrl1_pairs, rng1)

    t0 = time.time()
    resp1 = snap_decide(ctx1, q1)
    b1_secs = time.time() - t0
    metrics1 = extract_gate_metrics(resp1, map1)
    rule1 = stopping_rule(
        metrics1["cited_match_rate"],
        metrics1["control_fp_rate"],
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
    final_metrics = {
        k: v for k, v in metrics1.items() if k != "item_scores"
    }

    if rule1 == "REQUEST_SECOND_BATCH":
        rng2 = random.Random(seed_base + 10000 + cluster_idx)
        remaining_pool = [cid for cid in pool_ids if cid not in set(ctrl1_ids)]
        if len(remaining_pool) < n_controls:
            remaining_pool = pool_ids
        ctrl2_ids = rng2.sample(remaining_pool, min(n_controls, len(remaining_pool)))
        ctrl2_pairs = [(cid, corpus_lines[cid]) for cid in ctrl2_ids]
        ctx2, q2, map2 = build_blind_batch(cluster, cited_pairs, ctrl2_pairs, rng2)

        t1 = time.time()
        resp2 = snap_decide(ctx2, q2)
        b2_secs = time.time() - t1
        metrics2 = extract_gate_metrics(resp2, map2)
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
                "stopping_rule": verdict,
                "usage": resp2.get("usage"),
            }
        )
        avg_cited = (metrics1["cited_match_rate"] + metrics2["cited_match_rate"]) / 2.0
        pooled_control_matched = metrics1["control_matched"] + metrics2["control_matched"]
        pooled_control_total = metrics1["control_total"] + metrics2["control_total"]
        pooled_fp = (
            pooled_control_matched / pooled_control_total
            if pooled_control_total
            else (metrics1["control_fp_rate"] + metrics2["control_fp_rate"]) / 2.0
        )
        avg_mean_cited_prob = (metrics1["mean_cited_prob"] + metrics2["mean_cited_prob"]) / 2.0
        avg_mean_control_prob = (metrics1["mean_control_prob"] + metrics2["mean_control_prob"]) / 2.0
        avg_actionable = (metrics1["is_actionable_safety"] + metrics2["is_actionable_safety"]) / 2.0
        cited_total = metrics2["cited_total"]
        final_metrics = {
            **{k: v for k, v in metrics2.items() if k != "item_scores"},
            "cited_matched": round(avg_cited * cited_total),
            "cited_match_rate": round(avg_cited, 4),
            "control_matched": pooled_control_matched,
            "control_total": pooled_control_total,
            "control_fp_rate": round(pooled_fp, 4),
            "net_lift": round(avg_cited - pooled_fp, 4),
            "mean_cited_prob": round(avg_mean_cited_prob, 4),
            "mean_control_prob": round(avg_mean_control_prob, 4),
            "is_actionable_safety": round(avg_actionable, 4),
            "precision_norm": round(avg_cited, 4),
        }

    return {
        "rank": cluster.get("rank"),
        "cluster": cluster.get("name", ""),
        "mechanism_hypothesis": cluster.get("mechanism_hypothesis", ""),
        "savant_severity_class": cluster.get("severity_class"),
        "cited_count": len(cited_ids),
        "verdict": verdict,
        "batches_run": len(batches),
        "seconds": round(total_secs, 3),
        "final_metrics": final_metrics,
        "batches": batches,
        "usage": merge_usage(usages),
    }


def main():
    parser = argparse.ArgumentParser(description="Run blind per-complaint Snap 1.3 gates on Savant candidate clusters.")
    parser.add_argument("campaign", help="NHTSA campaign ID (e.g. 25V092000)")
    parser.add_argument("--input", type=pathlib.Path, default=None)
    parser.add_argument("--output", type=pathlib.Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-chars",
        type=int,
        default=10_200_000,
        help="Max corpus characters to include from tail (0 = no limit)",
    )
    args = parser.parse_args()

    camp = args.campaign
    resp_path = args.input or (ROOT / "results" / f"{camp}_savant_response.txt")
    out_path = args.output or (ROOT / "results" / f"{camp}_snap_gates.json")

    data = parse_json_payload(resp_path.read_text(encoding="utf-8"))
    raw_corpus = (ROOT / "data/cases" / camp / "corpus.txt").read_text(encoding="utf-8", errors="replace")
    corpus = trim_recent_lines(raw_corpus, max_chars=args.max_chars)
    corpus_lines: dict[str, str] = {}
    for line in corpus.splitlines():
        if "|" in line:
            corpus_lines[line.split("|", 1)[0]] = line
    all_ids = list(corpus_lines.keys())

    t_all = time.time()
    results = []
    all_usages = []
    for idx, cluster in enumerate(data.get("safety_signals", []), start=1):
        res = evaluate_cluster(cluster, idx, corpus_lines, all_ids, seed_base=args.seed)
        results.append(res)
        all_usages.append(res["usage"])
        fm = res["final_metrics"]
        print(
            f"#{res['rank']} {res['cluster']} -> {res['verdict']} "
            f"(cited={fm['cited_matched']}/{fm['cited_total']} [{fm['cited_match_rate']:.0%}], "
            f"ctrl_fp={fm['control_matched']}/{fm['control_total']} [{fm['control_fp_rate']:.0%}], "
            f"lift={fm['net_lift']:+.2f}, sev={fm['severity']}, batches={res['batches_run']}, {res['seconds']:.2f}s)",
            flush=True,
        )

    summary = {
        "campaign": camp,
        "model": MODEL,
        "endpoint": API,
        "protocol": "blind_per_complaint_noul_with_random_controls",
        "match_threshold": MATCH_THRESHOLD,
        "total_clusters": len(results),
        "verdict_counts": {
            v: sum(1 for r in results if r["verdict"] == v)
            for v in ("CONFIRM_ALERT", "WATCHLIST", "REJECT_NOISE")
        },
        "total_seconds": round(time.time() - t_all, 3),
        "total_usage": merge_usage(all_usages),
        "clusters": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out_path} ({summary['verdict_counts']})", flush=True)


if __name__ == "__main__":
    main()
