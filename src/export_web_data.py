"""Export RecallRadar benchmark results and cited complaint excerpts for the web dashboard.

Reads:
  - data/cases/summary.json
  - results/<camp>_savant_raw.json (optional)
  - results/<camp>_score.json (optional)
  - results/<camp>_snap_gates.json (optional)
  - results/<camp>_baseline_tfidf_score.json (optional)
  - results/<camp>_baseline_chunked_score.json (optional)
  - data/cases/<camp>/corpus.txt (only for cited complaint IDs)

Writes:
  - web/data/benchmark.json
  - web/data/benchmark.js (sets window.RECALLRADAR_DATA = {...};)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CASES_DIR = ROOT / "data" / "cases"
RESULTS_DIR = ROOT / "results"
WEB_DATA_DIR = ROOT / "web" / "data"

MAX_NARRATIVE_CHARS = 380


def _load_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _collect_cited_ids(*score_objs: dict[str, Any] | None) -> set[str]:
    cited: set[str] = set()
    for obj in score_objs:
        if not obj:
            continue
        for sig in obj.get("signals", []):
            for c in sig.get("cited_complaints", []):
                cid = c.get("id")
                if cid:
                    cited.add(cid)
    return cited


def _extract_corpus_excerpts(corpus_path: Path, wanted_ids: set[str]) -> dict[str, dict[str, str]]:
    """Extract metadata and narrative excerpts for cited complaint IDs."""
    excerpts: dict[str, dict[str, str]] = {}
    if not wanted_ids or not corpus_path.exists():
        return excerpts

    with corpus_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("|", 5)
            if len(parts) < 6:
                continue
            cid, rel_time, model_year, mileage, flags, narrative = parts
            if cid not in wanted_ids:
                continue
            clean = " ".join(narrative.split())
            truncated = len(clean) > MAX_NARRATIVE_CHARS
            if truncated:
                clean = clean[: MAX_NARRATIVE_CHARS - 1].rstrip() + "…"
            excerpts[cid] = {
                "rel_time": rel_time,
                "model_year": model_year,
                "mileage": mileage,
                "flags": flags,
                "narrative": clean,
                "truncated": truncated,
            }
            if len(excerpts) == len(wanted_ids):
                break
    return excerpts


def _compact_score(score_obj: dict[str, Any] | None, snap_obj: dict[str, Any] | None = None) -> dict[str, Any] | None:
    if not score_obj:
        return None

    snap_by_rank: dict[int, dict[str, Any]] = {}
    if snap_obj:
        for cl in snap_obj.get("clusters", []):
            r = cl.get("rank")
            if r is not None:
                snap_by_rank[int(r)] = cl

    signals_out = []
    for sig in score_obj.get("signals", []):
        rank = sig.get("rank")
        snap_cl = snap_by_rank.get(int(rank)) if rank is not None else None
        snap_payload = None
        if snap_cl:
            fm = snap_cl.get("final_metrics", {})
            batches_run = int(snap_cl.get("batches_run", 1))
            batches = snap_cl.get("batches") or []
            if batches_run > 1 and batches:
                control_matched = sum(
                    int(b.get("metrics", {}).get("control_matched") or 0) for b in batches
                )
                control_total = sum(
                    int(b.get("metrics", {}).get("control_total") or 0) for b in batches
                )
            else:
                control_matched = int(fm.get("control_matched") or 0)
                control_total = int(fm.get("control_total") or 0)
            control_fp_rate = (
                round(control_matched / control_total, 4)
                if batches_run > 1 and batches and control_total > 0
                else round(float(fm.get("control_fp_rate") or 0.0), 4)
            )
            snap_payload = {
                "verdict": snap_cl.get("verdict"),
                "batches_run": batches_run,
                "second_batch_triggered": batches_run > 1,
                "coherence": fm.get("coherence"),
                "coherence_confidence": round(float(fm.get("coherence_confidence") or 0.0), 4),
                "cited_matched": int(fm.get("cited_matched") or 0),
                "cited_total": int(fm.get("cited_total") or 0),
                "cited_match_rate": round(float(fm.get("cited_match_rate") or 0.0), 4),
                "control_matched": control_matched,
                "control_total": control_total,
                "control_fp_rate": control_fp_rate,
                "net_lift": round(float(fm.get("net_lift") or 0.0), 4),
                "precision_norm": round(float(fm.get("precision_norm") or 0.0), 4),
                "severity": fm.get("severity"),
                "severity_confidence": round(float(fm.get("severity_confidence") or 0.0), 4),
                "is_actionable_safety": round(float(fm.get("is_actionable_safety") or 0.0), 4),
                "seconds": round(float(snap_cl.get("seconds") or 0.0), 3),
            }

        signals_out.append(
            {
                "rank": rank,
                "name": sig.get("name"),
                "severity_class": sig.get("severity_class"),
                "est_size": sig.get("est_size"),
                "confidence": sig.get("confidence"),
                "mechanism_hypothesis": sig.get("mechanism_hypothesis"),
                "cited_count": sig.get("cited_count"),
                "valid_id_count": sig.get("valid_id_count"),
                "valid_id_rate": sig.get("valid_id_rate"),
                "pre_freeze_count": sig.get("pre_freeze_count"),
                "pre_freeze_rate": sig.get("pre_freeze_rate"),
                "affected_year_count": sig.get("affected_year_count"),
                "affected_year_rate": sig.get("affected_year_rate"),
                "top_component_count": sig.get("top_component_count"),
                "top_component_rate": sig.get("top_component_rate"),
                "cited_complaints": sig.get("cited_complaints", []),
                "snap": snap_payload,
            }
        )

    return {
        "total_signals": score_obj.get("total_signals"),
        "nuisance_clusters_count": score_obj.get("nuisance_clusters_count"),
        "nuisance_clusters": score_obj.get("nuisance_clusters", []),
        "aggregate_verification": score_obj.get("aggregate_verification", {}),
        "lead_time_months_vs_recall": score_obj.get("lead_time_months_vs_recall"),
        "lead_time_months_vs_inv": score_obj.get("lead_time_months_vs_inv"),
        "signals": signals_out,
    }


def _compact_raw(raw_obj: dict[str, Any] | None) -> dict[str, Any] | None:
    if not raw_obj:
        return None
    usage = raw_obj.get("usage", {})
    return {
        "model": raw_obj.get("model"),
        "seconds": round(float(raw_obj.get("seconds", 0.0)), 1),
        "reasoning_effort": raw_obj.get("reasoning_effort"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
    }


def _compact_snap_summary(snap_obj: dict[str, Any] | None) -> dict[str, Any] | None:
    if not snap_obj:
        return None
    verdict_counts = snap_obj.get("verdict_counts") or snap_obj.get("summary") or {}
    return {
        "model": snap_obj.get("model"),
        "total_seconds": round(float(snap_obj.get("total_seconds", 0.0)), 2),
        "input_tokens": snap_obj.get("total_usage", {}).get("input_tokens"),
        "verdict_counts": verdict_counts,
        "summary": verdict_counts,
    }


def build_export() -> dict[str, Any]:
    summary_path = CASES_DIR / "summary.json"
    cases_summary = _load_json(summary_path)
    if not cases_summary:
        raise FileNotFoundError(f"Missing {summary_path}")

    # Preferred display order: Tesla 25V092000 first, historical backtests, then LIVE2026 prospective watchlist
    order = {"25V092000": 0, "25V741000": 1, "26V448000": 2, "26V369000": 3, "26V495000": 4, "LIVE2026": 5}
    cases_summary.sort(key=lambda c: order.get(c["campaign"], 99))

    cases_out = []
    for case in cases_summary:
        camp = case["campaign"]
        savant_raw = _load_json(RESULTS_DIR / f"{camp}_savant_raw.json")
        savant_score = _load_json(RESULTS_DIR / f"{camp}_score.json")
        snap_gates = _load_json(RESULTS_DIR / f"{camp}_snap_gates.json")
        tfidf_score = _load_json(RESULTS_DIR / f"{camp}_baseline_tfidf_score.json")
        chunked_score = _load_json(RESULTS_DIR / f"{camp}_baseline_chunked_score.json")

        wanted_ids = _collect_cited_ids(savant_score, tfidf_score, chunked_score)
        excerpts = _extract_corpus_excerpts(CASES_DIR / camp / "corpus.txt", wanted_ids)

        cases_out.append(
            {
                "campaign": camp,
                "prospective": bool(case.get("prospective")),
                "make": case.get("make"),
                "models": case.get("models", []),
                "alias": case.get("alias"),
                "affected_years": case.get("affected_years", []),
                "component": case.get("component", []),
                "units": case.get("units"),
                "recall_date": case.get("recall_date"),
                "earliest_related_investigation_open": case.get("earliest_related_investigation_open"),
                "related_investigations": case.get("related_investigations", []),
                "freeze_date": case.get("freeze_date"),
                "defect_description": case.get("defect_description", "").strip(),
                "consequence": case.get("consequence", "").strip(),
                "complaints_in_corpus": case.get("complaints_in_corpus"),
                "corpus_date_range": case.get("corpus_date_range", []),
                "corpus_est_tokens": case.get("corpus_est_tokens"),
                "in_corpus_affected_years": case.get("in_corpus_affected_years"),
                "in_corpus_top_component_scoring_only": case.get("in_corpus_top_component_scoring_only"),
                "savant_run": _compact_raw(savant_raw),
                "snap_run": _compact_snap_summary(snap_gates),
                "savant": _compact_score(savant_score, snap_gates),
                "baseline_tfidf": _compact_score(tfidf_score),
                "baseline_chunked": _compact_score(chunked_score),
                "complaints": excerpts,
            }
        )

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cases": cases_out,
    }


def main() -> None:
    payload = build_export()
    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)

    json_path = WEB_DATA_DIR / "benchmark.json"
    js_path = WEB_DATA_DIR / "benchmark.js"

    compact_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    json_path.write_text(compact_json, encoding="utf-8")
    js_path.write_text(f"window.RECALLRADAR_DATA = {compact_json};\n", encoding="utf-8")

    print(f"Exported {len(payload['cases'])} cases -> {json_path} & {js_path}")
    for c in payload["cases"]:
        status = "savant+snap" if c["savant"] and c["snap_run"] else ("savant" if c["savant"] else "baseline-only")
        print(f"  {c['campaign']} ({c['make']} {'/'.join(c['models'])}): {status}, {len(c['complaints'])} cited narratives")


if __name__ == "__main__":
    main()
