#!/usr/bin/env python3
"""Score a discovery response (Savant or baseline) for one or all cases.

Checks:
  - cited local IDs exist in idmap
  - complaint DATEA <= freeze_date
  - affected-year share of citations
  - ODI component (scoring only) share
  - lead time in months vs recall_date and earliest_related_investigation_open

Writes structured JSON to results/<camp>_score.json (or --output),
and with --all writes results/benchmark_summary.json across all scored cases.

Usage:
  python src/score_case.py 26V448000
  python src/score_case.py 26V448000 --input results/26V448000_baseline_chunked.json
  python src/score_case.py --all
"""
import argparse
import datetime
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DAYS_PER_MONTH = 30.4375


def months_between(earlier_iso: str | None, later_iso: str | None) -> float | None:
    """Return approximate months from earlier_iso to later_iso."""
    if not earlier_iso or not later_iso:
        return None
    d1 = datetime.date.fromisoformat(earlier_iso[:10])
    d2 = datetime.date.fromisoformat(later_iso[:10])
    return round((d2 - d1).days / DAYS_PER_MONTH, 2)


def parse_json_payload(text: str) -> dict:
    """Extract JSON object from raw response text or JSON file.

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


def safe_rate(num: int, den: int) -> float:
    """Compute ratio rounded to 4 decimals, returning 0.0 when denominator is 0."""
    return round(num / den, 4) if den > 0 else 0.0


def score_one(
    camp: str,
    input_path: pathlib.Path | None = None,
    output_path: pathlib.Path | None = None,
    quiet: bool = False,
) -> dict:
    """Score one campaign and write results/<camp>_score.json."""
    case_dir = ROOT / "data" / "cases" / camp
    gt = json.loads((case_dir / "ground_truth.json").read_text(encoding="utf-8"))
    idmap = json.loads((case_dir / "idmap.json").read_text(encoding="utf-8"))

    resp_path = input_path or (ROOT / "results" / f"{camp}_savant_response.txt")
    data = parse_json_payload(resp_path.read_text(encoding="utf-8"))

    freeze_date = gt.get("freeze_date")
    recall_date = gt.get("recall_date")
    inv_open = gt.get("earliest_related_investigation_open")
    is_prospective = bool(gt.get("prospective"))
    recalled_yc = gt.get("recalled_year_top_components", {})
    affected_years = set(str(y) for y in gt.get("affected_years", []))
    top_component = (
        ""
        if is_prospective
        else (gt["component"][0].split(":")[0].strip() if gt.get("component") else "")
    )

    lead_vs_recall = months_between(freeze_date, recall_date)
    lead_vs_inv = months_between(freeze_date, inv_open)

    if not quiet:
        print(
            f"GROUND TRUTH {camp} ({gt.get('make')} {'/'.join(gt.get('models', []))}): "
            f"{gt.get('component')} years={sorted(affected_years)} "
            f"recall={recall_date} (lead={lead_vs_recall}m) "
            f"inv={inv_open} (lead={lead_vs_inv}m) freeze={freeze_date}"
        )
        print("DEFECT:", gt.get("defect_description", "")[:280], "\n")

    signals_out = []
    for s in data.get("safety_signals", []):
        cited = s.get("cited_ids", [])
        cited_count = len(cited)

        valid_ids = []
        pre_freeze_ids = []
        affected_year_ids = []
        top_comp_ids = []
        cited_complaints = []

        for cid in cited:
            entry = idmap.get(cid)
            if entry is None:
                cited_complaints.append({
                    "id": cid,
                    "valid": False,
                    "odino": None,
                    "datea": None,
                    "year": None,
                    "model": None,
                    "pre_freeze": False,
                    "affected_year": False,
                    "top_component": False,
                })
                continue

            valid_ids.append(cid)
            is_pre = bool(freeze_date and entry.get("datea", "") <= freeze_date)
            is_aff = str(entry.get("year", "")) in affected_years
            if is_prospective:
                if "unrecalled_as_of_freeze" in entry:
                    is_comp = bool(entry["unrecalled_as_of_freeze"])
                else:
                    yr_s = str(entry.get("year", ""))
                    is_comp = not any(
                        recalled_yc.get(f"{yr_s}|{x.split(':')[0].strip()}")
                        for x in entry.get("components_scoring_only", [])
                    )
            else:
                is_comp = any(
                    x.split(":")[0].strip() == top_component
                    for x in entry.get("components_scoring_only", [])
                ) if top_component else False

            if is_pre:
                pre_freeze_ids.append(cid)
            if is_aff:
                affected_year_ids.append(cid)
            if is_comp:
                top_comp_ids.append(cid)

            cited_complaints.append({
                "id": cid,
                "valid": True,
                "odino": entry.get("odino"),
                "datea": entry.get("datea"),
                "year": entry.get("year"),
                "model": entry.get("model"),
                "pre_freeze": is_pre,
                "affected_year": is_aff,
                "top_component": is_comp,
            })

        valid_count = len(valid_ids)
        pre_count = len(pre_freeze_ids)
        aff_count = len(affected_year_ids)
        comp_count = len(top_comp_ids)

        sig_record = {
            "rank": s.get("rank"),
            "name": s.get("name"),
            "severity_class": s.get("severity_class"),
            "est_size": s.get("est_size"),
            "confidence": s.get("confidence"),
            "mechanism_hypothesis": s.get("mechanism_hypothesis", ""),
            "cited_count": cited_count,
            "valid_id_count": valid_count,
            "valid_id_rate": safe_rate(valid_count, cited_count),
            "pre_freeze_count": pre_count,
            "pre_freeze_rate": safe_rate(pre_count, valid_count),
            "affected_year_count": aff_count,
            "affected_year_rate": safe_rate(aff_count, valid_count),
            "top_component_count": comp_count,
            "top_component_rate": safe_rate(comp_count, valid_count),
            "cited_complaints": cited_complaints,
        }
        signals_out.append(sig_record)

        if not quiet:
            print(
                f"#{s.get('rank')} {s.get('name')} [{s.get('severity_class')}] "
                f"est={s.get('est_size')} conf={s.get('confidence')}"
            )
            print(f"   mechanism: {s.get('mechanism_hypothesis', '')[:200]}")
            print(
                f"   cited {cited_count} valid {valid_count} ({sig_record['valid_id_rate']:.0%}) "
                f"pre-freeze {pre_count} ({sig_record['pre_freeze_rate']:.0%}) "
                f"affected-years {aff_count} ({sig_record['affected_year_rate']:.0%}) "
                f"top-component {comp_count} ({sig_record['top_component_rate']:.0%})"
            )

    nuisance_names = [n.get("name") for n in data.get("nuisance_clusters", [])]
    if not quiet:
        print("\nNUISANCE:", nuisance_names)

    total_cited = sum(sig["cited_count"] for sig in signals_out)
    total_valid = sum(sig["valid_id_count"] for sig in signals_out)
    total_pre = sum(sig["pre_freeze_count"] for sig in signals_out)
    total_aff = sum(sig["affected_year_count"] for sig in signals_out)
    total_comp = sum(sig["top_component_count"] for sig in signals_out)

    report = {
        "campaign": camp,
        "prospective": is_prospective,
        "make": gt.get("make"),
        "models": gt.get("models", []),
        "ground_truth_component": gt.get("component", []),
        "affected_years": gt.get("affected_years", []),
        "freeze_date": freeze_date,
        "earliest_related_investigation_open": inv_open,
        "recall_date": recall_date,
        "lead_time_months_vs_recall": lead_vs_recall,
        "lead_time_months_vs_inv": lead_vs_inv,
        "source_file": (
            resp_path.resolve().relative_to(ROOT).as_posix()
            if resp_path.resolve().is_relative_to(ROOT)
            else resp_path.name
        ),
        "total_signals": len(signals_out),
        "nuisance_clusters_count": len(nuisance_names),
        "nuisance_clusters": nuisance_names,
        "aggregate_verification": {
            "cited_count": total_cited,
            "valid_id_count": total_valid,
            "valid_id_rate": safe_rate(total_valid, total_cited),
            "pre_freeze_count": total_pre,
            "pre_freeze_rate": safe_rate(total_pre, total_valid),
            "affected_year_count": total_aff,
            "affected_year_rate": safe_rate(total_aff, total_valid),
            "top_component_count": total_comp,
            "top_component_rate": safe_rate(total_comp, total_valid),
        },
        "signals": signals_out,
    }

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    out_file = output_path or (out_dir / f"{camp}_score.json")
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not quiet:
        print(f"\nSaved {out_file}")
    return report


def build_benchmark_summary(reports: list[dict]) -> dict:
    """Aggregate metrics across all scored cases."""
    total_cases = len(reports)
    total_signals = sum(r["total_signals"] for r in reports)
    total_cited = sum(r["aggregate_verification"]["cited_count"] for r in reports)
    total_valid = sum(r["aggregate_verification"]["valid_id_count"] for r in reports)
    total_pre = sum(r["aggregate_verification"]["pre_freeze_count"] for r in reports)
    total_aff = sum(r["aggregate_verification"]["affected_year_count"] for r in reports)
    total_comp = sum(r["aggregate_verification"]["top_component_count"] for r in reports)

    recall_leads = [r["lead_time_months_vs_recall"] for r in reports if r["lead_time_months_vs_recall"] is not None]
    inv_leads = [r["lead_time_months_vs_inv"] for r in reports if r["lead_time_months_vs_inv"] is not None]

    best_comp_rates = [
        max((s["top_component_rate"] for s in r["signals"]), default=0.0)
        for r in reports
    ]
    best_aff_rates = [
        max((s["affected_year_rate"] for s in r["signals"]), default=0.0)
        for r in reports
    ]

    return {
        "total_cases_scored": total_cases,
        "campaigns": [r["campaign"] for r in reports],
        "total_signals": total_signals,
        "overall_verification": {
            "cited_count": total_cited,
            "valid_id_count": total_valid,
            "valid_id_rate": safe_rate(total_valid, total_cited),
            "pre_freeze_count": total_pre,
            "pre_freeze_rate": safe_rate(total_pre, total_valid),
            "affected_year_count": total_aff,
            "affected_year_rate": safe_rate(total_aff, total_valid),
            "top_component_count": total_comp,
            "top_component_rate": safe_rate(total_comp, total_valid),
        },
        "mean_lead_time_months_vs_recall": round(sum(recall_leads) / len(recall_leads), 2) if recall_leads else None,
        "mean_lead_time_months_vs_inv": round(sum(inv_leads) / len(inv_leads), 2) if inv_leads else None,
        "mean_best_signal_top_component_rate": round(sum(best_comp_rates) / len(best_comp_rates), 4) if best_comp_rates else 0.0,
        "mean_best_signal_affected_year_rate": round(sum(best_aff_rates) / len(best_aff_rates), 4) if best_aff_rates else 0.0,
        "cases": [
            {
                "campaign": r["campaign"],
                "make": r["make"],
                "models": r["models"],
                "freeze_date": r["freeze_date"],
                "recall_date": r["recall_date"],
                "earliest_related_investigation_open": r["earliest_related_investigation_open"],
                "lead_time_months_vs_recall": r["lead_time_months_vs_recall"],
                "lead_time_months_vs_inv": r["lead_time_months_vs_inv"],
                "total_signals": r["total_signals"],
                "aggregate_verification": r["aggregate_verification"],
            }
            for r in reports
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score RecallRadar discovery outputs.")
    parser.add_argument("campaign", nargs="?", help="Campaign ID, e.g. 26V448000")
    parser.add_argument("--input", help="Optional path to response file for single-case scoring")
    parser.add_argument("--output", help="Optional output JSON path for single-case scoring")
    parser.add_argument("--all", action="store_true", help="Score all cases with savant responses and write benchmark_summary.json")
    args = parser.parse_args()

    if args.all:
        cases_dir = ROOT / "data" / "cases"
        results_dir = ROOT / "results"
        campaigns = sorted(
            p.name for p in cases_dir.iterdir()
            if p.is_dir() and (results_dir / f"{p.name}_savant_response.txt").exists()
        )
        if not campaigns:
            sys.exit("No scored Savant response files found in results/*_savant_response.txt")
        reports = []
        for camp in campaigns:
            print(f"=== Scoring {camp} ===")
            reports.append(score_one(camp))
            print()
        backtest_reports = [r for r in reports if not r.get("prospective")]
        summary = build_benchmark_summary(backtest_reports)
        prospective_reports = [r for r in reports if r.get("prospective")]
        if prospective_reports:
            summary["prospective_cases"] = [
                {
                    "campaign": r["campaign"],
                    "make": r["make"],
                    "models": r["models"],
                    "freeze_date": r["freeze_date"],
                    "total_signals": r["total_signals"],
                    "aggregate_verification": r["aggregate_verification"],
                }
                for r in prospective_reports
            ]
        summary_path = results_dir / "benchmark_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Wrote {summary_path} ({len(backtest_reports)} backtest cases, {len(prospective_reports)} prospective)")
        return

    if not args.campaign:
        parser.error("Provide a campaign ID or --all")

    in_path = pathlib.Path(args.input) if args.input else None
    out_path = pathlib.Path(args.output) if args.output else None
    score_one(args.campaign, input_path=in_path, output_path=out_path)


if __name__ == "__main__":
    main()
