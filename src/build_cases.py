#!/usr/bin/env python3
"""RecallRadar data pipeline.

Downloads are official NHTSA flat files (tab-separated, no header):
  FLAT_CMPL.zip          consumer complaints
  FLAT_RCL_POST_2010.zip recalls
  FLAT_INV.zip           ODI investigations

Complaint columns (0-based, per NHTSA CMPL.txt layout doc):
  0 CMPLID  1 ODINO  3 MAKETXT  4 MODELTXT  5 YEARTXT  6 CRASH
  7 FAILDATE  8 FIRE  9 INJURED  10 DEATHS  11 COMPDESC (ODI-coded
  component -- NEVER sent to Savant, scoring only)  15 DATEA
  16 LDATE  17 MILES  18 OCCURENCES  19 CDESCR (narrative)

Recall columns (0-based):
  1 CAMPNO  2 MAKETXT  3 MODELTXT  4 YEARTXT  6 COMPNAME
  11 POTAFF (units)  12 ODATE-ish  15 RCDATE  16 DATEA
  19 DESC_DEFECT  20 CONSEQUENCE  21 CORRECTIVE_ACTION

Investigation columns (0-based):
  0 ACTION_NO  1 MAKETXT  2 MODELTXT  3 YEARTXT  4 COMPNAME
  6 ODATE (open)  7 CDATE (close)  8 CAMPNO  9 SUBJECT
"""
import argparse, json, re, urllib.request, zipfile, datetime, collections, pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
CASES = ROOT / "data" / "cases"

NHTSA_URLS = {
    "FLAT_CMPL.zip": "https://static.nhtsa.gov/odi/ffdd/cmpl/FLAT_CMPL.zip",
    "FLAT_RCL_POST_2010.zip": "https://static.nhtsa.gov/odi/ffdd/rcl/FLAT_RCL_POST_2010.zip",
    "FLAT_INV.zip": "https://static.nhtsa.gov/odi/ffdd/inv/FLAT_INV.zip",
}

def download_raw_files(force: bool = False):
    RAW.mkdir(parents=True, exist_ok=True)
    for fname, url in NHTSA_URLS.items():
        dest = RAW / fname
        if dest.exists() and not force:
            print(f"[skip] {dest} already exists")
            continue
        print(f"[download] {url} -> {dest}", flush=True)
        urllib.request.urlretrieve(url, dest)
        print(f"  saved {dest.stat().st_size / 1e6:.1f} MB", flush=True)

CASE_DEFS = [
    # campaign, make, models (corpus = whole model), platform alias
    ("26V448000", "FORD", ["EXPLORER"], "PLATFORM_A"),
    ("26V495000", "RAM", ["1500"], "PLATFORM_B"),
    ("25V741000", "JEEP", ["GRAND CHEROKEE", "WRANGLER"], "PLATFORM_C"),
    ("25V092000", "TESLA", ["MODEL 3", "MODEL Y"], "PLATFORM_D"),
    ("26V369000", "FORD", ["FOCUS"], "PLATFORM_E"),
]

PROSPECTIVE_DEFS = [
    # campaign_id, make, models, platform alias, freeze_iso, target modern years
    ("LIVE2026", "HYUNDAI", ["PALISADE"], "PLATFORM_F", "2026-12-17", ["2025", "2026"]),
]

TELLTALE = re.compile(
    r"\b(recalls?|recalled|nhtsa|odi|tsb|technical service bulletin|"
    r"campaign|class action|lawsuit|investigation)\b", re.I)

OEM_ALIASES = {
    "FORD": ["ford", "fomoco", "explorer", "focus", "ecoboost"],
    "RAM": ["ram", "chrysler", "fca", "stellantis", "dodge", "mopar", "hemi", "1500"],
    "JEEP": ["jeep", "chrysler", "fca", "stellantis", "dodge", "mopar", "cherokee", "wrangler", "4xe", "rubicon", "sahara"],
    "TESLA": ["tesla", "model 3", "model y", "model3", "modely", "supercharger"],
    "HYUNDAI": ["hyundai", "hyundia", "palisade", "calligraphy", "bluelink", "hma", "kia", "telluride", "genesis"],
}

def parse_date(s):
    s = (s or "").strip()
    if len(s) == 8 and s.isdigit():
        try:
            return datetime.date(int(s[:4]), int(s[4:6]), int(s[6:8]))
        except ValueError:
            return None
    return None

def minus_months(d, months):
    y, m = d.year, d.month - months
    while m <= 0:
        m += 12; y -= 1
    day = min(d.day, [31,29 if y%4==0 and (y%100 or y%400==0) else 28,
                      31,30,31,30,31,31,30,31,30,31][m-1])
    return datetime.date(y, m, day)

def rows(zipname):
    zf = zipfile.ZipFile(RAW / zipname)
    with zf.open(zf.namelist()[0]) as f:
        for raw in f:
            yield raw.decode("utf-8", "replace").rstrip("\r\n").split("\t")

def load_recalls():
    out = {}
    for r in rows("FLAT_RCL_POST_2010.zip"):
        if len(r) < 22:
            continue
        camp = r[1].strip()
        if camp in {c[0] for c in CASE_DEFS}:
            out.setdefault(camp, []).append(r)
    return out

def load_investigations():
    """Earliest ODI investigation open date per (make, model) that could
    plausibly relate: same make/model, opened before recall, component
    token overlap with recall component handled by caller."""
    inv = collections.defaultdict(list)
    makes = {c[1] for c in CASE_DEFS}
    models = {m for c in CASE_DEFS for m in c[2]}
    for r in rows("FLAT_INV.zip"):
        if len(r) < 10:
            continue
        if r[1].strip() in makes and r[2].strip() in models:
            inv[(r[1].strip(), r[2].strip())].append(r)
    return inv

def est_tokens(text):
    return max(1, len(text) // 4)

def clean_narrative(text, make, models):
    t = " ".join(text.split())
    t = TELLTALE.sub("[removed]", t)
    t = re.sub(r"\b\d{2}[VCE]\d{6}\b", "[removed]", t)
    names = list(dict.fromkeys([make] + models + OEM_ALIASES.get(make.upper(), [])))
    for name in sorted(names, key=len, reverse=True):
        suffix = r"(?:e?s)?" if name and name[-1].isalpha() else ""
        t = re.sub(r"\b" + re.escape(name) + suffix + r"\b", "PLATFORM", t, flags=re.I)
    return t

def build_case(camp, make, models, alias, recall_rows, inv):
    years = sorted({r[4].strip() for r in recall_rows})
    comps = sorted({r[6].strip() for r in recall_rows})
    rcdate = min(d for d in (parse_date(r[15]) for r in recall_rows) if d)
    defect = max((r[19] for r in recall_rows), key=len)
    conseq = max((r[20] for r in recall_rows), key=len)
    units = max(int(r[11]) for r in recall_rows if r[11].strip().isdigit())

    # Related ODI investigations: same make/model, component shares a
    # top-level token with the recall component, opened before recall.
    top = {c.split(":")[0].strip() for c in comps}
    sub = {":".join(c.split(":")[:2]).strip() for c in comps}
    deep = {":".join(c.split(":")[:3]).strip() for c in comps if c.count(":") >= 2}
    related = []
    for model in models:
        for r in inv.get((make, model), []):
            od = parse_date(r[6])
            if not od or od >= rcdate or (rcdate - od).days > 5 * 365:
                continue
            if r[3].strip() not in years:
                continue
            comp = r[4].strip()
            comp_sub = ":".join(comp.split(":")[:2]).strip()
            comp_deep = ":".join(comp.split(":")[:3]).strip()
            match = comp_deep in deep if deep else (":" in comp_sub and comp_sub in sub)
            if r[8].strip() == camp or match:
                related.append({"action": r[0].strip(), "model": model,
                                "year": r[3].strip(), "component": comp,
                                "open": str(od), "close": r[7].strip(),
                                "campno": r[8].strip(), "subject": r[9].strip()[:120]})
    related.sort(key=lambda x: x["open"])
    inv_open = parse_date(related[0]["open"].replace("-", "")) if related else None
    anchor = min(rcdate, inv_open) if inv_open else rcdate
    freeze = minus_months(anchor, 6)

    # Stream complaints for this make/model(s), dedupe by ODINO.
    seen = {}
    for r in rows("FLAT_CMPL.zip"):
        if len(r) < 20 or r[3].strip() != make or r[4].strip() not in models:
            continue
        datea = parse_date(r[15])
        if not datea or datea > freeze:
            continue
        odino = r[1].strip()
        if odino in seen:
            seen[odino]["components"].add(r[11].strip())
            continue
        seen[odino] = {
            "odino": odino, "cmplid": r[0].strip(), "model": r[4].strip(),
            "year": r[5].strip(), "crash": r[6].strip(), "fire": r[8].strip(),
            "injured": r[9].strip(), "deaths": r[10].strip(),
            "components": {r[11].strip()}, "datea": datea,
            "miles": r[17].strip(), "narrative": r[19],
        }
    complaints = sorted(seen.values(), key=lambda c: c["datea"])
    total_unique = len(complaints)

    # Trim to most recent ~3M tokens of compacted corpus.
    def compact(c, local_id):
        rel_m = (freeze.year - c["datea"].year) * 12 + (freeze.month - c["datea"].month)
        flags = "".join([
            "C" if c["crash"] == "Y" else "-",
            "F" if c["fire"] == "Y" else "-",
            "I" if c["injured"] not in ("", "0") else "-",
            "D" if c["deaths"] not in ("", "0") else "-",
        ])
        miles = c["miles"] if c["miles"].isdigit() else "?"
        narr = clean_narrative(c["narrative"], make, models)
        return f"{local_id}|T-{rel_m}m|MY{c['year']}|{miles}mi|{flags}|{narr}"

    budget, kept, tok = 3_000_000, [], 0
    for c in reversed(complaints):
        line = compact(c, "C00000")
        t = est_tokens(line)
        if tok + t > budget and kept:
            break
        kept.append(c); tok += t
    kept.reverse()

    lines, idmap = [], {}
    for i, c in enumerate(kept, 1):
        lid = f"C{i:05d}"
        lines.append(compact(c, lid))
        idmap[lid] = {"odino": c["odino"], "cmplid": c["cmplid"],
                      "datea": str(c["datea"]), "year": c["year"],
                      "model": c["model"],
                      "components_scoring_only": sorted(c["components"])}
    corpus = "\n".join(lines)
    affected = [c for c in kept if c["year"] in years]
    comp_hits = [c for c in kept
                 if any(x.split(":")[0].strip() in top for x in c["components"])]

    case_dir = CASES / camp
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / "corpus.txt").write_text(corpus, encoding="utf-8")
    (case_dir / "idmap.json").write_text(json.dumps(idmap, indent=1), encoding="utf-8")
    gt = {
        "campaign": camp, "make": make, "models": models, "alias": alias,
        "affected_years": years, "component": comps, "units": units,
        "recall_date": str(rcdate),
        "earliest_related_investigation_open": str(inv_open) if inv_open else None,
        "related_investigations": related[:10],
        "freeze_date": str(freeze),
        "defect_description": defect, "consequence": conseq,
        "complaints_unique_pre_freeze": total_unique,
        "complaints_in_corpus": len(kept),
        "corpus_date_range": [str(kept[0]["datea"]), str(kept[-1]["datea"])],
        "corpus_est_tokens": est_tokens(corpus),
        "in_corpus_affected_years": len(affected),
        "in_corpus_top_component_scoring_only": len(comp_hits),
    }
    (case_dir / "ground_truth.json").write_text(json.dumps(gt, indent=1), encoding="utf-8")
    return gt


def build_prospective_case(camp, make, models, alias, freeze_iso, target_years):
    """Build a live prospective corpus frozen at freeze_iso (no target recall)."""
    freeze = datetime.date.fromisoformat(freeze_iso)

    # Record existing recalls & investigations on this platform up to freeze_date for post-hoc audit
    recalled_year_top_comps = collections.defaultdict(list)
    for r in rows("FLAT_RCL_POST_2010.zip"):
        if len(r) < 22 or r[2].strip() != make or r[3].strip() not in models:
            continue
        rcd = parse_date(r[15])
        if rcd and rcd > freeze:
            continue
        yr = r[4].strip()
        top_c = r[6].strip().split(":")[0].strip()
        tag = f"{r[1].strip()}:{r[6].strip()}"
        if tag not in recalled_year_top_comps[f"{yr}|{top_c}"]:
            recalled_year_top_comps[f"{yr}|{top_c}"].append(tag)

    open_invs = []
    for r in rows("FLAT_INV.zip"):
        if len(r) < 10 or r[1].strip() != make or r[2].strip() not in models:
            continue
        od = parse_date(r[6])
        if od and od <= freeze and not r[7].strip():
            open_invs.append({
                "action": r[0].strip(),
                "model": r[2].strip(),
                "year": r[3].strip(),
                "component": r[4].strip(),
                "open": str(od),
                "close": "",
                "campno": r[8].strip(),
                "subject": r[9].strip()[:120],
            })

    seen = {}
    for r in rows("FLAT_CMPL.zip"):
        if len(r) < 20 or r[3].strip() != make or r[4].strip() not in models:
            continue
        datea = parse_date(r[15])
        if not datea or datea > freeze:
            continue
        odino = r[1].strip()
        if odino in seen:
            seen[odino]["components"].add(r[11].strip())
            continue
        seen[odino] = {
            "odino": odino, "cmplid": r[0].strip(), "model": r[4].strip(),
            "year": r[5].strip(), "crash": r[6].strip(), "fire": r[8].strip(),
            "injured": r[9].strip(), "deaths": r[10].strip(),
            "components": {r[11].strip()}, "datea": datea,
            "miles": r[17].strip(), "narrative": r[19],
        }
    complaints = sorted(seen.values(), key=lambda c: c["datea"])
    total_unique = len(complaints)

    def compact(c, local_id):
        rel_m = (freeze.year - c["datea"].year) * 12 + (freeze.month - c["datea"].month)
        flags = "".join([
            "C" if c["crash"] == "Y" else "-",
            "F" if c["fire"] == "Y" else "-",
            "I" if c["injured"] not in ("", "0") else "-",
            "D" if c["deaths"] not in ("", "0") else "-",
        ])
        miles = c["miles"] if c["miles"].isdigit() else "?"
        narr = clean_narrative(c["narrative"], make, models)
        return f"{local_id}|T-{rel_m}m|MY{c['year']}|{miles}mi|{flags}|{narr}"

    budget, kept, tok = 3_000_000, [], 0
    for c in reversed(complaints):
        line = compact(c, "C00000")
        t = est_tokens(line)
        if tok + t > budget and kept:
            break
        kept.append(c); tok += t
    kept.reverse()

    lines, idmap = [], {}
    unrecalled_modern_cnt = 0
    for i, c in enumerate(kept, 1):
        lid = f"C{i:05d}"
        lines.append(compact(c, lid))
        comps_sorted = sorted(c["components"])
        is_unrecalled = not any(
            recalled_year_top_comps.get(f"{c['year']}|{x.split(':')[0].strip()}")
            for x in comps_sorted
        )
        if c["year"] in target_years and is_unrecalled:
            unrecalled_modern_cnt += 1
        idmap[lid] = {
            "odino": c["odino"],
            "cmplid": c["cmplid"],
            "datea": str(c["datea"]),
            "year": c["year"],
            "model": c["model"],
            "components_scoring_only": comps_sorted,
            "unrecalled_as_of_freeze": is_unrecalled,
        }
    corpus = "\n".join(lines)
    affected = [c for c in kept if c["year"] in target_years]

    case_dir = CASES / camp
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / "corpus.txt").write_text(corpus, encoding="utf-8")
    (case_dir / "idmap.json").write_text(json.dumps(idmap, indent=1), encoding="utf-8")
    gt = {
        "campaign": camp,
        "prospective": True,
        "make": make,
        "models": models,
        "alias": alias,
        "affected_years": target_years,
        "component": ["UNRECALLED PROSPECTIVE WATCHLIST"],
        "units": None,
        "recall_date": None,
        "earliest_related_investigation_open": None,
        "related_investigations": open_invs[:10],
        "recalled_year_top_components": dict(sorted(recalled_year_top_comps.items())),
        "freeze_date": str(freeze),
        "defect_description": (
            f"Live prospective 2026 watchlist screening on {make} {'/'.join(models)} "
            f"(frozen {freeze}, evaluating un-recalled MY{'-'.join(target_years)} safety signals)."
        ),
        "consequence": "Prospective early-warning watchlist — no official NHTSA recall issued yet for un-recalled signals.",
        "complaints_unique_pre_freeze": total_unique,
        "complaints_in_corpus": len(kept),
        "corpus_date_range": [str(kept[0]["datea"]), str(kept[-1]["datea"])],
        "corpus_est_tokens": est_tokens(corpus),
        "in_corpus_affected_years": len(affected),
        "in_corpus_top_component_scoring_only": unrecalled_modern_cnt,
    }
    (case_dir / "ground_truth.json").write_text(json.dumps(gt, indent=1), encoding="utf-8")
    return gt


def main():
    parser = argparse.ArgumentParser(description="Build anonymized pre-freeze NHTSA backtest cases.")
    parser.add_argument("--download", action="store_true", help="Download official NHTSA ODI flat-file ZIPs into data/raw/ first.")
    parser.add_argument("--force-download", action="store_true", help="Re-download NHTSA ZIPs even if already present.")
    parser.add_argument("--prospective-only", action="store_true", help="Build only PROSPECTIVE_DEFS and upsert into summary.json without rebuilding historical cases.")
    args = parser.parse_args()
    if args.download or args.force_download:
        download_raw_files(force=args.force_download)
    missing = [f for f in NHTSA_URLS if not (RAW / f).exists()]
    if missing:
        raise SystemExit(
            f"Missing NHTSA flat files in {RAW}: {missing}\n"
            "Run `python src/build_cases.py --download` to fetch them from static.nhtsa.gov/odi/ffdd/."
        )
    if args.prospective_only:
        summary_path = CASES / "summary.json"
        existing = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else []
        by_camp = {c["campaign"]: c for c in existing}
        for camp, make, models, alias, freeze_iso, target_years in PROSPECTIVE_DEFS:
            gt = build_prospective_case(camp, make, models, alias, freeze_iso, target_years)
            by_camp[camp] = gt
            print(f"[prospective] {camp} {make} {'/'.join(models)}: freeze={gt['freeze_date']} "
                  f"corpus={gt['complaints_in_corpus']} ~{gt['corpus_est_tokens']/1e6:.2f}M est tok "
                  f"MY25-26={gt['in_corpus_affected_years']} unrecalled_MY25-26={gt['in_corpus_top_component_scoring_only']}")
        summary_path.write_text(json.dumps(list(by_camp.values()), indent=1), encoding="utf-8")
        return

    recalls = load_recalls()
    inv = load_investigations()
    summary = []
    for camp, make, models, alias in CASE_DEFS:
        gt = build_case(camp, make, models, alias, recalls[camp], inv)
        summary.append(gt)
        print(f"{camp} {make} {'/'.join(models)}: freeze={gt['freeze_date']} "
              f"unique={gt['complaints_unique_pre_freeze']} "
              f"corpus={gt['complaints_in_corpus']} "
              f"~{gt['corpus_est_tokens']/1e6:.2f}M tok "
              f"affected_in_corpus={gt['in_corpus_affected_years']} "
              f"topcomp={gt['in_corpus_top_component_scoring_only']} "
              f"inv_open={gt['earliest_related_investigation_open']}")
    for camp, make, models, alias, freeze_iso, target_years in PROSPECTIVE_DEFS:
        gt = build_prospective_case(camp, make, models, alias, freeze_iso, target_years)
        summary.append(gt)
        print(f"[prospective] {camp} {make} {'/'.join(models)}: freeze={gt['freeze_date']} "
              f"corpus={gt['complaints_in_corpus']} ~{gt['corpus_est_tokens']/1e6:.2f}M est tok")
    (CASES / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

if __name__ == "__main__":
    main()
