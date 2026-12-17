#!/usr/bin/env python3
"""Zero-query baseline discovery on a frozen RecallRadar corpus.

Compares against Savant's single-pass 3M-token discovery on the exact same
data/cases/<camp>/corpus.txt:

  1. --mode tfidf (fast, local, no API key):
     TF-IDF + MiniBatchKMeans (sklearn if available, pure-Python cosine
     clustering fallback otherwise) to discover top clusters and rank them.

  2. --mode chunked-llm (simulates a 128K-context LLM):
     Splits corpus.txt into ~128K-token chunks, runs a map pass over up to
     --max-chunks uniformly sampled chunks using subq-savant-1.4, and runs
     1 reduce/synthesis call to merge into the Savant JSON schema.

Outputs results/<camp>_baseline_tfidf.json or results/<camp>_baseline_chunked.json
in the exact Savant schema so score_case.py can score it apples-to-apples.
"""
import argparse
import collections
import json
import math
import os
import pathlib
import random
import re
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
API = "https://api.subq.ai/v1/chat/completions"
MODEL = "subq-savant-1.4"

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "was", "were", "are", "from",
    "have", "has", "had", "not", "but", "they", "their", "when", "while",
    "into", "out", "about", "after", "before", "there", "been", "being",
    "vehicle", "car", "truck", "suv", "owner", "consumer", "contact", "states",
    "stated", "dealer", "dealership", "driving", "drive", "drove", "said",
    "would", "could", "should", "will", "can", "did", "does", "also", "then",
    "than", "more", "some", "any", "all", "one", "two", "very", "just",
    "time", "times", "back", "off", "over", "under", "again", "only", "still",
    "told", "took", "taken", "service", "repaired", "repair", "replaced",
    "replace", "problem", "issue", "issues", "complaint", "reported", "report",
}

SEVERITY_RULES = [
    ("FIRE_THERMAL", {"fire", "smoke", "burn", "burning", "flame", "flames", "melt", "melted", "melting", "thermal", "overheat", "battery"}),
    ("BRAKE_STEERING", {"brake", "brakes", "braking", "steering", "steer", "caliper", "rotor", "abs", "power steering", "eps"}),
    ("RESTRAINT_AIRBAG", {"airbag", "airbags", "seatbelt", "seat belt", "buckle", "restraint", "pretensioner", "srs"}),
    ("LOSS_OF_MOTIVE_POWER", {"stall", "stalled", "stalling", "shut off", "shut down", "loss of power", "motive power", "limp mode", "hesitation"}),
    ("DETACHMENT_ROAD_HAZARD", {"detach", "detached", "detaching", "fell off", "flew off", "trim", "molding", "roof rail", "wheel", "loose"}),
    ("UNINTENDED_MOVEMENT", {"unintended", "rollaway", "rolled away", "surged", "acceleration", "lurch", "lunched"}),
]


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


def parse_corpus(corpus_path: pathlib.Path, max_chars: int = 10_200_000) -> list[dict]:
    """Parse corpus.txt lines into structured complaint dicts."""
    records = []
    raw_corpus = corpus_path.read_text(encoding="utf-8", errors="replace")
    corpus = trim_recent_lines(raw_corpus, max_chars=max_chars)
    for line in corpus.splitlines():
        parts = line.split("|", 5)
        if len(parts) < 6:
            continue
        cid, t_str, my_str, mi_str, flags, narrative = parts
        t_match = re.search(r"T-(\d+)m", t_str)
        my_match = re.search(r"MY(\d{4})", my_str)
        records.append({
            "id": cid,
            "t_months": int(t_match.group(1)) if t_match else None,
            "year": int(my_match.group(1)) if my_match else None,
            "mileage": mi_str,
            "flags": flags,
            "has_crash": "C" in flags,
            "has_fire": "F" in flags,
            "has_injury": "I" in flags,
            "has_death": "D" in flags,
            "narrative": narrative.strip(),
            "raw": line,
        })
    return records


def tokenize(text: str) -> list[str]:
    """Simple lowercase alphanumeric tokenizer with stopword removal."""
    tokens = re.findall(r"[a-z]{3,}", text.lower())
    return [t for t in tokens if t not in STOPWORDS]


def infer_severity(top_terms: list[str], fire_count: int, crash_count: int) -> str:
    """Heuristically map cluster terms and flags to Savant severity_class."""
    joined = " ".join(top_terms).lower()
    if fire_count > 0:
        return "FIRE_THERMAL"
    for sev, keywords in SEVERITY_RULES:
        if any(kw in joined for kw in keywords):
            return sev
    if crash_count > 0:
        return "OTHER_SAFETY"
    return "OTHER_SAFETY"


def cluster_sklearn(records: list[dict], n_clusters: int, seed: int) -> tuple[list[int], list[list[str]], list[list[int]]]:
    """Run TF-IDF + MiniBatchKMeans using scikit-learn."""
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
    import numpy as np

    domain_stops = set(ENGLISH_STOP_WORDS) | STOPWORDS | {
        "platform", "removed", "mileage", "failure", "contacted", "manufacturer",
        "approx", "approximately", "unknown", "indicated", "informed", "advised",
        "caused", "causing", "cause", "occurred", "occurring", "happened", "started",
        "notified", "dealer", "dealership", "mechanic", "technician", "diagnosed",
        "miles", "mile", "mph", "year", "years", "month", "months", "day", "days",
    }
    texts = [r["narrative"] for r in records]
    vec = TfidfVectorizer(
        max_features=8000,
        ngram_range=(1, 2),
        stop_words=list(domain_stops),
        min_df=3,
        max_df=0.6,
    )
    X = vec.fit_transform(texts)
    k = min(n_clusters, max(2, len(records) // 20))
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=1024, n_init=3)
    labels = km.fit_predict(X)
    terms = vec.get_feature_names_out()

    cluster_terms: list[list[str]] = []
    cluster_top_indices: list[list[int]] = []
    for c in range(k):
        centroid = km.cluster_centers_[c]
        top_term_idx = centroid.argsort()[::-1][:8]
        cluster_terms.append([str(terms[i]) for i in top_term_idx])

        member_idx = np.where(labels == c)[0]
        if len(member_idx) == 0:
            cluster_top_indices.append([])
            continue
        sims = X[member_idx].dot(centroid)
        order = np.argsort(sims)[::-1][:15]
        cluster_top_indices.append([int(member_idx[i]) for i in order])

    return labels.tolist(), cluster_terms, cluster_top_indices


def cluster_pure_python(records: list[dict], n_clusters: int, seed: int) -> tuple[list[int], list[list[str]], list[list[int]]]:
    """Pure-Python TF-IDF + spherical k-means fallback when sklearn is absent."""
    rng = random.Random(seed)
    docs_tokens = [tokenize(r["narrative"]) for r in records]
    df: collections.Counter[str] = collections.Counter()
    for toks in docs_tokens:
        df.update(set(toks))

    n_docs = len(records)
    vocab = {term: idx for idx, (term, cnt) in enumerate(df.most_common(4000)) if cnt >= 2}
    idf = {term: math.log((n_docs + 1) / (df[term] + 1)) + 1.0 for term in vocab}

    vectors: list[dict[int, float]] = []
    for toks in docs_tokens:
        tf = collections.Counter(t for t in toks if t in vocab)
        vec: dict[int, float] = {}
        norm_sq = 0.0
        for term, count in tf.items():
            w = (1.0 + math.log(count)) * idf[term]
            idx = vocab[term]
            vec[idx] = w
            norm_sq += w * w
        norm = math.sqrt(norm_sq) or 1.0
        for idx in vec:
            vec[idx] /= norm
        vectors.append(vec)

    k = min(n_clusters, max(2, n_docs // 20))
    cent_indices = rng.sample(range(n_docs), k)
    centroids: list[dict[int, float]] = [dict(vectors[i]) for i in cent_indices]
    labels = [0] * n_docs

    for _ in range(8):
        for i, vec in enumerate(vectors):
            best_c = 0
            best_sim = -1.0
            for c, cent in enumerate(centroids):
                sim = sum(val * cent.get(idx, 0.0) for idx, val in vec.items())
                if sim > best_sim:
                    best_sim = sim
                    best_c = c
            labels[i] = best_c

        new_cents: list[dict[int, float]] = [collections.defaultdict(float) for _ in range(k)]
        for i, vec in enumerate(vectors):
            c = labels[i]
            for idx, val in vec.items():
                new_cents[c][idx] += val
        for c in range(k):
            norm = math.sqrt(sum(v * v for v in new_cents[c].values())) or 1.0
            centroids[c] = {idx: v / norm for idx, v in new_cents[c].items()}

    inv_vocab = {idx: term for term, idx in vocab.items()}
    cluster_terms: list[list[str]] = []
    cluster_top_indices: list[list[int]] = []
    for c in range(k):
        top_t = sorted(centroids[c].items(), key=lambda x: x[1], reverse=True)[:8]
        cluster_terms.append([inv_vocab[idx] for idx, _ in top_t])
        members = [i for i, lbl in enumerate(labels) if lbl == c]
        scored = []
        for i in members:
            sim = sum(val * centroids[c].get(idx, 0.0) for idx, val in vectors[i].items())
            scored.append((sim, i))
        scored.sort(reverse=True)
        cluster_top_indices.append([i for _, i in scored[:15]])

    return labels, cluster_terms, cluster_top_indices


def run_tfidf_baseline(
    camp: str,
    n_clusters: int = 18,
    seed: int = 42,
    max_chars: int = 10_200_000,
) -> dict:
    """Run local TF-IDF clustering baseline and format as Savant schema."""
    t0 = time.time()
    corpus_path = ROOT / "data" / "cases" / camp / "corpus.txt"
    records = parse_corpus(corpus_path, max_chars=max_chars)

    try:
        labels, cluster_terms, cluster_top_indices = cluster_sklearn(records, n_clusters, seed)
        backend = "sklearn_tfidf_minibatch_kmeans"
    except ImportError:
        labels, cluster_terms, cluster_top_indices = cluster_pure_python(records, n_clusters, seed)
        backend = "pure_python_tfidf_kmeans"

    clusters_info = []
    for c in range(len(cluster_terms)):
        members = [records[i] for i, lbl in enumerate(labels) if lbl == c]
        if not members:
            continue
        top_recs = [records[i] for i in cluster_top_indices[c]]
        # Prefer flagged complaints among top representatives while keeping up to 12
        flagged = [r for r in members if r["flags"] != "----"]
        cited_recs = []
        seen = set()
        for r in flagged[:6] + top_recs:
            if r["id"] not in seen:
                seen.add(r["id"])
                cited_recs.append(r)
            if len(cited_recs) >= 12:
                break

        fire_cnt = sum(1 for r in members if r["has_fire"])
        crash_cnt = sum(1 for r in members if r["has_crash"])
        inj_cnt = sum(1 for r in members if r["has_injury"])
        death_cnt = sum(1 for r in members if r["has_death"])
        flag_rate = (fire_cnt + crash_cnt + inj_cnt + death_cnt) / len(members)

        years = collections.Counter(r["year"] for r in members if r["year"] is not None)
        top_years = [y for y, _ in years.most_common(4)]
        t_vals = [r["t_months"] for r in members if r["t_months"] is not None]
        median_t = sorted(t_vals)[len(t_vals) // 2] if t_vals else None

        terms = cluster_terms[c]
        sev = infer_severity(terms, fire_cnt, crash_cnt)
        # Heuristic safety score for ranking
        safety_score = (
            (fire_cnt * 4.0 + death_cnt * 5.0 + crash_cnt * 2.0 + inj_cnt * 1.5 + len(members) * 0.05)
            * (1.0 + flag_rate)
        )
        clusters_info.append({
            "cluster_id": c,
            "size": len(members),
            "terms": terms,
            "severity_class": sev,
            "safety_score": safety_score,
            "fire_cnt": fire_cnt,
            "crash_cnt": crash_cnt,
            "inj_cnt": inj_cnt,
            "death_cnt": death_cnt,
            "top_years": top_years,
            "median_t": median_t,
            "cited_ids": [r["id"] for r in cited_recs],
        })

    clusters_info.sort(key=lambda x: x["safety_score"], reverse=True)
    safety_raw = clusters_info[:10]
    nuisance_raw = clusters_info[10:18]

    safety_signals = []
    for rank, cinfo in enumerate(safety_raw, start=1):
        terms_str = ", ".join(cinfo["terms"][:5])
        safety_signals.append({
            "rank": rank,
            "name": f"TF-IDF Cluster {cinfo['cluster_id']}: {' / '.join(cinfo['terms'][:3])}",
            "mechanism_hypothesis": (
                f"TF-IDF lexical cluster characterized by terms [{terms_str}] "
                f"across {cinfo['size']} complaints."
            ),
            "est_size": cinfo["size"],
            "model_years": cinfo["top_years"],
            "year_concentration": f"Top MYs: {cinfo['top_years']}",
            "time_trend": f"Median T-{cinfo['median_t']}m" if cinfo["median_t"] is not None else "unknown",
            "severity_class": cinfo["severity_class"],
            "severity_evidence": (
                f"F={cinfo['fire_cnt']} C={cinfo['crash_cnt']} "
                f"I={cinfo['inj_cnt']} D={cinfo['death_cnt']} in cluster"
            ),
            "cited_ids": cinfo["cited_ids"],
            "why_not_noise": "Ranked by TF-IDF cluster coherence and safety flag density.",
            "confidence": round(min(0.95, 0.35 + (cinfo["fire_cnt"] + cinfo["crash_cnt"]) / max(1, cinfo["size"])), 2),
        })

    nuisance_clusters = [
        {
            "name": f"TF-IDF Cluster {cinfo['cluster_id']}: {' / '.join(cinfo['terms'][:3])}",
            "est_size": cinfo["size"],
            "model_years": cinfo["top_years"],
            "cited_ids": cinfo["cited_ids"],
            "note": f"Lower-ranked TF-IDF cluster ({', '.join(cinfo['terms'][:5])})",
        }
        for cinfo in nuisance_raw
    ]

    return {
        "nuisance_clusters": nuisance_clusters,
        "safety_signals": safety_signals,
        "baseline_metadata": {
            "mode": "tfidf",
            "backend": backend,
            "campaign": camp,
            "total_complaints": len(records),
            "n_clusters": len(clusters_info),
            "seconds": round(time.time() - t0, 3),
        },
    }


def stream_chat(prompt: str, model: str = MODEL, max_tokens: int = 32768, reasoning_effort: str = "low") -> tuple[str, dict | None, float]:
    """Call SubQ chat/completions streaming endpoint."""
    key = os.environ.get("SUBQ_API_KEY")
    if not key:
        sys.exit("SUBQ_API_KEY not set in environment — cannot call SubQ API.")
    payload = {
        "model": model,
        "temperature": 1,
        "stream": True,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        API,
        data=body,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
    )
    chunks, usage, t0 = [], None, time.time()
    try:
        with urllib.request.urlopen(req, timeout=1800) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if obj.get("usage"):
                    usage = obj["usage"]
                for choice in obj.get("choices", []):
                    delta = choice.get("delta", {})
                    if delta.get("content"):
                        chunks.append(delta["content"])
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Savant API HTTP {exc.code}: {err_body}") from exc
    return "".join(chunks), usage, time.time() - t0


def chunk_lines_by_tokens(lines: list[str], chunk_tokens: int = 120000) -> list[list[str]]:
    """Split corpus lines into chunks of roughly chunk_tokens (~4 chars/token)."""
    max_chars = chunk_tokens * 4
    chunks: list[list[str]] = []
    current: list[str] = []
    cur_chars = 0
    for line in lines:
        line_len = len(line) + 1
        if current and cur_chars + line_len > max_chars:
            chunks.append(current)
            current = []
            cur_chars = 0
        current.append(line)
        cur_chars += line_len
    if current:
        chunks.append(current)
    return chunks


def parse_json_payload(text: str) -> dict:
    """Extract JSON object from raw model output.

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


def run_chunked_llm_baseline(
    camp: str,
    chunk_tokens: int = 120000,
    max_chunks: int = 5,
    max_chars: int = 10_200_000,
) -> dict:
    """Map-reduce 128K-chunked LLM baseline using subq-savant-1.4."""
    t0 = time.time()
    corpus_path = ROOT / "data" / "cases" / camp / "corpus.txt"
    raw_corpus = corpus_path.read_text(encoding="utf-8", errors="replace")
    lines = trim_recent_lines(raw_corpus, max_chars=max_chars).splitlines()
    template = (ROOT / "prompts" / "savant_discovery.txt").read_text(encoding="utf-8")

    all_chunks = chunk_lines_by_tokens(lines, chunk_tokens=chunk_tokens)
    if len(all_chunks) > max_chunks:
        # Uniformly sample across the timeline
        step = (len(all_chunks) - 1) / max(1, max_chunks - 1)
        indices = sorted({round(i * step) for i in range(max_chunks)})
    else:
        indices = list(range(len(all_chunks)))

    map_outputs = []
    map_usages = []
    for idx in indices:
        chunk = all_chunks[idx]
        chunk_text = "\n".join(chunk)
        prompt = template.replace("{n}", str(len(chunk))).replace("{corpus}", chunk_text)
        print(
            f"[chunk {idx + 1}/{len(all_chunks)}] {len(chunk)} lines, "
            f"~{len(prompt) // 4:,} est tokens -> {MODEL}"
        )
        text, usage, secs = stream_chat(prompt)
        map_usages.append(usage)
        parsed = parse_json_payload(text)
        map_outputs.append({
            "chunk_index": idx,
            "complaints_in_chunk": len(chunk),
            "seconds": round(secs, 2),
            "nuisance_clusters": parsed.get("nuisance_clusters", []),
            "safety_signals": parsed.get("safety_signals", []),
        })

    reduce_prompt = (
        "You are a senior vehicle safety defect analyst synthesizing chunked discovery results.\n"
        "Below are candidate safety_signals and nuisance_clusters discovered independently from "
        f"{len(map_outputs)} ~128K-token chunks of a {len(lines)}-complaint corpus.\n"
        "Merge duplicate mechanisms across chunks, sum/re-estimate est_size across the sampled "
        "chunks, keep only the exact cited_ids provided in the chunk outputs (5-15 IDs per cluster), "
        "and return ONLY valid JSON (no markdown fences) with the exact schema:\n"
        '{"nuisance_clusters": [...], "safety_signals": [...]}\n'
        "Return at most 8 nuisance_clusters and at most 10 safety_signals, ranked by "
        "(severity x evidence strength).\n\n"
        "CHUNK RESULTS:\n"
        + json.dumps(map_outputs, indent=1)
    )
    print(f"[reduce] synthesizing {len(map_outputs)} chunk outputs -> {MODEL}")
    reduce_text, reduce_usage, reduce_secs = stream_chat(reduce_prompt)
    final_data = parse_json_payload(reduce_text)

    final_data["baseline_metadata"] = {
        "mode": "chunked-llm",
        "model": MODEL,
        "campaign": camp,
        "total_complaints": len(lines),
        "total_chunks_in_corpus": len(all_chunks),
        "chunks_sampled": len(indices),
        "sampled_chunk_indices": indices,
        "chunk_tokens_target": chunk_tokens,
        "reduce_seconds": round(reduce_secs, 2),
        "total_seconds": round(time.time() - t0, 2),
        "map_usages": map_usages,
        "reduce_usage": reduce_usage,
    }
    return final_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Run zero-query baseline discovery on a RecallRadar case.")
    parser.add_argument("campaign", help="Campaign ID, e.g. 26V448000")
    parser.add_argument(
        "--mode",
        choices=["tfidf", "chunked-llm"],
        default="tfidf",
        help="Baseline mode: local tfidf or 128K chunked-llm",
    )
    parser.add_argument("--clusters", type=int, default=18, help="Number of clusters for tfidf mode")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for tfidf mode")
    parser.add_argument("--chunk-tokens", type=int, default=120000, help="Target tokens per chunk for chunked-llm")
    parser.add_argument("--max-chunks", type=int, default=5, help="Max chunks to sample in chunked-llm mode")
    parser.add_argument(
        "--max-chars",
        type=int,
        default=10_200_000,
        help="Max corpus characters to include from tail (0 = no limit)",
    )
    parser.add_argument("--output", help="Optional output JSON path")
    args = parser.parse_args()

    if args.mode == "tfidf":
        result = run_tfidf_baseline(
            args.campaign,
            n_clusters=args.clusters,
            seed=args.seed,
            max_chars=args.max_chars,
        )
        default_out = ROOT / "results" / f"{args.campaign}_baseline_tfidf.json"
    else:
        result = run_chunked_llm_baseline(
            args.campaign,
            chunk_tokens=args.chunk_tokens,
            max_chunks=args.max_chunks,
            max_chars=args.max_chars,
        )
        default_out = ROOT / "results" / f"{args.campaign}_baseline_chunked.json"

    out_path = pathlib.Path(args.output) if args.output else default_out
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"Saved {out_path} ({len(result.get('safety_signals', []))} safety signals, "
        f"{len(result.get('nuisance_clusters', []))} nuisance clusters)"
    )


if __name__ == "__main__":
    main()
