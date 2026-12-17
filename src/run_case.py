#!/usr/bin/env python3
"""Run one RecallRadar case against SubQ Savant (streaming, temp=1).

Usage: SUBQ_API_KEY=... python3 src/run_case.py 26V448000
Reads data/cases/<campaign>/corpus.txt + prompts/savant_discovery.txt,
saves results/<campaign>_savant_raw.json and _response.txt.
The API key is read only from the SUBQ_API_KEY environment variable.
"""
import argparse, json, os, pathlib, sys, time, urllib.error, urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
API = "https://api.subq.ai/v1/chat/completions"
MODEL = "subq-savant-1.4"

def stream_chat(prompt, model=MODEL, max_tokens=131072, reasoning_effort=None):
    key = os.environ.get("SUBQ_API_KEY")
    if not key:
        sys.exit("SUBQ_API_KEY not set in environment — cannot call SubQ API.")
    payload = {
        "model": model, "temperature": 1, "stream": True,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    body = json.dumps(payload).encode()
    req = urllib.request.Request(API, data=body, headers={
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    })
    chunks, reasoning_chunks, usage, t0 = [], [], None, time.time()
    for attempt in range(8):
        try:
            with urllib.request.urlopen(req, timeout=3600) as resp:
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
                        if delta.get("reasoning_content") or delta.get("reasoning"):
                            reasoning_chunks.append(delta.get("reasoning_content") or delta.get("reasoning"))
            break
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:500]
            if exc.code in (429, 502, 503, 504) and attempt < 7:
                wait = min(90, 15 * (attempt + 1))
                print(f"HTTP {exc.code} (attempt {attempt + 1}/8), retrying in {wait}s... {err_body}", flush=True)
                time.sleep(wait)
                chunks, reasoning_chunks, usage = [], [], None
                continue
            print(f"HTTP {exc.code} error body: {err_body}", flush=True)
            raise
    return "".join(chunks), usage, time.time() - t0, len("".join(reasoning_chunks))

def trim_recent_lines(corpus: str, max_chars: int = 10_200_000) -> str:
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

def main():
    parser = argparse.ArgumentParser(description="Run one RecallRadar case against SubQ Savant.")
    parser.add_argument("campaign", help="NHTSA campaign ID (e.g. 25V092000)")
    parser.add_argument("effort", nargs="?", default=None, help="Optional reasoning effort (e.g. low, medium, high)")
    parser.add_argument("--max-chars", type=int, default=10_200_000, help="Max corpus characters to send from tail (0 = no limit)")
    args = parser.parse_args()

    camp = args.campaign
    effort = args.effort
    raw_corpus = (ROOT / "data/cases" / camp / "corpus.txt").read_text(encoding="utf-8", errors="replace")
    corpus = trim_recent_lines(raw_corpus, max_chars=args.max_chars)
    template = (ROOT / "prompts/savant_discovery.txt").read_text(encoding="utf-8")
    n = corpus.count("\n") + 1
    prompt = template.replace("{n}", str(n)).replace("{corpus}", corpus)
    print(f"{camp}: {n} complaints, prompt {len(prompt)/1e6:.2f}M chars, "
          f"~{len(prompt)/3.6/1e6:.2f}M est tokens -> {MODEL} (streaming, effort={effort or 'default'})", flush=True)
    text, usage, secs, rchars = stream_chat(prompt, reasoning_effort=effort)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / f"{camp}_savant_response.txt").write_text(text, encoding="utf-8")
    (out / f"{camp}_savant_raw.json").write_text(json.dumps(
        {"campaign": camp, "model": MODEL, "seconds": secs, "reasoning_effort": effort or "default",
         "reasoning_chars": rchars, "usage": usage, "response_chars": len(text)}, indent=1), encoding="utf-8")
    print(f"done in {secs:.0f}s, usage={usage}, response {len(text)} chars, reasoning {rchars} chars", flush=True)
    print(text[:2000])

if __name__ == "__main__":
    main()
