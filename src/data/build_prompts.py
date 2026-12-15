"""Build the 3-domain natural-text prompt suite.

Design: 3 domains. By default, take the first 200 eligible records per domain, filter to 512–2048
GPT-2 tokens, and deduplicate 400-character prefixes. Saves one JSONL per
domain to data/ as {text, domain, n_ref_tokens}.

Downloads via HF `datasets`; this is
CPU + network and may be large (esp. code/technical); run per-domain as needed.
Run: python3 build_prompts.py [--per-domain 200] [--domains prose,code,technical]
"""
import os, sys, json, argparse, hashlib

# domain -> (HF dataset args, text field, config).
SOURCES = {
    # ungated, parquet-native (no dataset scripts — datasets>=4 dropped script support), verified streamable.
    "prose":     dict(path="Salesforce/wikitext", name="wikitext-103-raw-v1", split="train", field="text"),
    "code":      dict(path="codeparrot/codeparrot-clean-valid", name=None, split="train", field="content"),
    "technical": dict(path="neuralwork/arxiver", name=None, split="train", field="markdown"),
}
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data")
LO_TOK, HI_TOK = 512, 2048


def build_domain(domain, per_domain, tok):
    src = SOURCES[domain]
    from datasets import load_dataset
    kw = {k: v for k, v in src.items() if k in ("name", "split", "data_dir") and v is not None}
    ds = load_dataset(src["path"], streaming=True, **kw)
    out, seen = [], set()
    for row in ds:
        t = (row.get(src["field"]) or "").strip()
        if len(t) < 200:
            continue
        h = hashlib.md5(t[:400].encode()).hexdigest()          # cheap prefix dedup
        if h in seen:
            continue
        n = len(tok(t, add_special_tokens=False, truncation=True, max_length=HI_TOK + 1).input_ids)
        if not (LO_TOK <= n <= HI_TOK):
            continue
        seen.add(h)
        out.append({"text": t, "domain": domain, "n_ref_tokens": n})
        if len(out) >= per_domain:
            break
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, f"prompts_{domain}.jsonl")
    with open(path, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"  [{domain}] wrote {len(out)} prompts -> {os.path.relpath(path)} "
          f"(n_tokens {min(r['n_ref_tokens'] for r in out) if out else '-'}–{max(r['n_ref_tokens'] for r in out) if out else '-'})")
    return len(out)


def load_prompts(domains=("prose", "code", "technical")):
    """Load the built suite as {domain: [text, ...]} (for the depth-profile engine)."""
    by_domain = {}
    for d in domains:
        p = os.path.join(DATA_DIR, f"prompts_{d}.jsonl")
        if os.path.exists(p):
            by_domain[d] = [json.loads(line)["text"] for line in open(p)]
    return by_domain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-domain", type=int, default=200)
    ap.add_argument("--domains", default="prose,code,technical")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")            # reference tokenizer for length filtering
    print(f"Building prompt suite: {a.per_domain}/domain, {LO_TOK}-{HI_TOK} tokens")
    for d in a.domains.split(","):
        try:
            build_domain(d.strip(), a.per_domain, tok)
        except Exception as e:
            print(f"  [{d}] FAILED: {type(e).__name__}: {str(e)[:160]} — confirm the corpus in SOURCES")


if __name__ == "__main__":
    main()
