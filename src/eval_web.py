import glob
import hashlib
import json
import os

from huggingface_hub import HfApi
from tokenizers import Tokenizer

WIKI = "data/kn_wiki_heldout.jsonl"
WEB = "data/kn_web_heldout.jsonl"
GATE_MARGIN = 0.15
BATCH = 128
BASELINES = [
    ("qwen3-0.6b", "hf", "Qwen/Qwen3-0.6B"),
    ("qwen3-1.7b", "hf", "Qwen/Qwen3-1.7B"),
    ("gemma3", "hf", "unsloth/gemma-3-1b-it"),
    ("llama3.2", "hf", "unsloth/Llama-3.2-1B"),
    ("sarvam-1", "hf", "sarvamai/sarvam-1"),
    ("gpt4o-o200k", "tiktoken", "o200k_base"),
]


def read_texts(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


def file_sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def stats(texts):
    return (
        sum(len(t.split()) for t in texts),
        sum(len(t) for t in texts),
        sum(len(t.encode("utf-8")) for t in texts),
    )


def hf_encoder(repo):
    from transformers import AutoTokenizer

    rev = HfApi().model_info(repo).sha
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    tok.model_max_length = int(1e9)
    return rev, lambda b: tok(b, add_special_tokens=False)["input_ids"]


def tiktoken_encoder(name):
    import tiktoken

    return "tiktoken " + tiktoken.__version__, tiktoken.get_encoding(name).encode_ordinary_batch


def count_tokens(encode, texts):
    total = 0
    for i in range(0, len(texts), BATCH):
        total += sum(len(x) for x in encode(texts[i : i + BATCH]))
    return total


wiki, web = read_texts(WIKI), read_texts(WEB)
wiki_w, wiki_c, wiki_b = stats(wiki)
web_w, web_c, web_b = stats(web)
web_sha = file_sha(WEB)
print(f"web heldout: {len(web)} docs, {web_w} words, {web_c} chars")

wiki_audit = {}
with open("results/runs.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r.get("type") == "tokenizer_audit" and "tokens_per_word" in r:
            wiki_audit[r["tokenizer"]] = r["tokens_per_word"]

rows = []
for name, kind, ident in BASELINES:
    try:
        rev, enc = hf_encoder(ident) if kind == "hf" else tiktoken_encoder(ident)
        n = count_tokens(enc, web)
        rows.append(dict(name=name, kind="baseline", revision=rev, wiki=wiki_audit.get(name), web=n / web_w, web_tpc=n / web_c, web_bpt=web_b / n, web_tokens=n))
    except Exception as e:
        print(f"FAILED {name}: {str(e)[:200]}")

for path in sorted(glob.glob("data/probe/*.json")):
    name = os.path.basename(path)[:-5]
    tok = Tokenizer.from_file(path)
    enc = lambda b, tok=tok: [e.ids for e in tok.encode_batch(b, add_special_tokens=False)]
    n_web = count_tokens(enc, web)
    n_wiki = count_tokens(enc, wiki)
    rows.append(dict(name=name, kind="probe", revision=None, wiki=n_wiki / wiki_w, web=n_web / web_w, web_tpc=n_web / web_c, web_bpt=web_b / n_web, web_tokens=n_web))

with open("results/runs.jsonl", "a", encoding="utf-8") as f:
    for r in rows:
        rec = {
            "type": "domain_eval",
            "domain": "web",
            "tokenizer": r["name"],
            "kind": r["kind"],
            "revision": r["revision"],
            "web_heldout_sha256": web_sha,
            "web_tokens": r["web_tokens"],
            "web_tokens_per_word": round(r["web"], 4),
            "web_tokens_per_char": round(r["web_tpc"], 4),
            "web_bytes_per_token": round(r["web_bpt"], 4),
            "wiki_tokens_per_word": None if r["wiki"] is None else round(r["wiki"], 4),
        }
        f.write(json.dumps(rec) + "\n")

best = min((r for r in rows if r["kind"] == "baseline"), key=lambda r: r["web"])
thr = best["web"] * (1 - GATE_MARGIN)
rows.sort(key=lambda r: r["web"])
print(f"\n{'tokenizer':<22}{'kind':<10}{'wiki':>8}{'web':>8}{'change':>9}")
for r in rows:
    chg = "" if r["wiki"] is None else f"{100 * (r['web'] / r['wiki'] - 1):+.1f}%"
    wk = "" if r["wiki"] is None else f"{r['wiki']:.3f}"
    print(f"{r['name']:<22}{r['kind']:<10}{wk:>8}{r['web']:>8.3f}{chg:>9}")

check = next(r for r in rows if r["name"] == "mark_aware_64000")
verdict = "PASS" if check["web"] <= thr else "FAIL"
print(f"\nbest web baseline: {best['name']} {best['web']:.4f}, threshold {thr:.4f}")
print(f"DOMAIN CHECK: {verdict} (mark_aware_64000 on web = {check['web']:.4f})")
