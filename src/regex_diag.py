import json

import regex
import tiktoken
from huggingface_hub import HfApi
from transformers import AutoTokenizer

SAMPLE = "ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಬೆಂಗಳೂರು"
LETTERS_ONLY = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
MARK_AWARE = r"'s|'t|'re|'ve|'m|'ll|'d| ?[\p{L}\p{M}]+| ?\p{N}+| ?[^\s\p{L}\p{M}\p{N}]+|\s+(?!\S)|\s+"

with open("data/kn_wiki_heldout.jsonl", encoding="utf-8") as f:
    texts = [json.loads(line)["text"] for _, line in zip(range(300), f)]
n_words = sum(len(t.split()) for t in texts)

audit = {}
with open("results/runs.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r.get("type") == "tokenizer_audit" and "tokens_per_word" in r:
            audit[r["tokenizer"]] = r["tokens_per_word"]


def find_regex(node):
    if isinstance(node, dict):
        if node.get("type") == "Split" and "Regex" in node.get("pattern", {}):
            return node["pattern"]["Regex"]
        for v in node.values():
            found = find_regex(v)
            if found:
                return found
    elif isinstance(node, list):
        for v in node:
            found = find_regex(v)
            if found:
                return found
    return None


def pieces(pat, text):
    return [m.group(0) for m in regex.finditer(pat, text)]


rows = []


def add(name, pat, audit_key=None):
    rec = {"type": "regex_diag", "tokenizer": name, "n_articles": len(texts)}
    if pat is None:
        rec.update(marks_in_regex=None, pretokens_per_word=None, measured_tokens_per_word=audit.get(audit_key), sample_pieces=[])
    else:
        n = sum(len(pieces(pat, t)) for t in texts)
        rec.update(
            marks_in_regex="p{M}" in pat,
            pretokens_per_word=round(n / n_words, 4),
            measured_tokens_per_word=audit.get(audit_key),
            sample_pieces=pieces(pat, SAMPLE),
        )
    rows.append(rec)


for name, repo, key in [("qwen3", "Qwen/Qwen3-1.7B", "qwen3-1.7b"), ("llama3.2", "unsloth/Llama-3.2-1B", "llama3.2"), ("gemma3", "unsloth/gemma-3-1b-it", "gemma3")]:
    tok = AutoTokenizer.from_pretrained(repo, revision=HfApi().model_info(repo).sha)
    cfg = json.loads(tok.backend_tokenizer.to_str())
    add(name, find_regex(cfg.get("pre_tokenizer")), key)
add("gpt4o-o200k", tiktoken.get_encoding("o200k_base")._pat_str, "gpt4o-o200k")
add("probe_letters_only", LETTERS_ONLY)
add("probe_mark_aware", MARK_AWARE)

print(f"{'tokenizer':<20}{'marks_in_regex':>15}{'pretok/word':>13}{'tok/word':>10}")
for r in rows:
    print(f"{r['tokenizer']:<20}{str(r['marks_in_regex']):>15}{str(r['pretokens_per_word']):>13}{str(r['measured_tokens_per_word']):>10}")
print("\nsample: " + SAMPLE + "  (3 words)")
for r in rows:
    print(f"{r['tokenizer']:<20}{len(r['sample_pieces'])} pieces: " + " | ".join(r["sample_pieces"]))

with open("results/runs.jsonl", "a", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
