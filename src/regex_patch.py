import json
import os
import sys

import regex
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from tokenizers import Tokenizer

REPO = "Qwen/Qwen3-1.7B"
N_EN = 2000
GATE3 = 0.90
OLD_LETTERS = r"[^\r\n\p{L}\p{N}]?\p{L}+"
NEW_LETTERS = r"[^\r\n\p{L}\p{M}\p{N}]?[\p{L}\p{M}]+"
OLD_PUNCT = r" ?[^\s\p{L}\p{N}]+[\r\n]*"
NEW_PUNCT = r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"


def read_texts(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


def patch(node):
    if isinstance(node, dict):
        if node.get("type") == "Split" and "Regex" in node.get("pattern", {}):
            pat = node["pattern"]["Regex"]
            assert pat.count(OLD_LETTERS) == 1 and pat.count(OLD_PUNCT) == 1, "unexpected qwen regex: " + pat
            node["pattern"]["Regex"] = pat.replace(OLD_LETTERS, NEW_LETTERS).replace(OLD_PUNCT, NEW_PUNCT)
            return True
        return any(patch(v) for v in node.values())
    if isinstance(node, list):
        return any(patch(v) for v in node)
    return False


def ids_of(tok, texts):
    out = []
    for i in range(0, len(texts), 256):
        out += [e.ids for e in tok.encode_batch(texts[i : i + 256], add_special_tokens=False)]
    return out


rev = HfApi().model_info(REPO).sha
path = hf_hub_download(REPO, "tokenizer.json", revision=rev)
with open(path, encoding="utf-8") as f:
    raw = json.load(f)
assert patch(raw), "no regex found"
orig = Tokenizer.from_file(path)
new = Tokenizer.from_str(json.dumps(raw))

wiki = read_texts("data/kn_wiki_heldout.jsonl")
web = read_texts("data/kn_web_heldout.jsonl")
words = {"wiki": sum(len(t.split()) for t in wiki), "web": sum(len(t.split()) for t in web)}
texts = {"wiki": wiki, "web": web}

best = {"wiki": 1e9, "web": 1e9}
with open("results/runs.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r.get("type") == "tokenizer_audit" and "tokens_per_word" in r:
            best["wiki"] = min(best["wiki"], r["tokens_per_word"])
        if r.get("type") == "domain_eval" and r.get("kind") == "baseline":
            best["web"] = min(best["web"], r["web_tokens_per_word"])

result = {"type": "regex_patch", "base": REPO, "revision": rev, "change": "added p{M} to letter class and removed it from punctuation class"}
for d in ["wiki", "web"]:
    before = sum(len(x) for x in ids_of(orig, texts[d])) / words[d]
    after = sum(len(x) for x in ids_of(new, texts[d])) / words[d]
    rt = sum(new.decode(new.encode(t, add_special_tokens=False).ids) == t for t in texts[d][:50])
    thr = best[d] * GATE3
    result[d] = {"before": round(before, 4), "after": round(after, 4), "roundtrip_ok_of_50": rt, "gate3_threshold": round(thr, 4)}
    print(f"{d}: qwen3 {before:.3f} -> patched {after:.3f}  (gate 3 threshold {thr:.4f})  roundtrip {rt}/50")

rev_en = HfApi().dataset_info("wikimedia/wikipedia").sha
ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True, revision=rev_en)
en = []
for row in ds:
    en.append(row["text"][:5000])
    if len(en) >= N_EN:
        break
mark = regex.compile(r"\p{M}")
a, b = ids_of(orig, en), ids_of(new, en)
nomark = [(x, y) for t, x, y in zip(en, a, b) if not mark.search(t)]
withmark = [(x, y) for t, x, y in zip(en, a, b) if mark.search(t)]
same_nomark = sum(x == y for x, y in nomark)
same_withmark = sum(x == y for x, y in withmark)
result["english"] = {
    "docs": len(en),
    "docs_without_marks": len(nomark),
    "identical_without_marks": same_nomark,
    "docs_with_marks": len(withmark),
    "identical_with_marks": same_withmark,
}
print(f"english docs without marks identical: {same_nomark}/{len(nomark)}")
print(f"english docs with marks identical: {same_withmark}/{len(withmark)}")

with open("results/runs.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(result) + "\n")
sys.stdout.flush()
os._exit(0)
