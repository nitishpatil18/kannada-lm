import json
import os
import sys

import regex
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from tokenizers import Tokenizer

REPO = "Qwen/Qwen3-1.7B"
MARK = regex.compile(r"\p{M}")

path = hf_hub_download(REPO, "tokenizer.json", revision=HfApi().model_info(REPO).sha)
orig = Tokenizer.from_file(path)
ext = Tokenizer.from_file("data/qwen3_kn_ext/tokenizer.json")
with open(path, encoding="utf-8") as f:
    added = json.load(f)["added_tokens"]
for t in added:
    assert ext.token_to_id(t["content"]) == t["id"], "special token id changed: " + t["content"]
print(f"special token ids unchanged ({len(added)} tokens), vocab {orig.get_vocab_size()} -> {ext.get_vocab_size()}")

rev = HfApi().dataset_info("wikimedia/wikipedia").sha


def stream(cfg, n):
    ds = load_dataset("wikimedia/wikipedia", cfg, split="train", streaming=True, revision=rev)
    out = []
    for row in ds:
        out.append(row["text"][:5000])
        if len(out) >= n:
            break
    return out


def ids_of(tok, texts):
    out = []
    for i in range(0, len(texts), 256):
        out += [e.ids for e in tok.encode_batch(texts[i : i + 256], add_special_tokens=False)]
    return out


en = stream("20231101.en", 2000)
a, b = ids_of(orig, en), ids_of(ext, en)
nomark = [(x, y) for t, x, y in zip(en, a, b) if not MARK.search(t)]
withmark = [(x, y) for t, x, y in zip(en, a, b) if MARK.search(t)]
same_nomark = sum(x == y for x, y in nomark)
same_withmark = sum(x == y for x, y in withmark)
print(f"english docs without marks identical: {same_nomark}/{len(nomark)}")
print(f"english docs with marks identical: {same_withmark}/{len(withmark)}")
print(f"english total tokens: original {sum(len(x) for x in a)}, extended {sum(len(y) for y in b)}")

hi = stream("20231101.hi", 500)
ha, hb = ids_of(orig, hi), ids_of(ext, hi)
hi_chars = sum(len(t) for t in hi)
hi_a, hi_b = sum(len(x) for x in ha), sum(len(y) for y in hb)
hi_changed = sum(x != y for x, y in zip(ha, hb))
print(f"hindi: tokens per char original {hi_a / hi_chars:.4f}, extended {hi_b / hi_chars:.4f}, docs changed {hi_changed}/{len(hi)}")

ok = same_nomark == len(nomark)
record = {
    "type": "english_check",
    "base": REPO,
    "tokenizer": "qwen3_kn_ext 40000 new tokens",
    "english_docs": len(en),
    "docs_without_marks": len(nomark),
    "identical_without_marks": same_nomark,
    "docs_with_marks": len(withmark),
    "identical_with_marks": same_withmark,
    "english_tokens_original": sum(len(x) for x in a),
    "english_tokens_extended": sum(len(y) for y in b),
    "hindi_docs": len(hi),
    "hindi_tokens_per_char_original": round(hi_a / hi_chars, 4),
    "hindi_tokens_per_char_extended": round(hi_b / hi_chars, 4),
    "hindi_docs_changed": hi_changed,
    "passed": ok,
}
with open("results/runs.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(record) + "\n")
print("ENGLISH CHECK:", "PASS" if ok else "FAIL")
sys.stdout.flush()
os._exit(0 if ok else 1)
