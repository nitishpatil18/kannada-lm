"""Second fresh held-out english set for the attempt 3 leak evaluation (plan locked in SPEC.md).

Same stream, filters and held-out rule as pack_english.py and pack_fresh_heldout.py. The first 300 held-out
documents and the next 200 (the attempt 2 fresh set) are rebuilt and checked against the files already used,
then docs 501 to 700 are written to data/pack/en_fresh2_heldout_docs.jsonl. They were never in training,
the first probe, or any earlier evaluation.
"""
import hashlib
import json
import os
import sys
import unicodedata

from datasets import load_dataset

REPO, CFG = "wikimedia/wikipedia", "20231101.en"
REV = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
SKIP1, SKIP2, TAKE = 300, 200, 200
OUT = "data/pack/en_fresh2_heldout_docs.jsonl"


def is_held(doc_id):
    return int(hashlib.md5(str(doc_id).encode()).hexdigest(), 16) % 10 == 0


first = [json.loads(l)["text"] for l in open("data/pack/en_heldout_docs.jsonl")]
second = [json.loads(l)["text"] for l in open("data/pack/en_fresh_heldout_docs.jsonl")]
assert len(first) == SKIP1 and len(second) == SKIP2, (len(first), len(second))
ds = load_dataset(REPO, CFG, split="train", streaming=True, revision=REV)
held, seen = [], 0
for d in ds:
    seen += 1
    t = unicodedata.normalize("NFC", d["text"])
    if len(t) < 200 or not is_held(d["id"]):
        continue
    held.append((d["id"], t))
    if len(held) >= SKIP1 + SKIP2 + TAKE:
        break
assert [t for _, t in held[:SKIP1]] == first, "first 300 held-out docs differ from the training-time list"
assert [t for _, t in held[SKIP1 : SKIP1 + SKIP2]] == second, "docs 301 to 500 differ from the attempt 2 fresh set"
fresh = held[SKIP1 + SKIP2 :]
assert len(fresh) == TAKE
assert not set(t for _, t in fresh) & (set(first) | set(second))
with open(OUT, "w", encoding="utf-8") as f:
    for i, t in fresh:
        f.write(json.dumps({"source": "en_wiki_fresh2", "id": i, "text": t}, ensure_ascii=False) + "\n")
sha = hashlib.sha256(open(OUT, "rb").read()).hexdigest()[:16]
long_enough = sum(len(t.split()) >= 30 for _, t in fresh)
rec = {"type": "fresh2_heldout_en", "dataset": REPO, "config": CFG, "dataset_revision": REV, "skipped_first_held": SKIP1 + SKIP2,
       "n_docs": len(fresh), "n_docs_30_words_or_more": long_enough, "stream_docs_read": seen, "file_sha256_16": sha,
       "check": "first 500 held-out docs rebuilt and identical to data/pack/en_heldout_docs.jsonl and en_fresh_heldout_docs.jsonl"}
with open("results/runs.jsonl", "a") as f:
    f.write(json.dumps(rec) + "\n")
print(json.dumps(rec), flush=True)
sys.stdout.flush()
os._exit(0)
