"""Fixed prompt set for the gate 6a inference benchmark.

Picks 50 held-out Kannada Wikipedia articles with at least 230 words, ordered by
md5(article id). Each gets a 30-word prefix (decode prompts); the first 20 also
get a 200-word prefix (time-to-first-token prompts). Output is committed so the
Mac and Kaggle runs use identical prompts.
"""
import hashlib
import json

SRC = "data/kn_wiki_heldout.jsonl"
OUT = "artifacts/infer_prompts.json"

docs = [json.loads(l) for l in open(SRC)]
cand = []
for d in docs:
    w = d["text"].split()
    if len(w) >= 230:
        cand.append((hashlib.md5(d["id"].encode()).hexdigest(), d["id"], w))
cand.sort()
assert len(cand) >= 50, len(cand)
out = []
for k, (_, i, w) in enumerate(cand[:50]):
    out.append({"id": i, "p30": " ".join(w[:30]), "p200": " ".join(w[:200]) if k < 20 else None})
json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1)
print("docs", len(docs), "eligible", len(cand), "prompts", len(out), "with p200", sum(1 for o in out if o["p200"]))
