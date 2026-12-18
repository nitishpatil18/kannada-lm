import hashlib
import json
import re
import unicodedata

from datasets import load_dataset
from huggingface_hub import HfApi

REPO = "HuggingFaceFW/fineweb-2"
CONFIG = "kan_Knda"
N_DOCS = 6000
MIN_CHARS = 200
MAX_CHARS = 10000
KN = re.compile(r"[\u0c80-\u0cff]")


def is_heldout(doc_id):
    return int(hashlib.md5(doc_id.encode()).hexdigest(), 16) % 10 == 0


sha = HfApi().dataset_info(REPO).sha
ds = load_dataset(REPO, name=CONFIG, split="train", streaming=True, revision=sha)

stats = {"train": [0, 0, 0], "heldout": [0, 0, 0]}
files = {k: open(f"data/kn_web_{k}.jsonl", "w", encoding="utf-8") for k in stats}
kn_chars = 0
nonspace_chars = 0
dropped = 0
seen = 0

for row in ds:
    if seen >= N_DOCS:
        break
    seen += 1
    text = unicodedata.normalize("NFC", row["text"]).strip()
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS].rsplit(None, 1)[0]
    if len(text) < MIN_CHARS:
        dropped += 1
        continue
    split = "heldout" if is_heldout(row["id"]) else "train"
    files[split].write(json.dumps({"id": row["id"], "url": row.get("url"), "text": text}, ensure_ascii=False) + "\n")
    s = stats[split]
    s[0] += 1
    s[1] += len(text)
    s[2] += len(text.split())
    kn_chars += len(KN.findall(text))
    nonspace_chars += len(re.sub(r"\s", "", text))

for f in files.values():
    f.close()

with open("data/kn_web_heldout.jsonl", "rb") as f:
    heldout_sha256 = hashlib.sha256(f.read()).hexdigest()

record = {
    "type": "corpus",
    "domain": "web",
    "dataset": REPO,
    "config": CONFIG,
    "revision": sha,
    "normalization": "NFC",
    "docs_streamed": seen,
    "min_chars": MIN_CHARS,
    "max_chars": MAX_CHARS,
    "dropped_short": dropped,
    "split_rule": "md5(id) % 10 == 0 is heldout",
    "limitation": "first docs of the stream only, one slice of the crawl",
    "train": dict(zip(["docs", "chars", "words"], stats["train"])),
    "heldout": dict(zip(["docs", "chars", "words"], stats["heldout"])),
    "kannada_char_fraction": round(kn_chars / nonspace_chars, 4),
    "heldout_sha256": heldout_sha256,
}
with open("results/runs.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(record, ensure_ascii=False) + "\n")
print(json.dumps(record, ensure_ascii=False, indent=2))

import os
import sys

sys.stdout.flush()
os._exit(0)  # streaming threads can hang at interpreter exit
