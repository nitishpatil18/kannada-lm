import hashlib
import json
import re
import unicodedata

from datasets import load_dataset
from huggingface_hub import HfApi

REPO = "wikimedia/wikipedia"
CONFIG = "20231101.kn"
MIN_CHARS = 200
KN = re.compile(r"[\u0c80-\u0cff]")


def is_heldout(article_id):
    return int(hashlib.md5(article_id.encode()).hexdigest(), 16) % 10 == 0


sha = HfApi().dataset_info(REPO).sha
ds = load_dataset(REPO, CONFIG, split="train", revision=sha)

stats = {"train": [0, 0, 0], "heldout": [0, 0, 0]}
files = {k: open(f"data/kn_wiki_{k}.jsonl", "w", encoding="utf-8") for k in stats}
kn_chars = 0
nonspace_chars = 0
dropped = 0

for row in ds:
    text = unicodedata.normalize("NFC", row["text"]).strip()
    if len(text) < MIN_CHARS:
        dropped += 1
        continue
    split = "heldout" if is_heldout(row["id"]) else "train"
    rec = {"id": row["id"], "title": row["title"], "text": text}
    files[split].write(json.dumps(rec, ensure_ascii=False) + "\n")
    s = stats[split]
    s[0] += 1
    s[1] += len(text)
    s[2] += len(text.split())
    kn_chars += len(KN.findall(text))
    nonspace_chars += len(re.sub(r"\s", "", text))

for f in files.values():
    f.close()

with open("data/kn_wiki_heldout.jsonl", "rb") as f:
    heldout_sha256 = hashlib.sha256(f.read()).hexdigest()

record = {
    "type": "corpus",
    "dataset": REPO,
    "config": CONFIG,
    "revision": sha,
    "normalization": "NFC",
    "min_chars": MIN_CHARS,
    "dropped_short": dropped,
    "split_rule": "md5(article_id) % 10 == 0 is heldout",
    "train": dict(zip(["articles", "chars", "words"], stats["train"])),
    "heldout": dict(zip(["articles", "chars", "words"], stats["heldout"])),
    "kannada_char_fraction": round(kn_chars / nonspace_chars, 4),
    "heldout_sha256": heldout_sha256,
}
with open("results/runs.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(record, ensure_ascii=False) + "\n")
print(json.dumps(record, ensure_ascii=False, indent=2))
