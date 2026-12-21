import hashlib
import json
import os
import sys
import unicodedata

import numpy as np
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from tokenizers import Tokenizer

TOK = "artifacts/tokenizer_kn16k.json"
OUT = "data/pack"
SEQ, EOS, V = 1024, 151643, 167669
SEED = 20261221
TARGET_TOKENS = 3809 * SEQ
HELD_DOCS = 300
VAL_MOD, VAL_RES = 25, 7
BATCH = 200
REPO, CFG = "wikimedia/wikipedia", "20231101.en"

os.makedirs(OUT, exist_ok=True)
tok = Tokenizer.from_file(TOK)
orig = Tokenizer.from_file(hf_hub_download("Qwen/Qwen3-1.7B", "tokenizer.json"))
sha = HfApi().dataset_info(REPO).sha
print("dataset", REPO, CFG, "revision", sha, flush=True)


def is_held(doc_id):
    return int(hashlib.md5(str(doc_id).encode()).hexdigest(), 16) % 10 == 0


ds = load_dataset(REPO, CFG, split="train", streaming=True, revision=sha)
train, val, held, buf = [], [], [], []
tokens, n_train_seen, seen = 0, 0, 0
for d in ds:
    seen += 1
    t = unicodedata.normalize("NFC", d["text"])
    if len(t) < 200:
        continue
    if is_held(d["id"]):
        if len(held) < HELD_DOCS:
            held.append(t)
    else:
        if n_train_seen % VAL_MOD == VAL_RES:
            val.append(t)
        else:
            buf.append(t)
        n_train_seen += 1
    if len(buf) == BATCH:
        tokens += sum(len(e.ids) + 1 for e in tok.encode_batch(buf, add_special_tokens=False))
        train += buf
        buf = []
        if len(train) % 1000 == 0:
            print(f"  train docs {len(train)}, tokens {tokens:,}, held {len(held)}", flush=True)
        if tokens >= TARGET_TOKENS and len(held) >= HELD_DOCS:
            break
assert tokens >= TARGET_TOKENS and len(held) >= HELD_DOCS, "stream ended early"

chk = [t for t in train[:300] if not any(unicodedata.category(c).startswith("M") for c in t)]
bad = sum(tok.encode(t, add_special_tokens=False).ids != orig.encode(t, add_special_tokens=False).ids for t in chk)
print(f"english identity check: {len(chk)} docs without combining marks, mismatches {bad}", flush=True)
assert len(chk) > 50 and bad == 0

rng = np.random.default_rng(SEED)
order = rng.permutation(len(train))
parts = []
for s in range(0, len(order), BATCH):
    for e in tok.encode_batch([train[i] for i in order[s : s + BATCH]], add_special_tokens=False):
        parts.append(np.array(e.ids + [EOS], dtype=np.uint32))
stream = np.concatenate(parts)
assert int(stream.max()) < V
n = len(stream) // SEQ
dropped = len(stream) - n * SEQ
arr = stream[: n * SEQ].reshape(n, SEQ)
arr = arr[rng.permutation(n)]
np.save(f"{OUT}/en_train_{SEQ}.npy", arr)
arr_sha = hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def dump(path, texts):
    with open(path, "w", encoding="utf-8") as f:
        for t in texts:
            f.write(json.dumps({"source": "en_wiki", "text": t}, ensure_ascii=False) + "\n")
    toks = sum(len(e.ids) for e in tok.encode_batch(texts, add_special_tokens=False))
    return {"docs": len(texts), "tokens": int(toks), "bytes": sum(len(t.encode("utf-8")) for t in texts)}


val_info = dump(f"{OUT}/en_val_docs.jsonl", val)
held_info = dump(f"{OUT}/en_heldout_docs.jsonl", held)

kn_seq = None
with open("results/runs.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r.get("type") == "pack_data":
            kn_seq = r["n_sequences"]
share = n / (n + kn_seq)

print()
print(f"streamed docs {seen}, train docs {len(train)}, train tokens {len(stream):,}, sequences {n:,}, dropped {dropped}, array sha {arr_sha}")
print(f"english share of sequences: {share:.4f} ({n:,} english, {kn_seq:,} kannada)")
print("validation", val_info, "held-out", held_info)

record = {
    "type": "pack_data_en", "dataset": REPO, "config": CFG, "dataset_revision": sha, "seq_len": SEQ, "seed": SEED,
    "train_docs": len(train), "train_tokens": int(len(stream)), "n_sequences": int(n), "dropped_tokens": int(dropped),
    "array_sha256_16": arr_sha, "english_share_of_sequences": round(float(share), 4),
    "val": val_info, "heldout": held_info, "identity_check_docs": len(chk), "identity_mismatches": int(bad),
}
with open("results/runs.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(record) + "\n")
print("OK", flush=True)
sys.stdout.flush()
os._exit(0)
