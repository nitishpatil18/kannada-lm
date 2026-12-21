import hashlib
import json
import os

import numpy as np
from tokenizers import Tokenizer

TOK = "artifacts/tokenizer_kn16k.json"
OUT = "data/pack"
SEQ, EOS, R, V = 1024, 151643, 151669, 167669
VAL_MOD, VAL_RES = 100, 7
SEED = 20261221
BATCH = 500

os.makedirs(OUT, exist_ok=True)
with open(TOK, "rb") as f:
    tok_sha = hashlib.sha256(f.read()).hexdigest()[:16]
logged = None
with open("results/runs.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r.get("type") == "tokenizer_16k":
            logged = r["sha256_16"]
assert tok_sha == logged, (tok_sha, logged)
tok = Tokenizer.from_file(TOK)
assert tok.token_to_id("<|endoftext|>") == EOS


def read(p):
    out = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            out.append(d["text"] if "text" in d else max((v for v in d.values() if isinstance(v, str)), key=len))
    return out


train, val, counts_docs = [], [], {}
for name, p in [("wiki", "data/kn_wiki_train.jsonl"), ("web", "data/kn_web_train.jsonl")]:
    texts = read(p)
    tr = [t for i, t in enumerate(texts) if i % VAL_MOD != VAL_RES]
    va = [t for i, t in enumerate(texts) if i % VAL_MOD == VAL_RES]
    train += tr
    val += [(name, t) for t in va]
    counts_docs[name] = {"train": len(tr), "val": len(va)}
print("docs", counts_docs, flush=True)

rng = np.random.default_rng(SEED)
order = rng.permutation(len(train))
parts = []
for s in range(0, len(order), BATCH):
    encs = tok.encode_batch([train[i] for i in order[s : s + BATCH]], add_special_tokens=False)
    for e in encs:
        parts.append(np.array(e.ids + [EOS], dtype=np.uint32))
    if (s // BATCH) % 10 == 0:
        print(f"  tokenized {min(s + BATCH, len(order))}/{len(order)} docs", flush=True)
stream = np.concatenate(parts)
del parts
train_words = sum(len(t.split()) for t in train)
assert int(stream.max()) < V, int(stream.max())

n = len(stream) // SEQ
dropped = len(stream) - n * SEQ
arr = stream[: n * SEQ].reshape(n, SEQ)
arr = arr[rng.permutation(n)]
np.save(f"{OUT}/kn_train_{SEQ}.npy", arr)
arr_sha = hashlib.sha256(arr.tobytes()).hexdigest()[:16]

counts = np.bincount(stream.astype(np.int64), minlength=V)
new_counts = counts[R:V]
new_share = new_counts.sum() / len(stream)
other_specials = int(counts[151643:151669].sum() - counts[EOS])

val_texts = [t for _, t in val]
val_tokens = sum(len(e.ids) for e in tok.encode_batch(val_texts, add_special_tokens=False))
val_bytes = sum(len(t.encode("utf-8")) for t in val_texts)
with open(f"{OUT}/kn_val_docs.jsonl", "w", encoding="utf-8") as f:
    for name, t in val:
        f.write(json.dumps({"source": name, "text": t}, ensure_ascii=False) + "\n")

print()
print(f"train tokens (incl separators): {len(stream):,}  words: {train_words:,}  tokens/word: {len(stream) / train_words:.4f}")
print(f"sequences of {SEQ}: {n:,}  dropped tokens: {dropped}  array sha {arr_sha}")
print(f"new tokens (ids >= {R}) share of all tokens: {new_share:.4f}")
print(f"occurrences per new token: min {int(new_counts.min())}  p1 {np.percentile(new_counts, 1):.0f}  median {np.percentile(new_counts, 50):.0f}  max {int(new_counts.max())}")
print(f"new tokens with < 100 occurrences: {int((new_counts < 100).sum())}  with 0: {int((new_counts == 0).sum())}")
print(f"special tokens other than separators: {other_specials}")
print(f"validation: {len(val)} docs, {val_tokens:,} tokens, {val_bytes:,} bytes")
print("sample:", tok.decode([int(x) for x in arr[0][:40]]))

record = {
    "type": "pack_data", "seq_len": SEQ, "seed": SEED, "tokenizer_sha256_16": tok_sha, "docs": counts_docs,
    "train_tokens": int(len(stream)), "train_words": train_words, "n_sequences": int(n), "dropped_tokens": int(dropped),
    "array_sha256_16": arr_sha, "new_token_share": round(float(new_share), 4),
    "new_token_occurrences": {
        "min": int(new_counts.min()), "p1": float(np.percentile(new_counts, 1)),
        "median": float(np.percentile(new_counts, 50)), "below_100": int((new_counts < 100).sum()),
    },
    "other_specials": other_specials, "val": {"docs": len(val), "tokens": int(val_tokens), "bytes": int(val_bytes)},
}
with open("results/runs.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(record) + "\n")
print("OK")
