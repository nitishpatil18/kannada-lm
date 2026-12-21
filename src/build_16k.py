import hashlib
import json
import math
import os

from tokenizers import Tokenizer

K = 16000
BASE_ROWS = 151669
SRC_DIR = "data/qwen3_kn_ext"
OUT_DIR = "data/qwen3_kn_ext16k"
GATE = {"wiki": 2.4878, "web": 2.2545}

with open(f"{SRC_DIR}/tokenizer.json", encoding="utf-8") as f:
    t = json.load(f)
with open(f"{SRC_DIR}/new_merges.json", encoding="utf-8") as f:
    nm = json.load(f)

m = t["model"]
merges, vocab = m["merges"], m["vocab"]
assert len(nm) == 40000 and len(vocab) == BASE_ROWS + len(nm), (len(nm), len(vocab))
base_merges = len(merges) - len(nm)
for i, (a, b, tid, _) in enumerate(nm):
    assert tid == BASE_ROWS + i, ("id", i, tid)
    assert merges[base_merges + i] == [a, b], ("merge", i)
    assert vocab[a + b] == tid, ("vocab", i)

n_rows = BASE_ROWS + K
m["merges"] = merges[: base_merges + K]
m["vocab"] = {tok: i for tok, i in vocab.items() if i < n_rows}
assert len(m["vocab"]) == n_rows
assert sorted(m["vocab"].values()) == list(range(n_rows))
for a, b, tid, _ in nm[:K]:
    assert a in m["vocab"] and b in m["vocab"] and a + b in m["vocab"]
for at in t["added_tokens"]:
    assert m["vocab"][at["content"]] == at["id"], at

os.makedirs(OUT_DIR, exist_ok=True)
path = f"{OUT_DIR}/tokenizer.json"
with open(path, "w", encoding="utf-8") as f:
    json.dump(t, f, ensure_ascii=False)
with open(path, "rb") as f:
    sha = hashlib.sha256(f.read()).hexdigest()[:16]

tok = Tokenizer.from_file(path)
print(f"base merges {base_merges}, kept {len(m['merges'])}, vocab {len(m['vocab'])}, file sha {sha}")


def load(p):
    docs = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            docs.append(d["text"] if "text" in d else max((v for v in d.values() if isinstance(v, str)), key=len))
    return docs


ref = None
with open("results/runs.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r.get("type") == "continued_bpe":
            ref = {c["merges"]: c for c in r["checkpoints"]}[K]

res, rts = {}, {}
for name, p in [("wiki", "data/kn_wiki_heldout.jsonl"), ("web", "data/kn_web_heldout.jsonl")]:
    docs = load(p)
    enc = tok.encode_batch(docs, add_special_tokens=False)
    res[name] = sum(len(e.ids) for e in enc) / sum(len(d.split()) for d in docs)
    rts[name] = sum(tok.decode(e.ids, skip_special_tokens=False) == d for e, d in zip(enc[:300], docs[:300]))
    print(f"{name}: {res[name]:.4f} tok/word (logged {ref[name]:.4f}, gate limit {0.9 * GATE[name]:.4f}), roundtrip {rts[name]}/300, docs {len(docs)}")

padded = math.ceil(n_rows / 128) * 128
print("padded rows", padded)
for name in res:
    assert abs(res[name] - ref[name]) < 1e-3, (name, res[name], ref[name])
    assert res[name] <= 0.9 * GATE[name], name
    assert rts[name] == 300, name
assert padded == 167680

record = {
    "type": "tokenizer_16k", "new_tokens": K, "vocab": n_rows, "padded_rows": padded, "path": path, "sha256_16": sha,
    "wiki_tpw": round(res["wiki"], 4), "web_tpw": round(res["web"], 4), "roundtrip_300": [rts["wiki"], rts["web"]],
}
with open("results/runs.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(record) + "\n")
print("OK")
