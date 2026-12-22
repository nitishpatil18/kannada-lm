import json
import random
from collections import Counter

import numpy as np
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

REPO = "Divyanshu/indicxnli"
REV = "7092c27872e919f31d0496fb8b9c47bd2cba3f6c"
QREPO = "Qwen/Qwen3-1.7B"
QREV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
EXT_TOK = "data/qwen3_kn_ext16k/tokenizer.json"
WORDS = [" yes", " maybe", " no"]


def read(path):
    txt = open(path, encoding="utf-8").read()
    try:
        d = json.loads(txt)
        if isinstance(d, dict):
            for v in d.values():
                if isinstance(v, list):
                    return v
            return [d]
        return d
    except json.JSONDecodeError:
        return [json.loads(l) for l in txt.splitlines() if l.strip()]


def load(split):
    return read(hf_hub_download(REPO, f"forward/{split}/xnli_kn.json", repo_type="dataset", revision=REV))


def prompt(r):
    return f"Premise: {r['premise'].strip()}\nHypothesis: {r['hypothesis'].strip()}\nAnswer:"


def stats(lens):
    a = np.array(lens)
    return {"mean": float(a.mean()), "p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99)), "max": int(a.max())}


train, dev, test = load("train"), load("dev"), load("test")
print("rows train/dev/test", len(train), len(dev), len(test))
print("columns", sorted(train[0].keys()))
print("train labels", dict(Counter(int(r["label"]) for r in train)))
key = lambda r: (r["premise"].strip(), r["hypothesis"].strip())
tk = {key(r) for r in train}
tp = {r["premise"].strip() for r in train}
overlap = {
    "pair_train_in_test": sum(key(r) in tk for r in test), "pair_train_in_dev": sum(key(r) in tk for r in dev),
    "premise_train_in_test": sum(r["premise"].strip() in tp for r in test), "premise_train_in_dev": sum(r["premise"].strip() in tp for r in dev),
}
print("overlap", overlap)

orig = Tokenizer.from_file(hf_hub_download(QREPO, "tokenizer.json", revision=QREV))
ext = Tokenizer.from_file(EXT_TOK)
for name, t in (("orig", orig), ("ext", ext)):
    print(name, "label word token counts", {w: len(t.encode(w, add_special_tokens=False).ids) for w in WORDS})


def lens(t, rows):
    return [1 + len(e.ids) for e in t.encode_batch([prompt(r) for r in rows], add_special_tokens=False)]


sample = random.Random(20261222).sample(train, 5000)
sets = {"train_sample5000": sample, "dev": dev, "test": test}
tok_stats = {}
for sname, rows in sets.items():
    lo, le = lens(orig, rows), lens(ext, rows)
    tok_stats[sname] = {"orig": stats(lo), "ext": stats(le), "reduction_of_means": float(np.mean(lo) / np.mean(le))}
    print(sname, "orig mean", round(tok_stats[sname]["orig"]["mean"], 1), "p99", tok_stats[sname]["orig"]["p99"], "max", tok_stats[sname]["orig"]["max"],
          "| ext mean", round(tok_stats[sname]["ext"]["mean"], 1), "p99", tok_stats[sname]["ext"]["p99"], "max", tok_stats[sname]["ext"]["max"],
          "| reduction", round(tok_stats[sname]["reduction_of_means"], 2))

rec = {"type": "gate5_xnli_prep", "note": "data stats only, no model was run", "revision": REV,
       "rows": {"train": len(train), "dev": len(dev), "test": len(test)},
       "train_labels": {str(k): v for k, v in Counter(int(r["label"]) for r in train).items()},
       "overlap": overlap, "prompt": "Premise: {premise}\\nHypothesis: {hypothesis}\\nAnswer:", "label_words": WORDS,
       "sample_seed": 20261222, "tokens_include_bos": True, "tokens": tok_stats}
with open("results/runs.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(rec) + "\n")
print("logged")
