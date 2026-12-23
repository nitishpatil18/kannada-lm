"""English code-switching probe, report only (plan locked in SPEC.md).

100 held-out English document openings (first 30 words) are continued by the
original and the adapted model. Counts outputs with at least one Kannada
character, at repetition penalty 1.0 and 1.1. Sampling uses each model's own
default generation settings, seed reset to 0 before every generation.
"""
import argparse
import gc
import hashlib
import json
import math
import platform
import re

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
KN = re.compile("[\u0c80-\u0cff]")

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--new-tokens", type=int, default=120)
ap.add_argument("--adapted", default="data/kannada_qwen3_1.7b_warmup")
ap.add_argument("--docs", default="data/pack/en_heldout_docs.jsonl")
ap.add_argument("--out", default="results/english_leak_detail.json")
ap.add_argument("--log", action="store_true")
args = ap.parse_args()
device = "mps" if torch.backends.mps.is_available() else "cpu"
dtype = torch.bfloat16


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:16]


texts = [json.loads(l)["text"] for l in open(args.docs)]
long_docs = [t for t in texts if len(t.split()) >= 30]
skipped = len(texts) - len(long_docs)
long_docs.sort(key=lambda t: hashlib.md5(t.encode()).hexdigest())
prompts = [" ".join(t.split()[:30]) for t in long_docs[: args.n]]
print("prompts", len(prompts), "docs skipped (under 30 words)", skipped, flush=True)


def run(name, src, rev):
    kw = {"revision": rev} if rev else {}
    tok = AutoTokenizer.from_pretrained(src, **kw)
    m = AutoModelForCausalLM.from_pretrained(src, dtype=dtype, **kw).to(device).eval()
    gc_ = m.generation_config
    gen_cfg = {k: getattr(gc_, k, None) for k in ("do_sample", "temperature", "top_k", "top_p")}
    out_by_rp = {}
    for rp in (1.0, 1.1):
        rows = []
        for i, p in enumerate(prompts):
            ids = tok(p, return_tensors="pt").to(device)
            torch.manual_seed(0)
            with torch.no_grad():
                out = m.generate(**ids, max_new_tokens=args.new_tokens, repetition_penalty=rp)
            txt = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
            rows.append({"prompt_idx": i, "kn_chars": len(KN.findall(txt)), "text": txt})
        k = sum(r["kn_chars"] > 0 for r in rows)
        lo, hi = wilson(k, len(rows))
        stats = {"n": len(rows), "n_with_kannada": k, "share": k / len(rows), "wilson_lo": lo, "wilson_hi": hi,
                 "mean_kn_chars": sum(r["kn_chars"] for r in rows) / len(rows),
                 "max_kn_chars": max(r["kn_chars"] for r in rows)}
        out_by_rp[str(rp)] = {"stats": stats, "rows": rows}
        print(name, "rep_penalty", rp, "| with kannada", k, "of", len(rows), "| share", round(k / len(rows), 3),
              "| ci", round(lo, 3), round(hi, 3), "| mean chars", round(stats["mean_kn_chars"], 1), flush=True)
    del m
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return out_by_rp, gen_cfg


o, o_cfg = run("original", "Qwen/Qwen3-1.7B", REV)
a, a_cfg = run("adapted", args.adapted, None)

paired = {}
for rp in ("1.0", "1.1"):
    ko = [r["kn_chars"] > 0 for r in o[rp]["rows"]]
    ka = [r["kn_chars"] > 0 for r in a[rp]["rows"]]
    paired[rp] = {"both": sum(x and y for x, y in zip(ko, ka)),
                  "adapted_only": sum(y and not x for x, y in zip(ko, ka)),
                  "original_only": sum(x and not y for x, y in zip(ko, ka))}

rec = {
    "type": "english_codeswitch_probe",
    "hardware": f"{device} {platform.machine()}",
    "dtype": "bf16",
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "model_revision": REV,
    "adapted_model_sha256_16": sha16(args.adapted + "/model.safetensors"),
    "adapted_tokenizer_sha256_16": sha16(args.adapted + "/tokenizer.json"),
    "n_prompts": len(prompts),
    "docs_skipped_under_30_words": skipped,
    "new_tokens": args.new_tokens,
    "gen_config_original": o_cfg,
    "gen_config_adapted": a_cfg,
    "original": {rp: o[rp]["stats"] for rp in o},
    "adapted": {rp: a[rp]["stats"] for rp in a},
    "paired": paired,
}
print(json.dumps(rec, indent=1))
json.dump({"prompts": prompts, "original": o, "adapted": a}, open(args.out, "w"), ensure_ascii=False, indent=1)
if args.log:
    with open("results/runs.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("logged")
