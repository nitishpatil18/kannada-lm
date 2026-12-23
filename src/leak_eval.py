"""English code-switching evaluation of one model (plan locked in SPEC.md, v2 section).

Continues english document openings (first 30 words) from the held-out english docs,
ranked --start to --start + --n by md5 of the text. Counts outputs with at least one
Kannada character. Default sampling settings of the model, seed reset to 0 before every
generation, bf16 on mps.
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
ap.add_argument("--src", required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--hub", action="store_true", help="load src from the hub at the pinned revision")
ap.add_argument("--start", type=int, default=100)
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--penalties", default="1.0")
ap.add_argument("--new-tokens", type=int, default=120)
ap.add_argument("--docs", default="data/pack/en_heldout_docs.jsonl")
ap.add_argument("--log", action="store_true")
args = ap.parse_args()
device = "mps" if torch.backends.mps.is_available() else "cpu"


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
docs = [t for t in texts if len(t.split()) >= 30]
docs.sort(key=lambda t: hashlib.md5(t.encode()).hexdigest())
prompts = [" ".join(t.split()[:30]) for t in docs[args.start : args.start + args.n]]
print("label", args.label, "prompts", len(prompts), "from rank", args.start + 1, flush=True)

kw = {"revision": REV} if args.hub else {}
tok = AutoTokenizer.from_pretrained(args.src, **kw)
m = AutoModelForCausalLM.from_pretrained(args.src, dtype=torch.bfloat16, **kw).to(device).eval()
gcfg = {k: getattr(m.generation_config, k, None) for k in ("do_sample", "temperature", "top_k", "top_p")}
results, detail = {}, {}
for rp in [float(x) for x in args.penalties.split(",")]:
    rows = []
    for i, p in enumerate(prompts):
        ids = tok(p, return_tensors="pt").to(device)
        torch.manual_seed(0)
        with torch.no_grad():
            out = m.generate(**ids, max_new_tokens=args.new_tokens, repetition_penalty=rp)
        txt = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        rows.append({"prompt_idx": args.start + i, "kn_chars": len(KN.findall(txt)), "text": txt})
    k = sum(r["kn_chars"] > 0 for r in rows)
    lo, hi = wilson(k, len(rows))
    results[str(rp)] = {"n": len(rows), "n_with_kannada": k, "share": k / len(rows), "wilson_lo": lo, "wilson_hi": hi,
                        "mean_kn_chars": sum(r["kn_chars"] for r in rows) / len(rows),
                        "max_kn_chars": max(r["kn_chars"] for r in rows)}
    detail[str(rp)] = rows
    print(args.label, "rep_penalty", rp, "| with kannada", k, "of", len(rows), "| share", round(k / len(rows), 3),
          "| ci", round(lo, 3), round(hi, 3), "| mean chars", round(results[str(rp)]["mean_kn_chars"], 2), flush=True)

rec = {"type": "english_leak_eval", "label": args.label, "src": args.src, "hub_revision": REV if args.hub else None,
       "model_sha256_16": None if args.hub else sha16(args.src + "/model.safetensors"),
       "hardware": f"{device} {platform.machine()}", "dtype": "bf16", "torch": torch.__version__,
       "transformers": transformers.__version__, "rank_start": args.start + 1, "n_prompts": len(prompts),
       "new_tokens": args.new_tokens, "gen_config": gcfg, "results": results}
print(json.dumps(rec))
json.dump({"prompts": prompts, "rows": detail}, open(f"results/english_leak_eval_{args.label}.json", "w"), ensure_ascii=False, indent=1)
if args.log:
    with open("results/runs.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("logged")
