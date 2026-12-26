"""Kannada script drift probe (report only, plan locked in SPEC.md before running).

Continues the first 10 words of held-out Kannada wikipedia documents and measures how often the
continuation drifts into another indic script or contains broken characters.
"""
import argparse
import hashlib
import json
import math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
SCRIPTS = {
    "kannada": (0x0C80, 0x0CFF), "devanagari": (0x0900, 0x097F), "bengali": (0x0980, 0x09FF),
    "gurmukhi": (0x0A00, 0x0A7F), "gujarati": (0x0A80, 0x0AFF), "oriya": (0x0B00, 0x0B7F),
    "tamil": (0x0B80, 0x0BFF), "telugu": (0x0C00, 0x0C7F), "malayalam": (0x0D00, 0x0D7F),
    "sinhala": (0x0D80, 0x0DFF),
}

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--hub", action="store_true", help="load src from the hub at the pinned revision")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--start", type=int, default=0, help="offset into the md5-sorted eligible list")
ap.add_argument("--new-tokens", type=int, default=120)
ap.add_argument("--docs", default="data/kn_wiki_heldout.jsonl")
ap.add_argument("--log", action="store_true")
args = ap.parse_args()


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def count(text):
    c = dict.fromkeys(SCRIPTS, 0)
    latin = 0
    for ch in text:
        o = ord(ch)
        for k, (a, b) in SCRIPTS.items():
            if a <= o <= b:
                c[k] += 1
                break
        else:
            if ch.isalpha() and o < 0x250:
                latin += 1
    return c, latin, text.count("\ufffd")


docs = []
for line in open(args.docs, encoding="utf-8"):
    if line.strip():
        d = json.loads(line)
        assert isinstance(d, dict) and "text" in d, list(d.keys()) if isinstance(d, dict) else type(d)
        docs.append(d["text"])
elig = [t for t in docs if len(t.split()) >= 10]
elig.sort(key=lambda t: hashlib.md5(t.encode("utf-8")).hexdigest())
prompts = [" ".join(t.split()[:10]) for t in elig[args.start : args.start + args.n]]
print(f"{len(docs)} docs, {len(elig)} eligible, {len(prompts)} prompts", flush=True)

kw = {"revision": REV} if args.hub else {}
tok = AutoTokenizer.from_pretrained(args.src, **kw)
model = AutoModelForCausalLM.from_pretrained(args.src, dtype=torch.bfloat16, **kw)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
model.to(dev)

rows = []
for i, p in enumerate(prompts):
    ids = tok(p, return_tensors="pt").to(dev)
    torch.manual_seed(0)
    out = model.generate(**ids, max_new_tokens=args.new_tokens, do_sample=True, temperature=0.6,
                         top_k=20, top_p=0.95, repetition_penalty=1.0)
    cont = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    c, latin, fffd = count(cont)
    other = sum(v for k, v in c.items() if k != "kannada")
    den = c["kannada"] + other + latin
    rows.append({"prompt": p, "text": cont, "chars": c, "latin": latin, "fffd": fffd, "other_indic": other,
                 "kn_share": (c["kannada"] / den) if den else None})
    if i < 3:
        print("  sample:", repr(cont[:90]), flush=True)
    if (i + 1) % 20 == 0:
        print(f"  {i + 1}/{len(prompts)}", flush=True)

n = len(rows)
a = sum(r["other_indic"] >= 10 for r in rows)
b = sum(r["fffd"] >= 1 for r in rows)
shares = [r["kn_share"] for r in rows if r["kn_share"] is not None]
res = {"n": n, "other_script_ge10": a, "other_script_ci": wilson(a, n), "with_fffd": b, "fffd_ci": wilson(b, n),
       "mean_kn_share": (sum(shares) / len(shares)) if shares else None, "n_with_letters": len(shares)}
print(f"{args.label} | other indic script >=10 chars {a}/{n} ci {res['other_script_ci'][0]:.3f} {res['other_script_ci'][1]:.3f}"
      f" | with U+FFFD {b}/{n} ci {res['fffd_ci'][0]:.3f} {res['fffd_ci'][1]:.3f}"
      f" | mean kannada share {res['mean_kn_share']} (n={len(shares)})")
json.dump({"label": args.label, "rows": rows}, open(f"results/kannada_drift_{args.label}.json", "w"), ensure_ascii=False)
sha = None
if not args.hub:
    sha = hashlib.sha256(open(args.src + "/model.safetensors", "rb").read()).hexdigest()[:16]
rec = {"type": "kannada_drift_probe", "label": args.label, "src": args.src, "hub_revision": REV if args.hub else None,
       "model_sha256_16": sha, "device": dev, "dtype": "bf16", "torch": torch.__version__,
       "n_prompts": n, "start": args.start, "prompt_words": 10, "new_tokens": args.new_tokens, "docs": args.docs,
       "gen_config": {"do_sample": True, "temperature": 0.6, "top_k": 20, "top_p": 0.95, "repetition_penalty": 1.0},
       "results": res}
if args.log:
    with open("results/runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("logged")
