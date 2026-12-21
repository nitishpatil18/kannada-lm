import argparse
import gc
import hashlib
import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

torch.set_grad_enabled(False)

REPO = "Qwen/Qwen3-1.7B"
REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
EXT_DIR = "data/qwen3_1.7b_kn16k_init"
EXT_TOK = "data/qwen3_kn_ext16k/tokenizer.json"
ART_TOK = "artifacts/tokenizer_kn16k.json"
BOS = 151643
R = 151669
K = 16000
V = R + K
CHARS = 1500
GATES = {"wiki": 1.05, "web": 1.05, "en": 1.02}
FILES = {
    "wiki": "data/kn_wiki_heldout.jsonl",
    "web": "data/kn_web_heldout.jsonl",
    "en": "data/pack/en_heldout_docs.jsonl",
}

ap = argparse.ArgumentParser()
ap.add_argument("--rows", default="runs/warmup_main/new_rows_step1190.pt")
ap.add_argument("--rows-sha", default="6ebf2f634bebf762")
ap.add_argument("--label", default="after_warmup")
ap.add_argument("--n-docs", type=int, default=100)
args = ap.parse_args()

device = "cpu"
if torch.backends.mps.is_available():
    try:
        a = torch.ones(8, 8, dtype=torch.bfloat16, device="mps")
        (a @ a).cpu()
        device = "mps"
    except Exception as e:
        print("mps bf16 failed:", str(e)[:100])
print("device", device, "docs per set", args.n_docs, flush=True)

# integrity checks before any heavy work
assert open(EXT_TOK, "rb").read() == open(ART_TOK, "rb").read(), "tokenizer files differ"
o = torch.load(args.rows, map_location="cpu")
new = o["new"]
assert new.shape == (K, 2048) and new.dtype == torch.float32 and bool(torch.isfinite(new).all())
sha = hashlib.sha256(new.contiguous().numpy().tobytes()).hexdigest()[:16]
assert sha == args.rows_sha, (sha, args.rows_sha)
print("rows ok: step", o.get("step"), "tag", o.get("tag"), "sha256_16", sha, flush=True)


def load_docs(p, n):
    out = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            t = d["text"] if "text" in d else max((v for v in d.values() if isinstance(v, str)), key=len)
            if len(t) >= CHARS:
                t = t[:CHARS]
                if " " in t:
                    t = t[: t.rfind(" ")]
                out.append(t)
            if len(out) == n:
                break
    assert len(out) == n, (p, len(out))
    return out


sets = {k: load_docs(p, args.n_docs) for k, p in FILES.items()}
n_bytes = {k: sum(len(t.encode("utf-8")) for t in v) for k, v in sets.items()}
print("docs", {k: len(v) for k, v in sets.items()}, "bytes", n_bytes, flush=True)


def evaluate(model, tok, valid_rows, label):
    out = {}
    for name, docs in sets.items():
        nlls, ntoks = [], []
        for i, t in enumerate(docs):
            ids = [BOS] + tok.encode(t, add_special_tokens=False).ids
            x = torch.tensor([ids], device=device)
            logits = model(input_ids=x).logits[0]
            L = len(ids)
            nll = 0.0
            for s in range(0, L - 1, 512):
                e = min(s + 512, L - 1)
                lg = logits[s:e, :valid_rows].float()
                nll += F.cross_entropy(lg, x[0, s + 1 : e + 1], reduction="sum").item()
            nlls.append(nll)
            ntoks.append(L - 1)
            if (i + 1) % 20 == 0:
                print(f"  {label} {name} {i + 1}/{len(docs)}", flush=True)
        out[name] = {"nll": nlls, "tokens": ntoks}
        print(f"{label} {name}: {sum(nlls) / math.log(2) / n_bytes[name]:.4f} bits/byte, {sum(ntoks)} tokens", flush=True)
    return out


orig_tok = Tokenizer.from_file(hf_hub_download(REPO, "tokenizer.json", revision=REV))
ext_tok = Tokenizer.from_file(EXT_TOK)
assert orig_tok.token_to_id("<|endoftext|>") == BOS and ext_tok.token_to_id("<|endoftext|>") == BOS

m = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.bfloat16).to(device).eval()
res_o = evaluate(m, orig_tok, R, "orig")
del m
gc.collect()
if device == "mps":
    torch.mps.empty_cache()

m = AutoModelForCausalLM.from_pretrained(EXT_DIR, dtype=torch.bfloat16).to(device).eval()
emb = m.get_input_embeddings().weight
assert emb.shape[0] == 167680
emb.data[R:V] = new.to(device=device, dtype=emb.dtype)
tied = m.lm_head.weight.data_ptr() == emb.data_ptr()
if not tied:
    m.lm_head.weight.data[R:V] = new.to(device=device, dtype=m.lm_head.weight.dtype)
print("tied lm_head:", tied, flush=True)
res_e = evaluate(m, ext_tok, V, "ext_" + args.label)

rng = np.random.default_rng(20261221)
rec_sets = {}
perdoc = {}
print()
for name in sets:
    a = np.array(res_o[name]["nll"])
    b = np.array(res_e[name]["nll"])
    ratio = float(b.sum() / a.sum())
    idx = rng.integers(0, len(a), size=(2000, len(a)))
    boots = b[idx].sum(1) / a[idx].sum(1)
    lo, hi = (float(v) for v in np.percentile(boots, [2.5, 97.5]))
    bpb_o = float(a.sum() / math.log(2) / n_bytes[name])
    bpb_e = float(b.sum() / math.log(2) / n_bytes[name])
    tok_o = int(sum(res_o[name]["tokens"]))
    tok_e = int(sum(res_e[name]["tokens"]))
    ok = bool(ratio <= GATES[name])
    rec_sets[name] = {
        "docs": len(a), "bytes": n_bytes[name], "bpb_orig": bpb_o, "bpb_ext": bpb_e,
        "ratio": ratio, "ci95": [lo, hi], "gate": GATES[name], "pass": ok,
        "ci_upper_pass": bool(hi <= GATES[name]), "tokens_orig": tok_o, "tokens_ext": tok_e,
        "token_reduction": tok_o / tok_e,
    }
    perdoc[name] = {"orig": res_o[name], "ext": res_e[name]}
    print(f"{name:<5} orig {bpb_o:.4f}  ext {bpb_e:.4f}  ratio {ratio:.4f}  ci95 [{lo:.4f}, {hi:.4f}]  gate <= {GATES[name]}  {'PASS' if ok else 'FAIL'}  tokens {tok_o / tok_e:.2f}x fewer")

all_pass = all(v["pass"] for v in rec_sets.values())
print()
print(f"GATE4 {args.label}: {'PASS' if all_pass else 'FAIL'} (mechanical, thresholds from SPEC.md)")

record = {
    "type": "gate4_eval", "label": args.label, "rows_file": args.rows, "rows_sha256_16": sha,
    "device": device, "dtype": "bfloat16", "torch": torch.__version__, "n_docs": args.n_docs,
    "chars_per_doc": CHARS, "model_revision": REV, "tokenizer_file": EXT_TOK,
    "note": "held-out sets; original scored in the same run; logits restricted to real vocab rows; bootstrap over docs, 2000 resamples",
    "sets": rec_sets, "gate4_pass": all_pass,
}
with open("results/runs.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(record) + "\n")
with open(f"results/gate4_{args.label}_perdoc.json", "w", encoding="utf-8") as f:
    json.dump(perdoc, f)
print("logged")
