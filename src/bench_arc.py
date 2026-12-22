import argparse
import gc
import json

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

torch.set_grad_enabled(False)

REPO = "Qwen/Qwen3-1.7B"
REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
EXT_DIR = "data/kannada_qwen3_1.7b_warmup"
EXT_TOK = "data/qwen3_kn_ext16k/tokenizer.json"
BOS = 151643
R = 151669
V = R + 16000
AREPO = "Indic-Benchmark/kannada-arc-c-2.5k"
AREV = "49cec2350e29474bfaa3267734930df7d15136ab"

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()

device = "cpu"
if torch.backends.mps.is_available():
    try:
        a = torch.ones(8, 8, dtype=torch.bfloat16, device="mps")
        (a @ a).cpu()
        device = "mps"
    except Exception as e:
        print("mps bf16 failed:", str(e)[:100])
print("device", device, "limit", args.limit, flush=True)

rows = pq.read_table(hf_hub_download(AREPO, "data/train-00000-of-00001.parquet", repo_type="dataset", revision=AREV)).to_pylist()
items, dropped = [], 0
for r in rows:
    q = r["question"]
    labels = [c["label"] for c in q["choices"]]
    if r["answerKey"] not in labels or any(l not in "ABCDE" or len(l) != 1 for l in labels) or not q["stem"] or not q["stem"].strip() or any(not c["text"] or not c["text"].strip() for c in q["choices"]):
        dropped += 1
        continue
    ctx = "Q: " + q["stem"].strip() + "\n" + "".join(f"{c['label']}: {c['text'].strip()}\n" for c in q["choices"]) + "Answer:"
    items.append({"ctx": ctx, "conts": [" " + l for l in labels], "gold": labels.index(r["answerKey"])})
if args.limit:
    items = items[: args.limit]
chance = float(np.mean([1 / len(it["conts"]) for it in items]))
print("items", len(items), "dropped rows", dropped, "chance", round(chance, 3), flush=True)

orig_tok = Tokenizer.from_file(hf_hub_download(REPO, "tokenizer.json", revision=REV))
ext_tok = Tokenizer.from_file(EXT_TOK)
for t in (orig_tok, ext_tok):
    for c in (" A", " B", " C", " D", " E"):
        assert len(t.encode(c, add_special_tokens=False).ids) == 1, c


def score(model, tok, valid, item):
    ids = [BOS] + tok.encode(item["ctx"], add_special_tokens=False).ids
    out = model(input_ids=torch.tensor([ids], device=device), logits_to_keep=1)
    lp = torch.log_softmax(out.logits[0, -1, :valid].float(), -1)
    return [lp[tok.encode(c, add_special_tokens=False).ids[0]].item() for c in item["conts"]], len(ids)


def run(model, tok, valid, label):
    correct, ntoks = [], []
    for i, it in enumerate(items):
        lls, nt = score(model, tok, valid, it)
        correct.append(int(int(np.argmax(lls)) == it["gold"]))
        ntoks.append(nt)
        if (i + 1) % 250 == 0:
            print(f"  {label} {i + 1}/{len(items)} acc so far {np.mean(correct):.3f}", flush=True)
    print(f"{label}: acc {np.mean(correct):.4f} on {len(items)}, mean tokens {np.mean(ntoks):.0f}", flush=True)
    return {"correct": correct, "ntoks": ntoks}


m = AutoModelForCausalLM.from_pretrained(EXT_DIR, dtype=torch.bfloat16).to(device).eval()
assert m.get_input_embeddings().weight.shape[0] == 167680
res_e = run(m, ext_tok, V, "adapted")
del m
gc.collect()
if device == "mps":
    torch.mps.empty_cache()
m = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.bfloat16).to(device).eval()
res_o = run(m, orig_tok, R, "orig")

rng = np.random.default_rng(20261222)


def boot(x, n=2000):
    idx = rng.integers(0, len(x), size=(n, len(x)))
    mm = x[idx].mean(1)
    return [float(np.percentile(mm, 2.5)), float(np.percentile(mm, 97.5))]


co, ce = np.array(res_o["correct"]), np.array(res_e["correct"])
d = ce - co
o = {"n": int(len(co)), "dropped_rows": dropped, "chance": chance, "acc_orig": float(co.mean()), "ci_orig": boot(co), "acc_adapted": float(ce.mean()), "ci_adapted": boot(ce),
     "diff": float(d.mean()), "diff_ci": boot(d), "mean_tokens_orig": float(np.mean(res_o["ntoks"])), "mean_tokens_adapted": float(np.mean(res_e["ntoks"]))}
o["token_reduction"] = o["mean_tokens_orig"] / o["mean_tokens_adapted"]
print()
print(f"arc_kn n={o['n']} dropped {dropped} chance {chance:.3f}  orig {o['acc_orig']:.3f} {o['ci_orig'][0]:.3f}-{o['ci_orig'][1]:.3f}  adapted {o['acc_adapted']:.3f} {o['ci_adapted'][0]:.3f}-{o['ci_adapted'][1]:.3f}  "
      f"diff {o['diff']:+.3f} ({o['diff_ci'][0]:+.3f}, {o['diff_ci'][1]:+.3f})  tokens {o['token_reduction']:.2f}x fewer")
if args.limit:
    print("smoke test only, nothing logged")
else:
    rec = {"type": "gate5_arc", "device": device, "dtype": "bfloat16", "torch": torch.__version__, "model_revision": REV, "adapted_model": EXT_DIR, "dataset": AREPO, "dataset_revision": AREV,
           "scoring": "letter logits after 'Q: {stem}\\nA: ..\\nB: ..\\nAnswer:'; rows whose answerKey is not among the choice labels, or with a missing stem or choice text, are dropped", "bootstrap": "2000 resamples over examples", "result": o}
    with open("results/runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    with open("results/gate5_arc_perexample.json", "w") as f:
        json.dump({"orig": res_o, "adapted": res_e}, f)
    print("logged")
