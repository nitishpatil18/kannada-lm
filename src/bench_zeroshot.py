import argparse
import gc
import json

import numpy as np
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
REVS = {
    "facebook/belebele": "c8e56b6fb6e58e7000e648ffb8828375ac7c059b",
    "ai4bharat/IndicSentiment": "dc8f3f66886531c6897fedffca1e938a68fc5013",
    "ai4bharat/IndicCOPA": "d356ef19a4eb287e88a51d07a56b73ba88c7f188",
}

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


def get(repo, fn):
    return read(hf_hub_download(repo, fn, repo_type="dataset", revision=REVS[repo]))


def build_tasks():
    tasks = {}
    items = []
    for r in get("facebook/belebele", "data/kan_Knda.jsonl"):
        ctx = (f"P: {r['flores_passage'].strip()}\nQ: {r['question'].strip()}\nA: {r['mc_answer1'].strip()}\n"
               f"B: {r['mc_answer2'].strip()}\nC: {r['mc_answer3'].strip()}\nD: {r['mc_answer4'].strip()}\nAnswer:")
        items.append({"ctx": ctx, "conts": [" A", " B", " C", " D"], "gold": int(r["correct_answer_num"]) - 1, "mode": "letters"})
    tasks["belebele"] = items
    items = []
    for r in get("ai4bharat/IndicCOPA", "data/test.kn.jsonl"):
        conn = "ಏಕೆಂದರೆ" if r["question"] == "cause" else "ಆದ್ದರಿಂದ"
        prem = r["premise"].strip().rstrip(".").rstrip()
        items.append({"ctx": f"{prem} {conn}", "conts": [" " + r["choice1"].strip(), " " + r["choice2"].strip()], "gold": int(r["label"]), "mode": "cloze"})
    tasks["indiccopa"] = items
    items = []
    for r in get("ai4bharat/IndicSentiment", "data/test/kn.json"):
        if r["LABEL"] not in ("Positive", "Negative"):
            continue
        items.append({"ctx": f"Review: {r['INDIC REVIEW'].strip()}\nSentiment:", "conts": [" Positive", " Negative"], "gold": 0 if r["LABEL"] == "Positive" else 1, "mode": "fixed"})
    tasks["indicsentiment"] = items
    if args.limit:
        tasks = {k: v[: args.limit] for k, v in tasks.items()}
    return tasks


def score(model, tok, valid, item):
    ctx_ids = [BOS] + tok.encode(item["ctx"], add_special_tokens=False).ids
    if item["mode"] == "letters":
        out = model(input_ids=torch.tensor([ctx_ids], device=device), logits_to_keep=1)
        lp = torch.log_softmax(out.logits[0, -1, :valid].float(), -1)
        return [lp[tok.encode(c, add_special_tokens=False).ids[0]].item() for c in item["conts"]], len(ctx_ids)
    lls, ntok = [], 0
    for c in item["conts"]:
        c_ids = tok.encode(c, add_special_tokens=False).ids
        out = model(input_ids=torch.tensor([ctx_ids + c_ids], device=device), logits_to_keep=len(c_ids) + 1)
        lp = torch.log_softmax(out.logits[0, : len(c_ids), :valid].float(), -1)
        ll = lp[torch.arange(len(c_ids)), torch.tensor(c_ids, device=device)].sum().item()
        lls.append(ll / len(c.encode("utf-8")) if item["mode"] == "cloze" else ll)
        ntok = max(ntok, len(ctx_ids) + len(c_ids))
    return lls, ntok


def run(model, tok, valid, tasks, label):
    res = {}
    for name, items in tasks.items():
        correct, ntoks = [], []
        for i, it in enumerate(items):
            lls, nt = score(model, tok, valid, it)
            correct.append(int(int(np.argmax(lls)) == it["gold"]))
            ntoks.append(nt)
            if (i + 1) % 100 == 0:
                print(f"  {label} {name} {i + 1}/{len(items)} acc so far {np.mean(correct):.3f}", flush=True)
        res[name] = {"correct": correct, "ntoks": ntoks}
        print(f"{label} {name}: acc {np.mean(correct):.4f} on {len(items)}, mean tokens {np.mean(ntoks):.0f}", flush=True)
    return res


tasks = build_tasks()
print({k: len(v) for k, v in tasks.items()}, flush=True)
orig_tok = Tokenizer.from_file(hf_hub_download(REPO, "tokenizer.json", revision=REV))
ext_tok = Tokenizer.from_file(EXT_TOK)
for t in (orig_tok, ext_tok):
    for c in (" A", " B", " C", " D"):
        assert len(t.encode(c, add_special_tokens=False).ids) == 1, c

m = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.bfloat16).to(device).eval()
res_o = run(m, orig_tok, R, tasks, "orig")
del m
gc.collect()
if device == "mps":
    torch.mps.empty_cache()
m = AutoModelForCausalLM.from_pretrained(EXT_DIR, dtype=torch.bfloat16).to(device).eval()
assert m.get_input_embeddings().weight.shape[0] == 167680
res_e = run(m, ext_tok, V, tasks, "adapted")

rng = np.random.default_rng(20261221)


def boot(x, n=2000):
    idx = rng.integers(0, len(x), size=(n, len(x)))
    mm = x[idx].mean(1)
    return [float(np.percentile(mm, 2.5)), float(np.percentile(mm, 97.5))]


out = {}
print()
for name in tasks:
    co = np.array(res_o[name]["correct"])
    ce = np.array(res_e[name]["correct"])
    chance = 1 / len(tasks[name][0]["conts"])
    d = ce - co
    out[name] = {
        "n": int(len(co)), "chance": chance, "acc_orig": float(co.mean()), "ci_orig": boot(co), "acc_adapted": float(ce.mean()), "ci_adapted": boot(ce),
        "diff": float(d.mean()), "diff_ci": boot(d), "mean_tokens_orig": float(np.mean(res_o[name]["ntoks"])),
        "mean_tokens_adapted": float(np.mean(res_e[name]["ntoks"])),
    }
    o = out[name]
    o["token_reduction"] = o["mean_tokens_orig"] / o["mean_tokens_adapted"]
    print(f"{name:<15} n={o['n']:<5} chance {chance:.2f}  orig {o['acc_orig']:.3f} {o['ci_orig'][0]:.3f}-{o['ci_orig'][1]:.3f}  "
          f"adapted {o['acc_adapted']:.3f} {o['ci_adapted'][0]:.3f}-{o['ci_adapted'][1]:.3f}  diff {o['diff']:+.3f} ({o['diff_ci'][0]:+.3f}, {o['diff_ci'][1]:+.3f})  tokens {o['token_reduction']:.2f}x fewer")

if args.limit:
    print("smoke test only, nothing logged")
else:
    rec = {"type": "gate5_zeroshot", "device": device, "dtype": "bfloat16", "torch": torch.__version__, "model_revision": REV, "adapted_model": EXT_DIR,
           "revisions": REVS, "scoring": "belebele: letter logits after the standard P/Q/A-D/Answer prompt; indiccopa: byte-normalized loglik after a kannada because/therefore connector; indicsentiment: english Positive/Negative labels after 'Review: ...\\nSentiment:'",
           "bootstrap": "2000 resamples over examples", "tasks": out}
    with open("results/runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    with open("results/gate5_zeroshot_perexample.json", "w") as f:
        json.dump({"orig": res_o, "adapted": res_e}, f)
    print("logged")
