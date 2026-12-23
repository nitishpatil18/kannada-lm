import argparse
import hashlib
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

REPO = "Qwen/Qwen3-1.7B"
REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
XREPO = "Divyanshu/indicxnli"
XREV = "7092c27872e919f31d0496fb8b9c47bd2cba3f6c"
BOS = 151643
R = 151669
V = R + 16000
NROWS = 167680
TOK_SHA = "64ae2e7f0748c442"
ROWS_SHA = "6ebf2f634bebf762"
WORDS = [" yes", " maybe", " no"]
SEED = 20261222
MAX_TRAIN_TOK = 512
MAX_TOK = 640

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=["orig", "adapted"])
ap.add_argument("--tag", required=True)
ap.add_argument("--lr", type=float, required=True)
ap.add_argument("--n-train", type=int, required=True)
ap.add_argument("--dev-n", type=int, default=0, help="0 = all of forward/dev, else a seeded random subset")
ap.add_argument("--eval-test", action="store_true", help="score forward/test (do this once per final model)")
ap.add_argument("--global-batch", type=int, default=32)
ap.add_argument("--micro-batch", type=int, default=8)
ap.add_argument("--eval-batch", type=int, default=16)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--alpha", type=int, default=32)
ap.add_argument("--dropout", type=float, default=0.05)
ap.add_argument("--warmup-steps", type=int, default=10)
ap.add_argument("--ext-tok", default="artifacts/tokenizer_kn16k.json")
ap.add_argument("--rows", default="runs/warmup_main/new_rows_step1190.pt")
ap.add_argument("--rows-sha", default=ROWS_SHA, help="expected sha256_16 of the rows file")
ap.add_argument("--out-root", default="runs")
args = ap.parse_args()
ROWS_SHA = args.rows_sha
assert args.n_train >= args.global_batch and args.global_batch % args.micro_batch == 0

torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)

if torch.cuda.is_available():
    device, dtype = "cuda", torch.float16
else:
    device, dtype = "cpu", torch.bfloat16
    if torch.backends.mps.is_available():
        try:
            a = torch.ones(8, 8, dtype=torch.bfloat16, device="mps")
            (a @ a).cpu()
            device = "mps"
        except Exception as e:
            print("mps bf16 failed:", str(e)[:100])
print("device", device, "dtype", dtype, "model", args.model, flush=True)
out_dir = os.path.join(args.out_root, f"xnli_{args.tag}")
os.makedirs(out_dir, exist_ok=True)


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
    return read(hf_hub_download(XREPO, f"forward/{split}/xnli_kn.json", repo_type="dataset", revision=XREV))


def prompt(r):
    return f"Premise: {r['premise'].strip()}\nHypothesis: {r['hypothesis'].strip()}\nAnswer:"


orig_tok = Tokenizer.from_file(hf_hub_download(REPO, "tokenizer.json", revision=REV))
if args.model == "adapted":
    sha = hashlib.sha256(open(args.ext_tok, "rb").read()).hexdigest()[:16]
    assert sha == TOK_SHA, sha
    tok = Tokenizer.from_file(args.ext_tok)
    valid = V
else:
    tok = orig_tok
    valid = R
wid = []
for w in WORDS:
    e = tok.encode(w, add_special_tokens=False).ids
    assert len(e) == 1, w
    wid.append(e[0])
assert max(wid) < valid


def encode(rows):
    ids = [[BOS] + e.ids for e in tok.encode_batch([prompt(r) for r in rows], add_special_tokens=False)]
    return ids, [int(r["label"]) for r in rows]


train = load("train")
perm = np.random.default_rng(SEED).permutation(len(train))
chosen, pos = [], 0
while len(chosen) < args.n_train and pos < len(perm):
    rows = [train[j] for j in perm[pos: pos + 2048]]
    pos += 2048
    ol = [1 + len(e.ids) for e in orig_tok.encode_batch([prompt(r) for r in rows], add_special_tokens=False)]
    chosen += [r for r, l in zip(rows, ol) if l <= MAX_TRAIN_TOK]
chosen = chosen[: args.n_train]
assert len(chosen) == args.n_train
del train
tr_ids, tr_y = encode(chosen)
print("train rows", len(chosen), "mean tokens", round(float(np.mean([len(x) for x in tr_ids])), 1), "label counts", np.bincount(tr_y).tolist(), flush=True)

dev = load("dev")
if args.dev_n:
    dev = [dev[i] for i in np.random.default_rng(SEED).permutation(len(dev))[: args.dev_n]]
dv_ids, dv_y = encode(dev)
assert max(len(x) for x in dv_ids) <= MAX_TOK
sets = {"dev": (dv_ids, dv_y)}
if args.eval_test:
    te_ids, te_y = encode(load("test"))
    assert max(len(x) for x in te_ids) <= MAX_TOK
    sets["test"] = (te_ids, te_y)


def build():
    try:
        m = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=dtype)
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, torch_dtype=dtype)
    if args.model == "adapted":
        old = m.get_input_embeddings().weight[:R].detach().clone()
        m.resize_token_embeddings(NROWS, mean_resizing=False)
        d = torch.load(args.rows, map_location="cpu")
        new = d["new"].float().contiguous()
        assert new.shape == (16000, 2048)
        assert hashlib.sha256(new.numpy().tobytes()).hexdigest()[:16] == ROWS_SHA
        assert torch.isfinite(new).all() and float(new.abs().max()) < 6e4
        with torch.no_grad():
            w = m.get_input_embeddings().weight
            assert torch.equal(w[:R], old)
            w[R:V] = new.to(w.dtype)
            w[V:] = 0
        assert w.shape[0] == NROWS and m.lm_head.weight is m.get_input_embeddings().weight
        print("adapted model built, rows verified", flush=True)
    return m.to(device)


m = build()
m.config.use_cache = False
m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
cfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, bias="none", task_type="CAUSAL_LM",
                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
pm = get_peft_model(m, cfg)
base = pm.get_base_model()
params = [p for p in pm.parameters() if p.requires_grad]
print("trainable params", sum(p.numel() for p in params), "dtype", params[0].dtype, flush=True)


def last_hidden(batch_ids):
    B, L = len(batch_ids), max(len(x) for x in batch_ids)
    inp = torch.zeros((B, L), dtype=torch.long)
    mask = torch.zeros((B, L), dtype=torch.long)
    for i, x in enumerate(batch_ids):
        inp[i, : len(x)] = torch.tensor(x)
        mask[i, : len(x)] = 1
    inp, mask = inp.to(device), mask.to(device)
    h = base.model(input_ids=inp, attention_mask=mask, use_cache=False).last_hidden_state
    idx = torch.tensor([len(x) - 1 for x in batch_ids], device=device)
    return h[torch.arange(B, device=device), idx]


steps = args.n_train // args.global_batch
accum = args.global_batch // args.micro_batch
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None


def lr_at(s):
    if s < args.warmup_steps:
        return args.lr * (s + 1) / args.warmup_steps
    p = (s - args.warmup_steps) / max(1, steps - args.warmup_steps)
    return args.lr * 0.5 * (1 + math.cos(math.pi * p))


def sync():
    if device == "cuda":
        torch.cuda.synchronize()


pm.train()
skipped, losses = 0, []
t0 = time.time()
sync()
for s in range(steps):
    for g in opt.param_groups:
        g["lr"] = lr_at(s)
    tot = 0.0
    for j in range(accum):
        a = s * args.global_batch + j * args.micro_batch
        b = a + args.micro_batch
        hl = last_hidden(tr_ids[a:b])
        logits = F.linear(hl, base.lm_head.weight[:valid]).float()
        y = torch.tensor([wid[k] for k in tr_y[a:b]], device=device)
        loss = F.cross_entropy(logits, y) / accum
        (scaler.scale(loss) if scaler else loss).backward()
        tot += float(loss.detach())
    if scaler:
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        old = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() < old:
            skipped += 1
    else:
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    opt.zero_grad(set_to_none=True)
    losses.append(tot)
    if (s + 1) % 5 == 0 or s == steps - 1:
        sync()
        el = time.time() - t0
        print(f"step {s + 1}/{steps} loss {np.mean(losses[-5:]):.4f} lr {lr_at(s):.2e} skipped {skipped} elapsed {el:.0f}s {((s + 1) * args.global_batch) / el:.2f} ex/s", flush=True)
sync()
train_sec = time.time() - t0
used = steps * args.global_batch
train_tokens = int(sum(len(x) for x in tr_ids[:used]))


@torch.no_grad()
def evaluate(ids, ys):
    pm.eval()
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    pred = [0] * len(ids)
    w3 = base.lm_head.weight[wid].float()
    for i in range(0, len(order), args.eval_batch):
        bi = order[i: i + args.eval_batch]
        hl = last_hidden([ids[k] for k in bi])
        lg = F.linear(hl.float(), w3)
        for k, p in zip(bi, lg.argmax(-1).tolist()):
            pred[k] = p
    return pred


res = {}
per = {}
for name, (ids, ys) in sets.items():
    t1 = time.time()
    pred = evaluate(ids, ys)
    sync()
    acc = float(np.mean([int(p == y) for p, y in zip(pred, ys)]))
    res[name] = {"n": len(ys), "acc": acc, "mean_tokens": float(np.mean([len(x) for x in ids])), "pred_counts": np.bincount(pred, minlength=3).tolist(), "eval_sec": time.time() - t1}
    per[name] = {"pred": pred, "gold": ys, "ntoks": [len(x) for x in ids]}
    print(name, res[name], flush=True)

summary = {"model": args.model, "tag": args.tag, "device": device, "dtype": str(dtype), "lr": args.lr, "n_train": args.n_train, "steps": steps,
           "global_batch": args.global_batch, "micro_batch": args.micro_batch, "rank": args.rank, "alpha": args.alpha, "dropout": args.dropout,
           "warmup_steps": args.warmup_steps, "skipped_steps": skipped, "train_sec": train_sec, "train_ex_per_sec": used / train_sec,
           "train_tok_per_sec": train_tokens / train_sec, "final_loss": float(np.mean(losses[-5:])),
           "peak_gb": (torch.cuda.max_memory_allocated() / 1e9) if device == "cuda" else None, "results": res}
json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
json.dump(per, open(os.path.join(out_dir, "perexample.json"), "w"))
pm.save_pretrained(os.path.join(out_dir, "adapter"), save_embedding_layers=False)
print("XNLI_JSON", json.dumps(summary), flush=True)
