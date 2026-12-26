"""Attempt 3 (v3): v2b recipe plus a penalty on other-indic script mass at Kannada positions. Plan locked in SPEC.md."""
import argparse
import hashlib
import json
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import transformers
from huggingface_hub import hf_hub_download
from packaging.version import Version
from tokenizers import Tokenizer
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM

REPO = "Qwen/Qwen3-1.7B"
REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
R, K = 151669, 16000
V = R + K
SEQ, BOS = 1024, 151643
EN_START = 3808
SEED_ORDER = 20261221
EVAL_KN, EVAL_EN = 40, 20

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--lr", type=float, required=True)
ap.add_argument("--steps", type=int, default=0, help="steps to run in this launch, 0 = to the end")
ap.add_argument("--sched-steps", type=int, default=0, help="steps the lr schedule spans, 0 = full run")
ap.add_argument("--global-batch", type=int, default=32)
ap.add_argument("--eval-every", type=int, default=100)
ap.add_argument("--ckpt-every", type=int, default=100)
ap.add_argument("--max-minutes", type=float, default=0)
ap.add_argument("--data-dir", default="data/pack")
ap.add_argument("--out-root", default="runs")
ap.add_argument("--resume", default="")
ap.add_argument("--init-rows", required=True)
ap.add_argument("--total-steps", type=int, default=300)
args = ap.parse_args()

rank = int(os.environ.get("RANK", 0))
world = int(os.environ.get("WORLD_SIZE", 1))
local = int(os.environ.get("LOCAL_RANK", 0))
assert torch.cuda.is_available(), "no gpu"
torch.cuda.set_device(local)
dev = torch.device("cuda", local)
if world > 1:
    dist.init_process_group("nccl")
GB = args.global_batch
assert GB % world == 0


def say(*a):
    if rank == 0:
        print(*a, flush=True)


def sync():
    if world > 1:
        dist.barrier(device_ids=[local])


out = f"{args.out_root}/{args.tag}"
os.makedirs(out, exist_ok=True)


def log(rec):
    if rank == 0:
        with open(f"{out}/train_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


# integrity checks against the logged hashes
logged = {}
with open("results/runs.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r.get("type") in ("pack_data", "pack_data_en", "tokenizer_16k"):
            logged[r["type"]] = r
TOK = "artifacts/tokenizer_kn16k.json"
with open(TOK, "rb") as f:
    assert hashlib.sha256(f.read()).hexdigest()[:16] == logged["tokenizer_16k"]["sha256_16"], "tokenizer hash mismatch"
SETS_PATH = "artifacts/script_token_sets.json"
SETS_SHA = hashlib.sha256(open(SETS_PATH, "rb").read()).hexdigest()[:16]
assert SETS_SHA == "6d5fd735838d4429", "script sets hash mismatch"
_S = json.load(open(SETS_PATH))
assert _S["tokenizer_sha256_16"] == logged["tokenizer_16k"]["sha256_16"] and _S["R"] == R and _S["V"] == V
OTHER_IDS = sorted(i for k, v in _S["sets"].items() if k != "kannada" for i in v)
OTHER_T = torch.tensor(OTHER_IDS, device=dev)
IS_OTH = torch.zeros(V, dtype=torch.bool, device=dev)
IS_OTH[OTHER_T] = True
DATA = args.data_dir
kn = np.load(f"{DATA}/kn_train_1024.npy", mmap_mode="r")
en = np.load(f"{DATA}/en_train_1024.npy", mmap_mode="r")
assert kn.shape[1] == SEQ and en.shape[1] == SEQ and en.shape[0] >= EN_START + args.total_steps * (GB // 2)
assert kn.shape[0] == logged["pack_data"]["n_sequences"] and en.shape[0] == logged["pack_data_en"]["n_sequences"]
assert hashlib.sha256(kn.tobytes()).hexdigest()[:16] == logged["pack_data"]["array_sha256_16"], "kn array hash mismatch"
assert hashlib.sha256(en.tobytes()).hexdigest()[:16] == logged["pack_data_en"]["array_sha256_16"], "en array hash mismatch"
n_kn = kn.shape[0]
HALF = GB // 2
total_steps = args.total_steps
SCHED = args.sched_steps or total_steps
WARM = max(1, min(40, SCHED // 10))
_rng = np.random.default_rng(SEED_ORDER + 1)
kn_pick = _rng.choice(n_kn, size=total_steps * HALF, replace=False)
en_pick = n_kn + EN_START + np.arange(total_steps * HALF)
order = np.empty(total_steps * GB, dtype=np.int64)
for _s in range(total_steps):
    order[_s * GB : _s * GB + HALF] = kn_pick[_s * HALF : (_s + 1) * HALF]
    order[_s * GB + HALF : (_s + 1) * GB] = en_pick[_s * HALF : (_s + 1) * HALF]
say(f"data ok: {total_steps} steps of {GB} sequences, {HALF} kannada replay + {HALF} english (from index {EN_START}) per step, world {world}")


def get_seq(i):
    a = kn[i] if i < n_kn else en[i - n_kn]
    return torch.from_numpy(np.asarray(a, dtype=np.int64)).to(dev)


def lr_at(s):
    if s < WARM:
        return args.lr * (s + 1) / WARM
    p = min(1.0, (s - WARM) / max(1, SCHED - WARM))
    return 0.1 * args.lr + 0.45 * args.lr * (1 + math.cos(math.pi * p))


# model and tokenizers
orig_tok = Tokenizer.from_file(hf_hub_download(REPO, "tokenizer.json", revision=REV))
ext_tok = Tokenizer.from_file(TOK)
kw = {"dtype": torch.float16} if Version(transformers.__version__) >= Version("4.56") else {"torch_dtype": torch.float16}
model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, **kw).to(dev)
model.half()
for p in model.parameters():
    p.requires_grad_(False)
model.train()
body = model.model
d = model.config.hidden_size
frozen = body.embed_tokens.weight[:R].detach()
assert frozen.dtype == torch.float16 and frozen.shape == (R, d)

rows = torch.load(args.init_rows, map_location="cpu")["new"].float().contiguous()
assert rows.shape == (K, d), rows.shape
assert hashlib.sha256(rows.numpy().tobytes()).hexdigest()[:16] == "6ebf2f634bebf762", "v1 rows hash mismatch"
new = torch.nn.Parameter(rows.to(dev))
opt = torch.optim.AdamW([new], lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
scaler = torch.amp.GradScaler("cuda", init_scale=4096.0)

step0 = 0
resume = args.resume or (f"{out}/ckpt.pt" if os.path.exists(f"{out}/ckpt.pt") else "")
if resume:
    ck = torch.load(resume, map_location=dev)
    new.data.copy_(ck["new"])
    opt.load_state_dict(ck["opt"])
    scaler.load_state_dict(ck["scaler"])
    step0 = ck["step"]
    say(f"resumed from {resume} at step {step0}")
end_step = total_steps if args.steps == 0 else min(total_steps, step0 + args.steps)


def embed(ids, new16):
    old_e = F.embedding(ids.clamp(max=R - 1), frozen)
    new_e = F.embedding((ids - R).clamp(min=0), new16)
    return torch.where((ids >= R).unsqueeze(-1), new_e, old_e)


def chunk_loss(h, t, new16):
    logits = torch.cat([h @ frozen.T, h @ new16.T], dim=-1).float()
    return F.cross_entropy(logits, t, reduction="sum")


LOG_TAU = math.log(1e-4)
LAMBDA = 1.0
pen_hist = []
pen_kn_hist = []
LOG_TAU_KN = math.log(1e-3)
LAMBDA_KN = 1.0


def chunk_loss_en(h, t, new16):
    logits = torch.cat([h @ frozen.T, h @ new16.T], dim=-1).float()
    ce = F.cross_entropy(logits, t, reduction="sum")
    log_pnew = torch.logsumexp(logits[:, R:], dim=-1) - torch.logsumexp(logits, dim=-1)
    pen = torch.clamp(log_pnew - LOG_TAU, min=0).sum()
    return ce, pen


def chunk_loss_kn(h, t, new16):
    logits = torch.cat([h @ frozen.T, h @ new16.T], dim=-1).float()
    ce = F.cross_entropy(logits, t, reduction="sum")
    log_poth = torch.logsumexp(logits[:, OTHER_T], dim=-1) - torch.logsumexp(logits, dim=-1)
    keep = ~IS_OTH[t]
    pen = (torch.clamp(log_poth - LOG_TAU_KN, min=0) * keep).sum()
    return ce, pen, keep.sum().float()


def forward_loss(x, is_en):
    new16 = new.half()
    h = body(inputs_embeds=embed(x, new16), use_cache=False).last_hidden_state[:, :-1].reshape(-1, d)
    t = x[:, 1:].reshape(-1)
    ce_total, pen_total, keep_total = 0, 0, 0
    for s in range(0, h.shape[0], 1024):
        if is_en:
            c, p = checkpoint(chunk_loss_en, h[s : s + 1024], t[s : s + 1024], new16, use_reentrant=False)
            ce_total = ce_total + c
            pen_total = pen_total + p
        else:
            c, p, kc = checkpoint(chunk_loss_kn, h[s : s + 1024], t[s : s + 1024], new16, use_reentrant=False)
            ce_total = ce_total + c
            pen_total = pen_total + p
            keep_total = keep_total + kc
    loss = ce_total / t.numel()
    if is_en:
        loss = loss + LAMBDA * pen_total / t.numel()
        pen_hist.append(float(pen_total.detach()) / t.numel())
    else:
        kept = keep_total.clamp(min=1.0)
        loss = loss + LAMBDA_KN * pen_total / kept
        pen_kn_hist.append(float(pen_total.detach() / kept))
    return loss


def load_val(path, n):
    docs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            t = json.loads(line)["text"]
            if len(t) >= 1500:
                t = t[:1500]
                docs.append(t[: t.rfind(" ")] if " " in t else t)
    return docs[:: max(1, len(docs) // n)][:n]


@torch.no_grad()
def eval_bpb(docs, tok, use_new):
    model.eval()
    nll, nbytes = 0.0, 0
    new16 = new.detach().half()
    for t in docs:
        ids = [BOS] + tok.encode(t, add_special_tokens=False).ids
        x = torch.tensor([ids], device=dev)
        e = embed(x, new16) if use_new else F.embedding(x, frozen)
        h = body(inputs_embeds=e, use_cache=False).last_hidden_state[0, :-1]
        tg = x[0, 1:]
        for s in range(0, h.shape[0], 512):
            hc = h[s : s + 512]
            logits = torch.cat([hc @ frozen.T, hc @ new16.T], -1) if use_new else hc @ frozen.T
            nll += F.cross_entropy(logits.float(), tg[s : s + 512], reduction="sum").item()
        nbytes += len(t.encode("utf-8"))
    model.train()
    return nll / math.log(2) / nbytes


@torch.no_grad()
def eval_leak(docs, tok):
    model.eval()
    new16 = new.detach().half()
    tot, n, over = 0.0, 0, 0
    for t in docs:
        ids = [BOS] + tok.encode(t, add_special_tokens=False).ids
        x = torch.tensor([ids], device=dev)
        h = body(inputs_embeds=embed(x, new16), use_cache=False).last_hidden_state[0, :-1]
        for s0 in range(0, h.shape[0], 512):
            hc = h[s0 : s0 + 512]
            lg = torch.cat([hc @ frozen.T, hc @ new16.T], -1).float()
            p = torch.softmax(lg, -1)[:, R:].sum(-1)
            tot += p.sum().item()
            n += p.numel()
            over += int((p > 0.5).sum())
    model.train()
    return tot / n, over


@torch.no_grad()
def eval_other(docs, tok):
    model.eval()
    new16 = new.detach().half()
    tot, n, over = 0.0, 0, 0
    for t in docs:
        ids = [BOS] + tok.encode(t, add_special_tokens=False).ids
        x = torch.tensor([ids], device=dev)
        h = body(inputs_embeds=embed(x, new16), use_cache=False).last_hidden_state[0, :-1]
        tg = x[0, 1:]
        for s0 in range(0, h.shape[0], 512):
            hc = h[s0 : s0 + 512]
            lg = torch.cat([hc @ frozen.T, hc @ new16.T], -1).float()
            p = torch.softmax(lg, -1)[:, OTHER_T].sum(-1)
            keep = ~IS_OTH[tg[s0 : s0 + 512]]
            tot += (p * keep).sum().item()
            n += int(keep.sum())
            over += int(((p > 0.05) & keep).sum())
    model.train()
    return tot / n, over / n


evals, base = [], {}
if rank == 0:
    kn_docs = load_val(f"{DATA}/kn_val_docs.jsonl", EVAL_KN)
    en_docs = load_val(f"{DATA}/en_val_docs.jsonl", EVAL_EN)
    base = {"kn_orig": eval_bpb(kn_docs, orig_tok, False), "en_orig": eval_bpb(en_docs, orig_tok, False)}
    say(f"original model on validation subset ({len(kn_docs)} kn docs, {len(en_docs)} en docs): kn {base['kn_orig']:.4f} bpb, en {base['en_orig']:.4f} bpb")
sync()


def do_eval(done_step):
    if rank == 0:
        kx, ex = eval_bpb(kn_docs, ext_tok, True), eval_bpb(en_docs, ext_tok, True)
        mass, over = eval_leak(en_docs, ext_tok)
        om, oshare = eval_other(kn_docs, ext_tok)
        rec = {"type": "eval", "step": done_step, "kn_ext": kx, "en_ext": ex, "kn_orig": base["kn_orig"], "en_orig": base["en_orig"],
               "kn_ratio": kx / base["kn_orig"], "en_ratio": ex / base["en_orig"], "en_new_mass": mass, "en_pos_over_half": over, "kn_other_mass": om, "kn_pos_other_gt05": oshare}
        evals.append(rec)
        log(rec)
        say(f"EVAL step {done_step}: kn {kx:.4f} (ratio {rec['kn_ratio']:.3f})  en {ex:.4f} (ratio {rec['en_ratio']:.3f})  new-token mass on english {mass:.5f}, positions over half {over} | kannada positions: other-indic mass {om:.5f}, share over 0.05 {oshare:.3f}")
    sync()


def do_ckpt(done_step):
    if rank == 0:
        tmp = f"{out}/ckpt.tmp"
        torch.save({"new": new.detach(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": done_step}, tmp)
        os.replace(tmp, f"{out}/ckpt.pt")
    sync()


do_eval(step0)
t_start = time.time()
skipped, tok_s_hist, done, last_eval = 0, [], step0, step0
for step in range(step0, end_step):
    ts = time.time()
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    mine = order[step * GB : (step + 1) * GB][rank::world]
    acc = len(mine)
    lsum = torch.zeros((), device=dev)
    for i in mine:
        loss = forward_loss(get_seq(int(i))[None], int(i) >= n_kn)
        lsum += loss.detach()
        scaler.scale(loss / acc).backward()
    if world > 1:
        dist.all_reduce(new.grad, op=dist.ReduceOp.SUM)
        new.grad /= world
    scaler.unscale_(opt)
    gnorm = float(torch.nn.utils.clip_grad_norm_([new], 1.0))
    prev = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    skipped += int(scaler.get_scale() < prev)
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    dt = time.time() - ts
    done = step + 1
    tok_s_hist.append(GB * SEQ / dt)
    if rank == 0 and (done % 10 == 0 or done == end_step):
        rec = {"type": "train", "step": done, "loss": float(lsum) / acc, "pen": (sum(pen_hist) / len(pen_hist) if pen_hist else None), "pen_kn": (sum(pen_kn_hist) / len(pen_kn_hist) if pen_kn_hist else None), "lr": lr_at(step), "gnorm": gnorm, "scale": scaler.get_scale(),
               "skipped": skipped, "tok_s": round(tok_s_hist[-1]), "elapsed_min": round((time.time() - t_start) / 60, 1)}
        log(rec)
        say(rec)
        pen_hist.clear()
        pen_kn_hist.clear()
    if done % args.eval_every == 0 or done == end_step:
        do_eval(done)
        last_eval = done
    if done % args.ckpt_every == 0 or done == end_step:
        do_ckpt(done)
    flag = torch.zeros(1, device=dev)
    if rank == 0 and args.max_minutes and (time.time() - t_start) / 60 > args.max_minutes:
        flag += 1
    if world > 1:
        dist.broadcast(flag, 0)
    if flag.item() > 0:
        say(f"time limit reached at step {done}, saving and stopping")
        break
if last_eval != done:
    do_eval(done)
do_ckpt(done)

if rank == 0:
    path = f"{out}/new_rows_step{done}.pt"
    rows = new.detach().cpu()
    torch.save({"new": rows, "step": done, "tag": args.tag, "lr": args.lr}, path)
    sha = hashlib.sha256(rows.numpy().tobytes()).hexdigest()[:16]
    final = evals[-1]
    summary = {
        "type": "driftfix3_run", "tag": args.tag, "lr": args.lr, "sched_steps": SCHED, "global_batch": GB, "world": world,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "start_step": step0, "end_step": done,
        "tokens_this_launch": (done - step0) * GB * SEQ, "elapsed_min": round((time.time() - t_start) / 60, 1),
        "tok_s_median": round(float(np.median(tok_s_hist))) if tok_s_hist else None, "skipped_steps": skipped,
        "final_scale": scaler.get_scale(), "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "val_start": {k: evals[0][k] for k in ("kn_ext", "en_ext", "kn_ratio", "en_ratio", "en_new_mass", "en_pos_over_half", "kn_other_mass", "kn_pos_other_gt05")},
        "val_end": {k: final[k] for k in ("kn_ext", "en_ext", "kn_ratio", "en_ratio", "en_new_mass", "en_pos_over_half", "kn_other_mass", "kn_pos_other_gt05")},
        "kn_orig": base["kn_orig"], "en_orig": base["en_orig"], "new_rows_sha256_16": sha, "model_revision": REV, "init_rows_sha256_16": "6ebf2f634bebf762", "lambda": LAMBDA, "tau": 1e-4, "lambda_kn": LAMBDA_KN, "tau_kn": 1e-3, "sets_sha256_16": SETS_SHA, "n_other_ids": len(OTHER_IDS), "en_start": EN_START, "en_per_batch": HALF,
    }
    with open(f"{out}/summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f)
    print("TRAIN_JSON " + json.dumps(summary), flush=True)
sync()
if world > 1:
    dist.destroy_process_group()
