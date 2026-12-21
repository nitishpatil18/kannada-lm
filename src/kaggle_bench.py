import gc
import json
import math
import time

import torch
import torch.nn.functional as F
import transformers
from huggingface_hub import HfApi
from packaging.version import Version
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM

REPO = "Qwen/Qwen3-1.7B"
R = 151669  # real rows, frozen
K = 16000  # new rows, trainable
V = R + K  # rows in the softmax during training
WARM, STEPS, CHUNK = 2, 5, 1024

assert torch.cuda.is_available(), "no gpu"
dev = torch.device("cuda:0")
gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print("torch", torch.__version__, "transformers", transformers.__version__, "gpus", gpus, "capability", torch.cuda.get_device_capability(0), flush=True)

sha = HfApi().model_info(REPO).sha
kw = {"dtype": torch.float16} if Version(transformers.__version__) >= Version("4.56") else {"torch_dtype": torch.float16}
model = AutoModelForCausalLM.from_pretrained(REPO, revision=sha, **kw).to(dev)
model.half()
for p in model.parameters():
    p.requires_grad_(False)
model.train()
body = model.model
d = model.config.hidden_size
frozen = body.embed_tokens.weight[:R].detach()
assert frozen.dtype == torch.float16 and frozen.shape == (R, d)
print("model", REPO, sha, "loaded, hidden", d, flush=True)

new = torch.nn.Parameter(torch.randn(K, d, device=dev) * frozen.float().std().item())
opt = torch.optim.AdamW([new], lr=1e-4)
scaler = torch.amp.GradScaler("cuda")


def embed(ids, new16):
    old_e = F.embedding(ids.clamp(max=R - 1), frozen)
    new_e = F.embedding((ids - R).clamp(min=0), new16)
    return torch.where((ids >= R).unsqueeze(-1), new_e, old_e)


def chunk_loss(h, t, new16):
    logits = torch.cat([h @ frozen.T, h @ new16.T], dim=-1).float()
    return F.cross_entropy(logits, t, reduction="sum")


def step(ids):
    new16 = new.half()
    x = embed(ids, new16)
    h = body(inputs_embeds=x, use_cache=False).last_hidden_state[:, :-1].reshape(-1, d)
    t = ids[:, 1:].reshape(-1)
    total = 0
    for s in range(0, h.shape[0], CHUNK):
        total = total + checkpoint(chunk_loss, h[s : s + CHUNK], t[s : s + CHUNK], new16, use_reentrant=False)
    loss = total / t.numel()
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)
    return loss.item()


def bench(seq, mbs, ckpt):
    if ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_disable()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        ids = torch.randint(0, V, (mbs, seq), device=dev)
        for _ in range(WARM):
            last = step(ids)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(STEPS):
            last = step(ids)
        torch.cuda.synchronize()
        dt = time.time() - t0
        return {
            "seq": seq, "mbs": mbs, "ckpt": ckpt, "tok_s": round(mbs * seq * STEPS / dt),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "loss": round(last, 3), "finite": math.isfinite(last), "scale": scaler.get_scale(),
        }
    except torch.cuda.OutOfMemoryError:
        return {"seq": seq, "mbs": mbs, "ckpt": ckpt, "tok_s": None, "peak_gb": "OOM"}
    finally:
        opt.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()


rows = []
for seq, ck, sizes in [(1024, True, [1, 2, 4, 8, 16]), (1024, False, [1, 2, 4, 8, 16]), (2048, True, [1, 2, 4, 8]), (2048, False, [1, 2, 4, 8])]:
    for mbs in sizes:
        r = bench(seq, mbs, ck)
        rows.append(r)
        print(r, flush=True)
        if r["tok_s"] is None:
            break

ok = [r for r in rows if r["tok_s"]]
best = max(ok, key=lambda r: r["tok_s"])
print()
print(f"{'seq':>5}{'mbs':>5}{'ckpt':>6}{'tok/s':>8}{'peak GB':>9}{'loss':>8}")
for r in rows:
    print(f"{r['seq']:>5}{r['mbs']:>5}{str(r['ckpt']):>6}{str(r['tok_s']):>8}{str(r['peak_gb']):>9}{str(r.get('loss', '')):>8}")
print(f"best: {best}  ->  {best['tok_s'] * 3600 / 1e6:.1f}M tokens per gpu-hour")
print(
    "BENCH_JSON "
    + json.dumps(
        {
            "type": "throughput_bench", "hardware": gpus, "single_gpu": True, "torch": torch.__version__,
            "transformers": transformers.__version__, "model": REPO, "model_revision": sha,
            "precision": "fp16 frozen body, fp32 master new rows, GradScaler", "trainable_rows": K, "rows": rows,
        }
    )
)
