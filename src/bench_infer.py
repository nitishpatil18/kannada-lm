"""Gate 6a: measured inference cost, original vs adapted (plan locked in SPEC.md).

Same code path for both models: transformers generate with kv cache, greedy,
batch size 1. Decode seconds per token = (time of N new tokens - time of 1 new
token) / (N - 1). Latency per 1000 words = sec per token x tokens per word of the
generated text x 1000. Time to first token = generate(max_new_tokens=1) on a
200-word prompt. kv cache per 1000 words comes from the model config and the
tokens per word of the 200-word prompts. Logits of padding rows are masked for
both models. The gate is decided only on a cuda T4 run; other devices are
reported with gated=false.
"""
import argparse
import gc
import hashlib
import json
import platform
import time

import numpy as np
import torch
import transformers
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, LogitsProcessor, LogitsProcessorList

REPO = "Qwen/Qwen3-1.7B"
REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
R, V, NROWS = 151669, 167669, 167680
ROWS_SHA = "6ebf2f634bebf762"
GATE_RATIO = 4.0

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="auto")
ap.add_argument("--dtype", default="auto")
ap.add_argument("--rows", default="runs/warmup_main/new_rows_step1190.pt")
ap.add_argument("--ext-tok", default="artifacts/tokenizer_kn16k.json")
ap.add_argument("--prompts", default="artifacts/infer_prompts.json")
ap.add_argument("--n-decode", type=int, default=50)
ap.add_argument("--n-ttft", type=int, default=20)
ap.add_argument("--new-tokens", type=int, default=256)
ap.add_argument("--out-dir", default="results")
ap.add_argument("--log", action="store_true")
args = ap.parse_args()

if args.device == "auto":
    args.device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
device = args.device
if args.dtype == "auto":
    args.dtype = "fp16" if device == "cuda" else "bf16"
dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
hw = torch.cuda.get_device_name(0) if device == "cuda" else f"{device} {platform.machine()}"
gated = device == "cuda" and "T4" in hw


def sync():
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


class Mask(LogitsProcessor):
    def __init__(self, lim):
        self.lim = lim

    def __call__(self, input_ids, scores):
        scores[:, self.lim:] = float("-inf")
        return scores


def build(kind):
    try:
        m = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=dtype)
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, torch_dtype=dtype)
    if kind == "adapted":
        old = m.get_input_embeddings().weight[:R].detach().clone()
        m.resize_token_embeddings(NROWS, mean_resizing=False)
        d = torch.load(args.rows, map_location="cpu")
        new = d["new"].float().contiguous()
        assert new.shape == (16000, 2048)
        assert hashlib.sha256(new.numpy().tobytes()).hexdigest()[:16] == ROWS_SHA
        with torch.no_grad():
            w = m.get_input_embeddings().weight
            assert torch.equal(w[:R], old)
            w[R:V] = new.to(w.dtype)
            w[V:] = 0
        assert m.lm_head.weight is m.get_input_embeddings().weight
    return m.to(device).eval()


def timed_generate(m, ids, n, lim):
    sync()
    t = time.perf_counter()
    with torch.no_grad():
        out = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=n, min_new_tokens=n,
                         do_sample=False, temperature=None, top_p=None, top_k=None,
                         logits_processor=LogitsProcessorList([Mask(lim)]), pad_token_id=151643)
    sync()
    return time.perf_counter() - t, out[0, ids.shape[1]:].tolist()


def bench(kind, tok, lim, prompts):
    m = build(kind)
    p30 = [p["p30"] for p in prompts][: args.n_decode]
    p200 = [p["p200"] for p in prompts if p["p200"]][: args.n_ttft]
    enc = lambda s: torch.tensor([tok.encode(s, add_special_tokens=False).ids], device=device)
    for _ in range(3):
        timed_generate(m, enc(p30[0]), 16, lim)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    N = args.new_tokens
    spt, gen_words, samples = [], [], []
    for s in p30:
        ids = enc(s)
        t1, _ = timed_generate(m, ids, 1, lim)
        tn, gen = timed_generate(m, ids, N, lim)
        spt.append((tn - t1) / (N - 1))
        txt = tok.decode(gen, skip_special_tokens=False)
        gen_words.append(len(txt.split()))
        if len(samples) < 3:
            samples.append(txt[:300])
    ttft, plen = [], []
    for s in p200:
        ids = enc(s)
        plen.append(ids.shape[1])
        t1, _ = timed_generate(m, ids, 1, lim)
        ttft.append(t1)
    tpw_gen = N * len(p30) / sum(gen_words)
    tpw_prompt = sum(plen) / (200 * len(p200))
    cfg = m.config
    hd = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    kv_tok = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * hd * torch.tensor([], dtype=dtype).element_size()
    if device == "cuda":
        peak = torch.cuda.max_memory_allocated() / 1e9
    elif device == "mps":
        peak = torch.mps.current_allocated_memory() / 1e9
    else:
        peak = None
    res = {
        "sec_per_token_median": float(np.median(spt)),
        "tokens_per_word_generated": tpw_gen,
        "latency_per_1000_words_s": float(np.median(spt)) * tpw_gen * 1000,
        "ttft_200w_median_s": float(np.median(ttft)),
        "prompt_tokens_200w_mean": float(np.mean(plen)),
        "tokens_per_word_prompt": tpw_prompt,
        "kv_bytes_per_token": kv_tok,
        "kv_per_1000_words_mb": kv_tok * tpw_prompt * 1000 / 1e6,
        "weights_gb": sum(p.numel() * p.element_size() for p in m.parameters()) / 1e9,
        "peak_mem_gb": peak,
    }
    detail = {"sec_per_token": spt, "gen_words": gen_words, "ttft_s": ttft, "prompt_tokens": plen, "samples": samples}
    del m
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()
    return res, detail


prompts = json.load(open(args.prompts))
ext_sha = hashlib.sha256(open(args.ext_tok, "rb").read()).hexdigest()[:16]
print("device", hw, "dtype", args.dtype, "ext tokenizer sha256_16", ext_sha, flush=True)
tok_o = Tokenizer.from_file(hf_hub_download(REPO, "tokenizer.json", revision=REV))
tok_a = Tokenizer.from_file(args.ext_tok)
o, od = bench("orig", tok_o, R, prompts)
print("orig done", flush=True)
a, ad = bench("adapted", tok_a, V, prompts)
print("adapted done", flush=True)

lat = o["latency_per_1000_words_s"] / a["latency_per_1000_words_s"]
ttf = o["ttft_200w_median_s"] / a["ttft_200w_median_s"]
kv = o["kv_per_1000_words_mb"] / a["kv_per_1000_words_mb"]
rec = {
    "type": "gate6a_infer",
    "hardware": hw,
    "device": device,
    "dtype": args.dtype,
    "gated": gated,
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "model_revision": REV,
    "ext_tokenizer_sha256_16": ext_sha,
    "rows_sha256_16": ROWS_SHA,
    "n_decode": len(od["sec_per_token"]),
    "n_ttft": len(od["ttft_s"]),
    "new_tokens": args.new_tokens,
    "orig": o,
    "adapted": a,
    "latency_ratio": lat,
    "ttft_ratio": ttf,
    "kv_ratio": kv,
    "threshold": GATE_RATIO,
    "gate6a_pass": (lat >= GATE_RATIO and ttf >= GATE_RATIO and kv >= GATE_RATIO) if gated else None,
}
print(json.dumps(rec, indent=1))
tag = f"{device}_{args.dtype}"
json.dump({"orig": od, "adapted": ad}, open(f"{args.out_dir}/gate6a_infer_{tag}_detail.json", "w"), ensure_ascii=False, indent=1)
if args.log:
    with open("results/runs.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("logged")
