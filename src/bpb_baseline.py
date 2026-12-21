import gc
import json
import math

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

torch.set_grad_enabled(False)

REPO = "Qwen/Qwen3-1.7B"
EXT_DIR = "data/qwen3_1.7b_kn16k_init"
EXT_TOK = "data/qwen3_kn_ext16k/tokenizer.json"
BOS = 151643
CHARS = 1500

device = "cpu"
if torch.backends.mps.is_available():
    try:
        a = torch.ones(8, 8, dtype=torch.bfloat16, device="mps")
        (a @ a).cpu()
        device = "mps"
    except Exception as e:
        print("mps bf16 failed:", str(e)[:100])
N_DOCS = 30 if device == "mps" else 8
print("device", device, "docs per set", N_DOCS, flush=True)


def load_docs(p):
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
            if len(out) == N_DOCS:
                break
    assert len(out) == N_DOCS, (p, len(out))
    return out


sets = {"wiki": load_docs("data/kn_wiki_heldout.jsonl"), "web": load_docs("data/kn_web_heldout.jsonl")}
n_bytes = {k: sum(len(t.encode("utf-8")) for t in v) for k, v in sets.items()}
n_chars = {k: sum(len(t) for t in v) for k, v in sets.items()}
print("bytes", n_bytes, "chars", n_chars, flush=True)


def evaluate(model, tok, valid_rows, label):
    res = {}
    for name, docs in sets.items():
        nll, ntok = 0.0, 0
        for i, t in enumerate(docs):
            ids = [BOS] + tok.encode(t, add_special_tokens=False).ids
            x = torch.tensor([ids], device=device)
            logits = model(input_ids=x).logits[0]
            L = len(ids)
            for s in range(0, L - 1, 512):
                e = min(s + 512, L - 1)
                lg = logits[s:e, :valid_rows].float()
                nll += F.cross_entropy(lg, x[0, s + 1 : e + 1], reduction="sum").item()
            ntok += L - 1
            if (i + 1) % 10 == 0:
                print(f"  {label} {name} {i + 1}/{len(docs)}", flush=True)
        res[name] = {"bpb": nll / math.log(2) / n_bytes[name], "nats_per_char": nll / n_chars[name], "tokens": ntok}
        print(f"{label} {name}: {res[name]['bpb']:.4f} bits/byte, {ntok} tokens", flush=True)
    return res


orig_tok = Tokenizer.from_file(hf_hub_download(REPO, "tokenizer.json"))
ext_tok = Tokenizer.from_file(EXT_TOK)
assert orig_tok.token_to_id("<|endoftext|>") == BOS and ext_tok.token_to_id("<|endoftext|>") == BOS

m = AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.bfloat16).to(device).eval()
r_orig = evaluate(m, orig_tok, 151669, "orig")
del m
gc.collect()
if device == "mps":
    torch.mps.empty_cache()

m = AutoModelForCausalLM.from_pretrained(EXT_DIR, dtype=torch.bfloat16).to(device).eval()
assert m.get_input_embeddings().weight.shape[0] == 167680
r_ext = evaluate(m, ext_tok, 167669, "ext_init")

print()
print(f"{'model':<10}{'wiki bpb':>10}{'web bpb':>10}{'wiki tok':>10}{'web tok':>10}")
for label, r in [("original", r_orig), ("ext init", r_ext)]:
    print(f"{label:<10}{r['wiki']['bpb']:>10.4f}{r['web']['bpb']:>10.4f}{r['wiki']['tokens']:>10}{r['web']['tokens']:>10}")
print()

record = {
    "type": "bpb_baseline", "device": device, "docs_per_set": N_DOCS, "chars_per_doc": CHARS,
    "note": "before any training; same start token; logits restricted to real vocab rows",
    "bytes": n_bytes, "orig": r_orig, "ext_init": r_ext,
}
with open("results/runs.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(record) + "\n")
