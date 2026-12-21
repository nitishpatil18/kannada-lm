import gc
import hashlib
import json
import os
import shutil

import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

torch.set_grad_enabled(False)

REPO = "Qwen/Qwen3-1.7B"
REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
EXT_DIR = "data/qwen3_1.7b_kn16k_init"
EXT_TOK = "data/qwen3_kn_ext16k/tokenizer.json"
ART_TOK = "artifacts/tokenizer_kn16k.json"
ROWS = "runs/warmup_main/new_rows_step1190.pt"
ROWS_SHA = "6ebf2f634bebf762"
OUT = "data/kannada_qwen3_1.7b_warmup"
BOS = 151643
STOP = {151643, 151645}
R = 151669
K = 16000
V = R + K
MAX_NEW = 80
PROMPTS = [
    "ಕರ್ನಾಟಕ ರಾಜ್ಯದ ರಾಜಧಾನಿ ಬೆಂಗಳೂರು. ಈ ನಗರವು",
    "ಕನ್ನಡ ಭಾಷೆಯು ದ್ರಾವಿಡ ಭಾಷಾ ಕುಟುಂಬಕ್ಕೆ ಸೇರಿದ",
    "ಭಾರತದ ಸ್ವಾತಂತ್ರ್ಯ ಹೋರಾಟದಲ್ಲಿ ಮಹಾತ್ಮ ಗಾಂಧಿಯವರು",
    "ಮೈಸೂರು ದಸರಾ ಹಬ್ಬವು",
    "The capital of France is Paris. The city is",
]

device = "cpu"
if torch.backends.mps.is_available():
    try:
        a = torch.ones(8, 8, dtype=torch.bfloat16, device="mps")
        (a @ a).cpu()
        device = "mps"
    except Exception as e:
        print("mps bf16 failed:", str(e)[:100])
print("device", device, flush=True)

assert open(EXT_TOK, "rb").read() == open(ART_TOK, "rb").read(), "tokenizer files differ"
o = torch.load(ROWS, map_location="cpu")
new = o["new"]
assert new.shape == (K, 2048) and new.dtype == torch.float32 and bool(torch.isfinite(new).all())
sha = hashlib.sha256(new.contiguous().numpy().tobytes()).hexdigest()[:16]
assert sha == ROWS_SHA, (sha, ROWS_SHA)
new_bf16 = new.to(torch.bfloat16)

# build and save the adapted model
m = AutoModelForCausalLM.from_pretrained(EXT_DIR, dtype=torch.bfloat16)
emb = m.get_input_embeddings().weight
assert emb.shape[0] == 167680
emb.data[R:V] = new_bf16
if m.lm_head.weight.data_ptr() != emb.data_ptr():
    m.lm_head.weight.data[R:V] = new_bf16
m.save_pretrained(OUT)
shutil.copy(EXT_TOK, os.path.join(OUT, "tokenizer.json"))
del m
gc.collect()
print("saved", OUT, flush=True)

orig_tok = Tokenizer.from_file(hf_hub_download(REPO, "tokenizer.json", revision=REV))
ext_tok = Tokenizer.from_file(EXT_TOK)


def gen(model, tok, prompt, valid_rows):
    ids = [BOS] + tok.encode(prompt, add_special_tokens=False).ids
    out = model(input_ids=torch.tensor([ids], device=device), use_cache=True)
    past = out.past_key_values
    toks = []
    for _ in range(MAX_NEW):
        nxt = int(out.logits[0, -1, :valid_rows].argmax())
        if nxt in STOP:
            break
        toks.append(nxt)
        out = model(input_ids=torch.tensor([[nxt]], device=device), past_key_values=past, use_cache=True)
        past = out.past_key_values
    return tok.decode(toks), len(toks)


m = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.bfloat16).to(device).eval()
orig_rows = m.get_input_embeddings().weight[:R].cpu().clone()
res_o = [gen(m, orig_tok, p, R) for p in PROMPTS]
del m
gc.collect()
if device == "mps":
    torch.mps.empty_cache()

m = AutoModelForCausalLM.from_pretrained(OUT, dtype=torch.bfloat16)
w = m.get_input_embeddings().weight
assert w.shape[0] == 167680
assert torch.equal(w[:R], orig_rows), "old rows changed"
assert torch.equal(w[R:V], new_bf16), "new rows differ from verified file"
print("reload check ok: old rows untouched, new rows match", sha, flush=True)
m = m.to(device).eval()
res_e = [gen(m, ext_tok, p, V) for p in PROMPTS]

samples = []
for p, (to, no), (te, ne) in zip(PROMPTS, res_o, res_e):
    print("=" * 70)
    print("PROMPT:", p)
    print(f"ORIGINAL ({no} tokens):", to)
    print(f"ADAPTED  ({ne} tokens):", te)
    samples.append({"prompt": p, "orig_text": to, "orig_new_tokens": no, "ext_text": te, "ext_new_tokens": ne})

with open("results/samples_after_warmup.json", "w", encoding="utf-8") as f:
    json.dump({"decoding": "greedy", "max_new_tokens": MAX_NEW, "device": device, "samples": samples}, f, ensure_ascii=False, indent=1)
rec = {"type": "export_model", "path": OUT, "rows_sha256_16": sha, "dtype": "bfloat16", "rows_total": 167680, "valid_rows": V,
       "note": "old rows verified identical to original; new rows verified equal to bf16 of the logged rows; pad rows 167669 to 167679 must be masked at inference",
       "model_revision": REV}
with open("results/runs.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(rec) + "\n")
print("logged")
