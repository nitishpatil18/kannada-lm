"""Build the v3 model folder: the v1 model with only the 16,000 new embedding rows replaced by the v3 rows."""
import hashlib
import json
import os
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

V1 = "data/kannada_qwen3_1.7b_warmup"
REF = "data/kannada_qwen3_1.7b_leakfix_v2b"
OUT = "data/kannada_qwen3_1.7b_driftfix_v3"
ROWS = "runs/driftfix_v3/new_rows_step300.pt"
ROWS_SHA = "b52e5ca11a0c093f"
TOK_SHA = "64ae2e7f0748c442"
R, V, NROWS = 151669, 167669, 167680
KEY = "model.embed_tokens.weight"
SIDE = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"]


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()[:16]


rows = torch.load(ROWS, map_location="cpu")["new"].float().contiguous()
assert tuple(rows.shape) == (16000, 2048)
assert hashlib.sha256(rows.numpy().tobytes()).hexdigest()[:16] == ROWS_SHA
rows_bf = rows.to(torch.bfloat16)

sd = load_file(f"{V1}/model.safetensors")
assert KEY in sd and len(sd) == 310, (KEY in sd, len(sd))
E = sd[KEY]
assert tuple(E.shape) == (NROWS, 2048) and E.dtype == torch.bfloat16
E2 = E.clone()
E2[R:V] = rows_bf
sd[KEY] = E2
os.makedirs(OUT)
save_file(sd, f"{OUT}/model.safetensors", metadata={"format": "pt"})
del sd, E, E2
for f in SIDE:
    shutil.copyfile(f"{REF}/{f}", f"{OUT}/{f}")
print("written", OUT)

with safe_open(f"{V1}/model.safetensors", "pt") as a, safe_open(f"{OUT}/model.safetensors", "pt") as b:
    assert sorted(a.keys()) == sorted(b.keys())
    n = 0
    for k in a.keys():
        x, y = a.get_tensor(k), b.get_tensor(k)
        if k == KEY:
            assert torch.equal(x[:R], y[:R]) and torch.equal(x[V:], y[V:])
            assert torch.equal(y[R:V], rows_bf)
            assert not torch.equal(x[R:V], y[R:V])
        else:
            assert torch.equal(x, y), k
        n += 1
print("tensors checked:", n)

assert file_sha(f"{OUT}/tokenizer.json") == TOK_SHA
gc = json.load(open(f"{OUT}/generation_config.json"))
assert gc["suppress_tokens"] == list(range(V, NROWS)) and "repetition_penalty" not in gc, gc
tc = json.load(open(f"{OUT}/tokenizer_config.json"))
assert tc["tokenizer_class"] == "PreTrainedTokenizerFast", tc["tokenizer_class"]

tok = AutoTokenizer.from_pretrained(OUT)
model = AutoModelForCausalLM.from_pretrained(OUT, dtype=torch.bfloat16)
assert model.get_output_embeddings().weight.data_ptr() == model.get_input_embeddings().weight.data_ptr(), "head not tied"
enc = tok("ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ", return_tensors="pt")
out = model.generate(**enc, max_new_tokens=20, do_sample=False)
new = out[0][enc["input_ids"].shape[1]:]
assert int(new.max()) < V, int(new.max())
print("sample:", repr(tok.decode(new, skip_special_tokens=True)))
print("model file", os.path.getsize(f"{OUT}/model.safetensors"), "bytes sha256_16", file_sha(f"{OUT}/model.safetensors"))
print("ALL CHECKS PASSED")
