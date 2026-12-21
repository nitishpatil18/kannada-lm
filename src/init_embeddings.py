import glob
import hashlib
import json
import shutil

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

torch.set_grad_enabled(False)

REPO = "Qwen/Qwen3-1.7B"
EXT_TOK = "data/qwen3_kn_ext16k/tokenizer.json"
OUT = "data/qwen3_1.7b_kn16k_init"
BASE_ROWS = 151669
K = 16000
N = BASE_ROWS + K
N_PAD = 167680
EXPECTED_PARAMS = 1_752_818_688

orig = Tokenizer.from_file(hf_hub_download(REPO, "tokenizer.json"))
ext = Tokenizer.from_file(EXT_TOK)
assert ext.get_vocab_size(with_added_tokens=False) == N, ext.get_vocab_size(with_added_tokens=False)

model = AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.bfloat16)
model.eval()
emb = model.get_input_embeddings()
d = emb.weight.shape[1]
assert tuple(emb.weight.shape) == (151936, d), emb.weight.shape
old_real = emb.weight[:BASE_ROWS].float().clone()

vecs = torch.empty(K, d)
n_pieces = []
for j in range(K):
    s = ext.id_to_token(BASE_ROWS + j)
    toks = orig.model.tokenize(s)
    ids = [t.id for t in toks]
    assert "".join(t.value for t in toks) == s, (j, s)
    assert len(ids) >= 2 and max(ids) < BASE_ROWS, (j, ids)
    vecs[j] = old_real[ids].mean(0)
    n_pieces.append(len(ids))
pieces = torch.tensor(n_pieces, dtype=torch.float32)
print(f"pieces per new token: mean {pieces.mean():.2f}, min {int(pieces.min())}, max {int(pieces.max())}")
norm_old, norm_new = old_real.norm(dim=1).mean().item(), vecs.norm(dim=1).mean().item()
print(f"mean row norm: old {norm_old:.3f}, new {norm_new:.3f}")

model.resize_token_embeddings(N_PAD)
model.tie_weights()
emb = model.get_input_embeddings()
assert tuple(emb.weight.shape) == (N_PAD, d)
assert model.config.vocab_size == N_PAD
assert model.lm_head.weight.data_ptr() == emb.weight.data_ptr(), "lm_head is not tied"
assert torch.equal(emb.weight[:BASE_ROWS].float(), old_real), "original rows changed"

new_rows = vecs.to(torch.bfloat16)
emb.weight[BASE_ROWS:N] = new_rows
emb.weight[N:N_PAD] = old_real.mean(0).to(torch.bfloat16)
assert torch.isfinite(emb.weight.float()).all()
total = sum(p.numel() for p in model.parameters())
print("total params", total)
assert total == EXPECTED_PARAMS, total

with open("data/kn_wiki_heldout.jsonl", encoding="utf-8") as f:
    d0 = json.loads(f.readline())
text = d0["text"] if "text" in d0 else max((v for v in d0.values() if isinstance(v, str)), key=len)
ids = ext.encode(text[:3000], add_special_tokens=False).ids[:256]
x = torch.tensor([ids])
loss = model(input_ids=x, labels=x).loss.item()
print(f"smoke loss {loss:.3f} nats/token over {len(ids)} tokens")
assert loss == loss and loss < 50

model.save_pretrained(OUT)
shutil.copy(EXT_TOK, f"{OUT}/tokenizer.json")
found = False
for fp in glob.glob(f"{OUT}/*.safetensors"):
    with safe_open(fp, "pt") as f:
        if "model.embed_tokens.weight" in f.keys():
            w = f.get_tensor("model.embed_tokens.weight")
            assert tuple(w.shape) == (N_PAD, d), w.shape
            assert torch.equal(w[BASE_ROWS:N], new_rows), "saved rows differ"
            found = True
assert found, "embed_tokens not found in saved files"
sha = hashlib.sha256(new_rows.float().numpy().tobytes()).hexdigest()[:16]

record = {
    "type": "embedding_init", "base": REPO, "out": OUT, "rows": N_PAD, "new_rows": K, "dtype": "bfloat16",
    "method": "mean of original sub-token embeddings, using the original bpe split of each new token string",
    "pieces_mean": round(pieces.mean().item(), 3), "pieces_max": int(pieces.max()),
    "norm_old_mean": round(norm_old, 4), "norm_new_mean": round(norm_new, 4),
    "params": total, "new_rows_sha256_16": sha, "smoke_loss_nats_per_token": round(loss, 4),
}
with open("results/runs.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(record) + "\n")
print("OK", sha)
