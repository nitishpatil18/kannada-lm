import json

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

torch.set_grad_enabled(False)

OUT = "data/kannada_qwen3_1.7b_warmup"
EXT_TOK = "data/qwen3_kn_ext16k/tokenizer.json"
BOS = 151643
R = 151669
V = R + 16000
CHARS = 1500
N = 100
FILES = {"en": "data/pack/en_heldout_docs.jsonl", "kn_wiki": "data/kn_wiki_heldout.jsonl"}

device = "cpu"
if torch.backends.mps.is_available():
    try:
        a = torch.ones(8, 8, dtype=torch.bfloat16, device="mps")
        (a @ a).cpu()
        device = "mps"
    except Exception as e:
        print("mps bf16 failed:", str(e)[:100])
print("device", device, flush=True)


def load_docs(p, n):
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
            if len(out) == n:
                break
    assert len(out) == n, (p, len(out))
    return out


tok = Tokenizer.from_file(EXT_TOK)
m = AutoModelForCausalLM.from_pretrained(OUT, dtype=torch.bfloat16).to(device).eval()
rec = {"type": "leakage_check", "model": OUT, "n_docs": N, "chars_per_doc": CHARS, "device": device,
       "note": "new tokens are ids 151669 to 167668; mass = softmax probability on new tokens; logits restricted to real vocab rows", "sets": {}}
for name, p in FILES.items():
    npos, sum_mass, top1_new, true_new, mass_gt_half = 0, 0.0, 0, 0, 0
    for t in load_docs(p, N):
        ids = [BOS] + tok.encode(t, add_special_tokens=False).ids
        x = torch.tensor([ids], device=device)
        logits = m(input_ids=x).logits[0]
        L = len(ids)
        for s in range(0, L - 1, 512):
            e = min(s + 512, L - 1)
            lg = logits[s:e, :V].float()
            mass = (torch.logsumexp(lg[:, R:V], -1) - torch.logsumexp(lg, -1)).exp()
            top = lg.argmax(-1)
            tgt = x[0, s + 1 : e + 1]
            npos += e - s
            sum_mass += mass.sum().item()
            top1_new += int((top >= R).sum())
            true_new += int((tgt >= R).sum())
            mass_gt_half += int((mass > 0.5).sum())
    r = {"positions": npos, "mean_mass_on_new": sum_mass / npos, "top1_is_new_rate": top1_new / npos,
         "true_next_is_new_rate": true_new / npos, "positions_mass_over_half": mass_gt_half}
    rec["sets"][name] = r
    print(name, json.dumps(r), flush=True)
with open("results/runs.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(rec) + "\n")
print("logged")
