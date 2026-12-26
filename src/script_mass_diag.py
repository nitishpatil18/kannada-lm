"""Script mass diagnostic (post-hoc, report only, no pass/fail).

Teacher-forces the true continuation of held-out Kannada wikipedia docs (same 100 prompts as the drift
probe) and measures, at positions where the true next token is a Kannada-set token, how much probability
the model puts on tokens of other indic scripts. Masses come from artifacts/script_token_sets.json, so they
are lower bounds (bare byte tokens are in no set).
"""
import argparse
import hashlib
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--cont-tokens", type=int, default=120)
ap.add_argument("--docs", default="data/kn_wiki_heldout.jsonl")
ap.add_argument("--log", action="store_true")
args = ap.parse_args()

SETS_PATH = "artifacts/script_token_sets.json"
S = json.load(open(SETS_PATH))
R, V = S["R"], S["V"]
tsha = hashlib.sha256(open(args.src + "/tokenizer.json", "rb").read()).hexdigest()[:16]
assert tsha == S["tokenizer_sha256_16"], (tsha, S["tokenizer_sha256_16"])
sets_sha = hashlib.sha256(open(SETS_PATH, "rb").read()).hexdigest()[:16]
names = [k for k in S["sets"] if k != "kannada"]
other_ids = sorted(i for k in names for i in S["sets"][k])
id_script = {i: k for k in names for i in S["sets"][k]}

docs = []
for line in open(args.docs, encoding="utf-8"):
    if line.strip():
        d = json.loads(line)
        docs.append(d["text"])
elig = [t for t in docs if len(t.split()) >= 10]
elig.sort(key=lambda t: hashlib.md5(t.encode("utf-8")).hexdigest())
chosen = elig[: args.n]
print(f"{len(docs)} docs, {len(elig)} eligible, {len(chosen)} used", flush=True)

tok = AutoTokenizer.from_pretrained(args.src)
model = AutoModelForCausalLM.from_pretrained(args.src, dtype=torch.bfloat16)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
model.to(dev)
model.eval()

other_t = torch.tensor(other_ids, device=dev)
kn_t = torch.tensor(S["sets"]["kannada"], device=dev)
script_t = {k: torch.tensor(S["sets"][k], device=dev) for k in names}
is_kn = torch.zeros(V, dtype=torch.bool, device=dev)
is_kn[kn_t] = True

recs = []
doc_max = []
tokmass = torch.zeros(len(other_ids))
npos_kn = 0
skipped = 0
for di, t in enumerate(chosen):
    words = t.split()
    prompt = " ".join(words[:10])
    full = " ".join(words[:60])
    p_ids = tok(prompt)["input_ids"]
    f_ids = tok(full)["input_ids"]
    if f_ids[: len(p_ids)] != p_ids:
        skipped += 1
        continue
    f_ids = f_ids[: len(p_ids) + args.cont_tokens]
    P = len(p_ids)
    ids = torch.tensor([f_ids], device=dev)
    with torch.no_grad():
        logits = model(ids).logits[0, P - 1 : -1, :V].float()
    probs = torch.softmax(logits, dim=-1)
    om = probs[:, other_t].sum(-1)
    km = probs[:, kn_t].sum(-1)
    sm = {k: probs[:, tt].sum(-1).cpu().tolist() for k, tt in script_t.items()}
    mk = is_kn[ids[0, P:]]
    om_l, km_l, mk_l = om.cpu().tolist(), km.cpu().tolist(), mk.cpu().tolist()
    best = 0.0
    for pos in range(len(om_l)):
        if mk_l[pos]:
            recs.append({"pos": pos, "om": om_l[pos], "km": km_l[pos], "sm": {k: sm[k][pos] for k in names}})
            best = max(best, om_l[pos])
    doc_max.append(best)
    if mk.any():
        tokmass += probs[mk][:, other_t].sum(0).cpu()
        npos_kn += int(mk.sum().item())
    if (di + 1) % 20 == 0:
        print(f"  {di + 1}/{len(chosen)}", flush=True)


def stat(rs):
    n = len(rs)
    if not n:
        return None
    return {"n_positions": n, "mean_other": sum(r["om"] for r in rs) / n, "share_gt05": sum(r["om"] > 0.05 for r in rs) / n,
            "share_gt20": sum(r["om"] > 0.20 for r in rs) / n, "mean_kannada_mass": sum(r["km"] for r in rs) / n}


buckets = {"pos0": [r for r in recs if r["pos"] == 0], "pos1_9": [r for r in recs if 1 <= r["pos"] <= 9],
           "pos10_plus": [r for r in recs if r["pos"] >= 10], "all": recs}
res = {k: stat(v) for k, v in buckets.items()}
res["per_script_mean_mass"] = {k: sum(r["sm"][k] for r in recs) / len(recs) for k in names}
res["docs"] = len(doc_max)
res["skipped_docs"] = skipped
res["docs_with_any_position_other_gt20"] = sum(m > 0.20 for m in doc_max)
top = []
if npos_kn:
    vals, idx = torch.topk(tokmass, 10)
    for v, j in zip(vals.tolist(), idx.tolist()):
        i = other_ids[j]
        top.append({"id": i, "script": id_script[i], "text": tok.decode([i]), "mean_mass": v / npos_kn})
res["top_wrong_tokens"] = top

print(f"== {args.label} (tokenizer {tsha}, sets {sets_sha}) docs {res['docs']} skipped {skipped}")
for k in ("pos0", "pos1_9", "pos10_plus", "all"):
    s = res[k]
    print(f"{k:11s} n={s['n_positions']:5d} mean_other={s['mean_other']:.4f} >0.05: {s['share_gt05']:.3f} >0.20: {s['share_gt20']:.3f} kannada_mass={s['mean_kannada_mass']:.3f}")
print("per script mean mass:", {k: round(v, 5) for k, v in res["per_script_mean_mass"].items()})
print("docs with any position other-mass > 0.20:", res["docs_with_any_position_other_gt20"], "of", res["docs"])
for x in top:
    print(f"  top wrong token id {x['id']} {x['script']} {x['text']!r} mean_mass {x['mean_mass']:.5f}")
json.dump({"label": args.label, "results": res}, open(f"results/script_mass_diag_{args.label}.json", "w"), ensure_ascii=False)
if args.log:
    sha = hashlib.sha256(open(args.src + "/model.safetensors", "rb").read()).hexdigest()[:16]
    rec = {"type": "script_mass_diag", "label": args.label, "src": args.src, "model_sha256_16": sha, "tokenizer_sha256_16": tsha,
           "sets_sha256_16": sets_sha, "n_docs": len(chosen), "cont_tokens": args.cont_tokens, "device": dev, "dtype": "bf16",
           "note": "post-hoc diagnostic, teacher forced on true continuation, positions whose true next token is in the kannada set, masses are lower bounds",
           "results": res}
    with open("results/runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("logged")
