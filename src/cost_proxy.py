import json
import math

from huggingface_hub import HfApi, hf_hub_download

BASE = [
    ("qwen3-0.6b", "Qwen/Qwen3-0.6B", "qwen3-0.6b"),
    ("qwen3-1.7b", "Qwen/Qwen3-1.7B", "qwen3-1.7b"),
    ("gemma3-1b", "unsloth/gemma-3-1b-it", "gemma3"),
    ("llama3.2-1b", "unsloth/Llama-3.2-1B", "llama3.2"),
    ("sarvam-1", "sarvamai/sarvam-1", "sarvam-1"),
]
EXT_SIZES = [8000, 16000, 32000]
QWEN_REAL_VOCAB = 151669

wiki_t, web_t, ext = {}, {}, {}
with open("results/runs.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        t = r.get("type")
        if t == "tokenizer_audit" and "tokens_per_word" in r:
            wiki_t[r["tokenizer"]] = r["tokens_per_word"]
        elif t == "domain_eval" and r.get("kind") == "baseline":
            web_t[r["tokenizer"]] = r["web_tokens_per_word"]
        elif t == "continued_bpe":
            ext = {c["merges"]: c for c in r["checkpoints"]}

api = HfApi()


def info(repo):
    meta = api.get_safetensors_metadata(repo)
    nonemb, emb_shapes = 0, []
    for fm in meta.files_metadata.values():
        for tname, t in fm.tensors.items():
            if "embed_tokens" in tname:
                emb_shapes.append(list(t.shape))
            elif "lm_head" in tname:
                continue
            else:
                n = 1
                for x in t.shape:
                    n *= x
                nonemb += n
    with open(hf_hub_download(repo, "config.json"), encoding="utf-8") as f:
        full = json.load(f)
    cfg = full.get("text_config", full)
    tie = full.get("tie_word_embeddings", cfg.get("tie_word_embeddings", True))
    d, v = cfg["hidden_size"], cfg["vocab_size"]
    assert emb_shapes == [[v, d]], (repo, emb_shapes, v, d)
    return nonemb + v * d * (1 if tie else 2), d, v, tie


def gflops(nonemb, v, d, tpw):
    return 2 * (nonemb + v * d) * tpw / 1e9


rows = []
cfgs = {}
for name, repo, key in BASE:
    try:
        total, d, v, tie = info(repo)
    except Exception as e:
        print(f"FAILED {name}: {str(e)[:150]}")
        continue
    nonemb = total - v * d * (1 if tie else 2)
    cfgs[name] = (total, d, v, tie, nonemb)
    rows.append(
        {
            "name": name, "kind": "original", "params_b": total / 1e9, "nonemb_b": nonemb / 1e9, "vocab_rows": v, "hidden": d, "tied": tie,
            "wiki_tpw": wiki_t[key], "web_tpw": web_t[key],
            "wiki_gf": gflops(nonemb, v, d, wiki_t[key]), "web_gf": gflops(nonemb, v, d, web_t[key]),
        }
    )

for name in ["qwen3-0.6b", "qwen3-1.7b"]:
    if name not in cfgs:
        continue
    total, d, v, tie, nonemb = cfgs[name]
    orig = next(r for r in rows if r["name"] == name)
    for k in EXT_SIZES:
        c = ext[k]
        v2 = max(v, math.ceil((QWEN_REAL_VOCAB + c["new_tokens"]) / 128) * 128)
        rows.append(
            {
                "name": f"{name}+{k // 1000}k", "kind": "extended", "params_b": (total + (v2 - v) * d) / 1e9, "nonemb_b": nonemb / 1e9, "vocab_rows": v2, "hidden": d, "tied": tie,
                "wiki_tpw": c["wiki"], "web_tpw": c["web"],
                "wiki_gf": gflops(nonemb, v2, d, c["wiki"]), "web_gf": gflops(nonemb, v2, d, c["web"]),
                "vs_orig_wiki": orig["wiki_gf"] / gflops(nonemb, v2, d, c["wiki"]),
                "vs_orig_web": orig["web_gf"] / gflops(nonemb, v2, d, c["web"]),
            }
        )

print("cost proxy = 2 x (non-embedding params + vocab rows x hidden) x tokens per word, in GFLOPs per kannada word\n")
head = f"{'model':<18}{'params':>8}{'nonemb':>8}{'vocab':>8}{'hid':>6}{'tie':>5}{'wikiTPW':>9}{'wikiGF':>8}{'webTPW':>8}{'webGF':>8}{'vs orig':>9}"
for kind in ["original", "extended"]:
    print(head)
    for r in sorted((x for x in rows if x["kind"] == kind), key=lambda x: x["wiki_gf"]):
        vs = f"{r['vs_orig_wiki']:.1f}x" if "vs_orig_wiki" in r else ""
        print(
            f"{r['name']:<18}{r['params_b']:>7.2f}B{r['nonemb_b']:>7.2f}B{r['vocab_rows']:>8}{r['hidden']:>6}{str(r['tied']):>5}"
            f"{r['wiki_tpw']:>9.3f}{r['wiki_gf']:>8.1f}{r['web_tpw']:>8.3f}{r['web_gf']:>8.1f}{vs:>9}"
        )
    print()

record = {"type": "cost_proxy", "note": "corrects the earlier cost_proxy record: the safetensors total counted the tied lm_head twice for qwen3, nonemb is now summed from tensor shapes", "note": "corrects the earlier cost_proxy record: the safetensors total counted the tied lm_head twice for qwen3, nonemb is now summed from tensor shapes", "formula": "2 x (nonemb + vocab_rows x hidden) x tokens_per_word", "rows": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows]}
with open("results/runs.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(record) + "\n")
