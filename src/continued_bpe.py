import collections
import heapq
import json
import os
import time

import regex
from huggingface_hub import HfApi, hf_hub_download
from tokenizers import Tokenizer

REPO = "Qwen/Qwen3-1.7B"
MIN_COUNT = 3
MAX_MERGES = 40000
MIN_PAIR = 20
CHECKPOINTS = [2000, 4000, 8000, 16000, 24000, 32000, 40000]
GATE3 = 0.90
SAMPLE = "ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಬೆಂಗಳೂರು"
OLD_LETTERS = r"[^\r\n\p{L}\p{N}]?\p{L}+"
NEW_LETTERS = r"[^\r\n\p{L}\p{M}\p{N}]?[\p{L}\p{M}]+"
OLD_PUNCT = r" ?[^\s\p{L}\p{N}]+[\r\n]*"
NEW_PUNCT = r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
PATTERN = []


def read_texts(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


def iter_texts(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)["text"]


def patch(node):
    if isinstance(node, dict):
        if node.get("type") == "Split" and "Regex" in node.get("pattern", {}):
            pat = node["pattern"]["Regex"]
            assert pat.count(OLD_LETTERS) == 1 and pat.count(OLD_PUNCT) == 1, "unexpected qwen regex: " + pat
            new = pat.replace(OLD_LETTERS, NEW_LETTERS).replace(OLD_PUNCT, NEW_PUNCT)
            node["pattern"]["Regex"] = new
            PATTERN.append(new)
            return True
        return any(patch(v) for v in node.values())
    if isinstance(node, list):
        return any(patch(v) for v in node)
    return False


def bytes_to_unicode():
    bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def tokens_per_word(tok, texts, n_words):
    n = 0
    for i in range(0, len(texts), 256):
        n += sum(len(e.ids) for e in tok.encode_batch(texts[i : i + 256], add_special_tokens=False))
    return n / n_words


t0 = time.perf_counter()
rev = HfApi().model_info(REPO).sha
path = hf_hub_download(REPO, "tokenizer.json", revision=rev)
with open(path, encoding="utf-8") as f:
    raw = json.load(f)
assert patch(raw), "no regex found"
pattern = regex.compile(PATTERN[0])
base = Tokenizer.from_str(json.dumps(raw))
assert len(pattern.findall(SAMPLE)) == 3, "python regex does not give 3 pieces"
assert len(base.pre_tokenizer.pre_tokenize_str(SAMPLE)) == 3, "patched tokenizer does not give 3 pieces"
print("patch check ok: sample is 3 pieces in both regex engines")

vocab0 = raw["model"]["vocab"]
base_merges = raw["model"]["merges"]
pair_style = isinstance(base_merges[0], list)
tok_str = {i: s for s, i in vocab0.items()}
next_id = max(max(vocab0.values()), max(t["id"] for t in raw.get("added_tokens", []))) + 1
first_new_id = next_id

kn = regex.compile(r"[\u0c80-\u0cff]")
counts = collections.Counter()
for p in ["data/kn_wiki_train.jsonl", "data/kn_web_train.jsonl"]:
    for t in iter_texts(p):
        counts.update(pattern.findall(t))
kn_total = sum(c for w, c in counts.items() if kn.search(w))
kn_words = [(w, c) for w, c in counts.items() if c >= MIN_COUNT and kn.search(w)]
kept = sum(c for _, c in kn_words)
coverage = kept / kn_total
del counts
print(f"kannada pretokens kept: {len(kn_words)} unique, covering {100 * coverage:.1f} percent of kannada pretoken occurrences ({time.perf_counter() - t0:.0f}s)")

B2U = bytes_to_unicode()
seqs, freqs = [], []
mismatch = 0
for j, (w, c) in enumerate(kn_words):
    mapped = "".join(B2U[b] for b in w.encode("utf-8"))
    ids = [t.id for t in base.model.tokenize(mapped)]
    if j < 300 and ids != base.encode(w, add_special_tokens=False).ids:
        mismatch += 1
    seqs.append(ids)
    freqs.append(c)
assert mismatch == 0, f"model.tokenize disagrees with encode on {mismatch} of 300 words"
print(f"initial tokenization done, avg {sum(len(s) * f for s, f in zip(seqs, freqs)) / kept:.2f} tokens per pretoken ({time.perf_counter() - t0:.0f}s)")

pair_counts = collections.defaultdict(int)
pair_words = collections.defaultdict(set)
for i, (s, c) in enumerate(zip(seqs, freqs)):
    for p in zip(s, s[1:]):
        pair_counts[p] += c
        pair_words[p].add(i)
heap = [(-c, p) for p, c in pair_counts.items()]
heapq.heapify(heap)

new_vocab = {}
learned = []
while len(learned) < MAX_MERGES and heap:
    negc, p = heapq.heappop(heap)
    c = pair_counts.get(p, 0)
    if c <= 0 or c > -negc:
        continue
    if c < -negc:
        heapq.heappush(heap, (-c, p))
        continue
    if c < MIN_PAIR:
        break
    a, b = p
    s = tok_str[a] + tok_str[b]
    if s in vocab0:
        nid = vocab0[s]
    elif s in new_vocab:
        nid = new_vocab[s]
    else:
        nid = next_id
        next_id += 1
        new_vocab[s] = nid
    tok_str[nid] = s
    learned.append((a, b, nid, c))
    delta = collections.defaultdict(int)
    for i in list(pair_words[p]):
        old = seqs[i]
        new, j, n = [], 0, len(old)
        while j < n:
            if j < n - 1 and old[j] == a and old[j + 1] == b:
                new.append(nid)
                j += 2
            else:
                new.append(old[j])
                j += 1
        if len(new) == n:
            pair_words[p].discard(i)
            continue
        f = freqs[i]
        old_occ = collections.Counter(zip(old, old[1:]))
        new_occ = collections.Counter(zip(new, new[1:]))
        for q, k in old_occ.items():
            delta[q] -= k * f
        for q, k in new_occ.items():
            delta[q] += k * f
        for q in old_occ.keys() - new_occ.keys():
            pair_words[q].discard(i)
        for q in new_occ.keys() - old_occ.keys():
            pair_words[q].add(i)
        seqs[i] = new
    pair_words.pop(p, None)
    for q, d in delta.items():
        if d == 0:
            continue
        nc = pair_counts.get(q, 0) + d
        if nc <= 0:
            pair_counts.pop(q, None)
        else:
            pair_counts[q] = nc
            if d > 0:
                heapq.heappush(heap, (-nc, q))
    if len(learned) % 2000 == 0:
        print(f"  merges {len(learned)}  last pair count {c}  ({time.perf_counter() - t0:.0f}s)")
print(f"learned {len(learned)} merges, {len(new_vocab)} new tokens ({time.perf_counter() - t0:.0f}s)")


def build(k):
    merges = list(base_merges)
    vocab = dict(vocab0)
    for t in raw.get("added_tokens", []):
        vocab.setdefault(t["content"], t["id"])
    for a, b, nid, c in learned[:k]:
        sa, sb = tok_str[a], tok_str[b]
        merges.append([sa, sb] if pair_style else sa + " " + sb)
        vocab.setdefault(sa + sb, nid)
    model = dict(raw["model"])
    model["vocab"] = vocab
    model["merges"] = merges
    r2 = dict(raw)
    r2["model"] = model
    return r2, len(vocab) - len(vocab0) - len(raw.get("added_tokens", []))


wiki = read_texts("data/kn_wiki_heldout.jsonl")
web = read_texts("data/kn_web_heldout.jsonl")
texts = {"wiki": wiki, "web": web}
n_words = {d: sum(len(t.split()) for t in texts[d]) for d in texts}
best = {"wiki": 1e9, "web": 1e9}
with open("results/runs.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r.get("type") == "tokenizer_audit" and "tokens_per_word" in r:
            best["wiki"] = min(best["wiki"], r["tokens_per_word"])
        if r.get("type") == "domain_eval" and r.get("kind") == "baseline":
            best["web"] = min(best["web"], r["web_tokens_per_word"])
thr = {d: best[d] * GATE3 for d in best}

ks = [k for k in CHECKPOINTS if k <= len(learned)]
if not ks or ks[-1] != len(learned):
    ks.append(len(learned))
rows = []
print(f"\ngate 3 thresholds: wiki {thr['wiki']:.4f}, web {thr['web']:.4f}")
print(f"{'merges':>7}{'new_tok':>9}{'wiki':>8}{'web':>8}  gate3")
for k in ks:
    r2, added = build(k)
    tok = Tokenizer.from_str(json.dumps(r2))
    w1 = tokens_per_word(tok, wiki, n_words["wiki"])
    w2 = tokens_per_word(tok, web, n_words["web"])
    ok = w1 <= thr["wiki"] and w2 <= thr["web"]
    rows.append({"merges": k, "new_tokens": added, "wiki": round(w1, 4), "web": round(w2, 4), "gate3_pass": ok})
    print(f"{k:>7}{added:>9}{w1:>8.3f}{w2:>8.3f}  {'PASS' if ok else 'no'}")

r2, added = build(len(learned))
final = Tokenizer.from_str(json.dumps(r2))
rt = {d: sum(final.decode(final.encode(t, add_special_tokens=False).ids) == t for t in texts[d][:300]) for d in texts}
for t in raw.get("added_tokens", []):
    assert final.token_to_id(t["content"]) == t["id"], "special token id changed: " + t["content"]
os.makedirs("data/qwen3_kn_ext", exist_ok=True)
with open("data/qwen3_kn_ext/tokenizer.json", "w", encoding="utf-8") as f:
    json.dump(r2, f, ensure_ascii=False)
with open("data/qwen3_kn_ext/new_merges.json", "w", encoding="utf-8") as f:
    json.dump([[tok_str[a], tok_str[b], nid, c] for a, b, nid, c in learned], f, ensure_ascii=False)
print(f"final roundtrip wiki {rt['wiki']}/300 web {rt['web']}/300, saved to data/qwen3_kn_ext/")
assert rt["wiki"] == min(300, len(wiki)) and rt["web"] == min(300, len(web)), "roundtrip failures remain"

record = {
    "type": "continued_bpe",
    "base": REPO,
    "revision": rev,
    "min_count": MIN_COUNT,
    "min_pair": MIN_PAIR,
    "unique_kannada_pretokens": len(kn_words),
    "occurrence_coverage": round(coverage, 4),
    "merges_learned": len(learned),
    "first_new_id": first_new_id,
    "thresholds": {d: round(thr[d], 4) for d in thr},
    "checkpoints": rows,
    "roundtrip_ok_of_300": rt,
    "fix": "special tokens added to model vocab to keep their ids",
    "total_time_s": round(time.perf_counter() - t0),
}
with open("results/runs.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(record) + "\n")
