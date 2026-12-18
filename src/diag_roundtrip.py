import json
import re
import sys

from huggingface_hub import HfApi, hf_hub_download
from tokenizers import Tokenizer

REPO = "Qwen/Qwen3-1.7B"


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


U2B = {v: k for k, v in bytes_to_unicode().items()}
tok = Tokenizer.from_file("data/qwen3_kn_ext/tokenizer.json")
orig = Tokenizer.from_file(hf_hub_download(REPO, "tokenizer.json", revision=HfApi().model_info(REPO).sha))


def rt(x, t):
    return x.decode(x.encode(t, add_special_tokens=False).ids) == t


with open("data/kn_wiki_heldout.jsonl", encoding="utf-8") as f:
    texts = [json.loads(line)["text"] for line in f][:50]
bad = [i for i, t in enumerate(texts) if not rt(tok, t)]
bad_orig = [i for i, t in enumerate(texts) if not rt(orig, t)]
print("failing docs, extended:", bad, " original qwen3:", bad_orig)
if not bad:
    sys.exit("no failures reproduced")

t = texts[bad[0]]
prefix, culprit = "", None
for part in re.findall(r"\S+|\s+", t):
    prefix += part
    if not rt(tok, prefix):
        culprit = part
        break
print("first failing part:", repr(culprit), " prefix chars:", len(prefix))

enc = tok.encode(prefix, add_special_tokens=False)
got, spans = b"", []
for s in enc.tokens:
    b = bytes(U2B[c] for c in s)
    spans.append((len(got), len(got) + len(b)))
    got += b
want = prefix.encode("utf-8")
lossless = got == want
print("encode lossless (token bytes == text bytes):", lossless)
print("roundtrip with skip_special_tokens=False:", tok.decode(enc.ids, skip_special_tokens=False) == prefix)

if not lossless:
    bp = next((i for i, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))
else:
    dec = tok.decode(enc.ids)
    cp = next((i for i, (x, y) in enumerate(zip(dec, prefix)) if x != y), min(len(dec), len(prefix)))
    print("decode differs at char", cp, "| original:", repr(prefix[max(0, cp - 15) : cp + 15]), "| decoded:", repr(dec[max(0, cp - 15) : cp + 15]))
    bp = len(prefix[:cp].encode("utf-8"))
k = next((j for j, (lo, hi) in enumerate(spans) if lo <= bp < hi), len(spans) - 1)
for j in range(max(0, k - 3), min(len(spans), k + 4)):
    print(j, enc.ids[j], repr(enc.tokens[j]), "<-- here" if j == k else "")
