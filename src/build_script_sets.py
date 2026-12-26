"""Classify every real token of the extended vocabulary by the indic script of its text.

Byte-level BPE tokens are classified by the UTF-8 bytes: E0 followed by a second byte that identifies
the script block. Tokens that hold only a bare lead byte or only continuation bytes cannot be
classified and are left out (so masses computed from these sets are lower bounds).
"""
import hashlib
import json

from tokenizers import Tokenizer


def bytes_to_unicode():
    """the standard GPT-2 byte to printable character table"""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\u00a1"), ord("\u00ac") + 1)) + list(range(ord("\u00ae"), ord("\u00ff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


TOK = "artifacts/tokenizer_kn16k.json"
R, V = 151669, 167669
SECOND = {0xA4: "devanagari", 0xA5: "devanagari", 0xA6: "bengali", 0xA7: "bengali", 0xA8: "gurmukhi", 0xA9: "gurmukhi",
          0xAA: "gujarati", 0xAB: "gujarati", 0xAC: "oriya", 0xAD: "oriya", 0xAE: "tamil", 0xAF: "tamil",
          0xB0: "telugu", 0xB1: "telugu", 0xB2: "kannada", 0xB3: "kannada", 0xB4: "malayalam", 0xB5: "malayalam",
          0xB6: "sinhala", 0xB7: "sinhala"}
inv = {c: b for b, c in bytes_to_unicode().items()}
tk = Tokenizer.from_file(TOK)
vocab = tk.get_vocab()
by_id = {i: t for t, i in vocab.items() if i < V}
assert len(by_id) == V, len(by_id)
sets = {}
mixed = 0
examples = {}
for i in range(V):
    t = by_id[i]
    if any(ch not in inv for ch in t):
        continue
    b = bytes(inv[ch] for ch in t)
    found = set()
    for j in range(len(b) - 1):
        if b[j] == 0xE0 and b[j + 1] in SECOND:
            found.add(SECOND[b[j + 1]])
    if not found:
        continue
    if len(found) > 1:
        mixed += 1
        continue
    sc = next(iter(found))
    sets.setdefault(sc, []).append(i)
    examples.setdefault(sc, []).append(b.decode("utf-8", errors="replace"))
new_kn = [i for i in sets.get("kannada", []) if i >= R]
print("tokens per script:", {k: len(v) for k, v in sorted(sets.items())})
print("mixed-script tokens skipped:", mixed)
print(f"new tokens (ids {R}..{V - 1}) classified kannada: {len(new_kn)} of {V - R}")
print("old tokens classified kannada:", len([i for i in sets.get('kannada', []) if i < R]))
for sc in sets:
    print(sc, [e for e in examples[sc][:6]])
out = {"tokenizer_sha256_16": hashlib.sha256(open(TOK, "rb").read()).hexdigest()[:16], "R": R, "V": V, "sets": sets}
txt = json.dumps(out)
open("artifacts/script_token_sets.json", "w").write(txt)
print("saved artifacts/script_token_sets.json sha256_16", hashlib.sha256(txt.encode()).hexdigest()[:16])
