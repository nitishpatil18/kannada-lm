import hashlib
import json
import os
import time

import tokenizers
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

TRAIN = "data/kn_wiki_train.jsonl"
HELDOUT = "data/kn_wiki_heldout.jsonl"
VOCABS = [16000, 32000, 64000]
GATE_MARGIN = 0.15
PATTERNS = {
    "letters_only": r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",
    "mark_aware": r"'s|'t|'re|'ve|'m|'ll|'d| ?[\p{L}\p{M}]+| ?\p{N}+| ?[^\s\p{L}\p{M}\p{N}]+|\s+(?!\S)|\s+",
}


def read_texts(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def train(pattern, vocab_size, texts):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<|endoftext|>"],
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer, length=len(texts))
    return tok


audit = {}
with open("results/runs.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r.get("type") == "tokenizer_audit" and "tokens_per_word" in r:
            audit[r["tokenizer"]] = r["tokens_per_word"]
best_name = min(audit, key=audit.get)
best = audit[best_name]
gate = best * (1 - GATE_MARGIN)
print(f"best baseline: {best_name} {best} tok/word, gate 2 threshold: {gate:.4f}")

train_texts = read_texts(TRAIN)
held = read_texts(HELDOUT)
n_words = sum(len(t.split()) for t in held)
n_chars = sum(len(t) for t in held)
n_bytes = sum(len(t.encode("utf-8")) for t in held)
train_sha = file_sha(TRAIN)
held_sha = file_sha(HELDOUT)
os.makedirs("data/probe", exist_ok=True)

rows = []
for pname, pattern in PATTERNS.items():
    for v in VOCABS:
        t0 = time.perf_counter()
        tok = train(pattern, v, train_texts)
        train_s = time.perf_counter() - t0
        total = 0
        for i in range(0, len(held), 256):
            total += sum(len(e.ids) for e in tok.encode_batch(held[i : i + 256], add_special_tokens=False))
        rt = sum(tok.decode(tok.encode(t, add_special_tokens=False).ids) == t for t in held[:50])
        tok.save(f"data/probe/{pname}_{v}.json")
        tpw = total / n_words
        rec = {
            "type": "headroom_probe",
            "pretokenizer": pname,
            "vocab_size": tok.get_vocab_size(),
            "tokenizers_version": tokenizers.__version__,
            "train_sha256": train_sha,
            "heldout_sha256": held_sha,
            "n_tokens": total,
            "tokens_per_word": round(tpw, 4),
            "tokens_per_char": round(total / n_chars, 4),
            "bytes_per_token": round(n_bytes / total, 4),
            "roundtrip_ok_of_50": rt,
            "train_time_s": round(train_s),
            "gain_vs_best_baseline": round(1 - tpw / best, 4),
            "hardware": "macbook air cpu",
        }
        rows.append(rec)
        with open("results/runs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{pname:<13}{v:>7} tok/word {tpw:.4f}  gain vs {best_name} {100 * (1 - tpw / best):+.1f}%  train {train_s:.0f}s  rt {rt}/50")

top = min(rows, key=lambda r: r["tokens_per_word"])
verdict = "PASS" if top["tokens_per_word"] <= gate else "FAIL"
print(f"\nvs gemma3: {100 * (1 - top['tokens_per_word'] / audit['gemma3']):+.1f}%   vs qwen3-1.7b: {100 * (1 - top['tokens_per_word'] / audit['qwen3-1.7b']):+.1f}%")
print(f"GATE 2: {verdict} (best probe {top['pretokenizer']} {top['vocab_size']} = {top['tokens_per_word']} tok/word, threshold {gate:.4f})")
