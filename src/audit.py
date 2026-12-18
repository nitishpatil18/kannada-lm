import hashlib
import json
import time

from huggingface_hub import HfApi

HELDOUT = "data/kn_wiki_heldout.jsonl"
BATCH = 128
TOKENIZERS = [
    ("qwen3-0.6b", "hf", "Qwen/Qwen3-0.6B"),
    ("qwen3-1.7b", "hf", "Qwen/Qwen3-1.7B"),
    ("gemma3", "hf", "unsloth/gemma-3-1b-it"),
    ("llama3.2", "hf", "unsloth/Llama-3.2-1B"),
    ("sarvam-1", "hf", "sarvamai/sarvam-1"),
    ("gpt4o-o200k", "tiktoken", "o200k_base"),
]


def load_hf(repo):
    from transformers import AutoTokenizer

    rev = HfApi().model_info(repo).sha
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    tok.model_max_length = int(1e9)
    vocab = tok.get_vocab()
    vocab_sha = hashlib.sha256(json.dumps(sorted(vocab.items())).encode()).hexdigest()[:16]

    def encode(batch):
        return tok(batch, add_special_tokens=False)["input_ids"]

    def decode(ids):
        return tok.decode(ids, clean_up_tokenization_spaces=False)

    return rev, len(tok), vocab_sha, encode, decode


def load_tiktoken(name):
    import tiktoken

    enc = tiktoken.get_encoding(name)
    return "tiktoken " + tiktoken.__version__, enc.n_vocab, None, enc.encode_ordinary_batch, enc.decode


with open(HELDOUT, "rb") as f:
    heldout_sha256 = hashlib.sha256(f.read()).hexdigest()
with open(HELDOUT, encoding="utf-8") as f:
    texts = [json.loads(line)["text"] for line in f]

n_words = sum(len(t.split()) for t in texts)
n_chars = sum(len(t) for t in texts)
n_bytes = sum(len(t.encode("utf-8")) for t in texts)
print(f"heldout: {len(texts)} articles, {n_words} words, {n_chars} chars")

rows = []
for name, kind, ident in TOKENIZERS:
    base = {"type": "tokenizer_audit", "tokenizer": name, "source": ident, "heldout_sha256": heldout_sha256}
    try:
        rev, vocab_size, vocab_sha, encode, decode = load_hf(ident) if kind == "hf" else load_tiktoken(ident)
        roundtrip_ok = sum(decode(encode([t])[0]) == t for t in texts[:50])
        total = 0
        t0 = time.perf_counter()
        for i in range(0, len(texts), BATCH):
            total += sum(len(x) for x in encode(texts[i : i + BATCH]))
        secs = time.perf_counter() - t0
        rec = dict(
            base,
            revision=rev,
            vocab_size=vocab_size,
            vocab_sha=vocab_sha,
            n_articles=len(texts),
            n_words=n_words,
            n_chars=n_chars,
            n_tokens=total,
            tokens_per_word=round(total / n_words, 4),
            tokens_per_char=round(total / n_chars, 4),
            bytes_per_token=round(n_bytes / total, 4),
            tokens_per_sec=round(total / secs),
            roundtrip_ok_of_50=roundtrip_ok,
            hardware="macbook air cpu",
        )
        rows.append(rec)
    except Exception as e:
        rec = dict(base, error=str(e)[:300])
        print(f"FAILED {name}: {str(e)[:200]}")
    with open("results/runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

rows.sort(key=lambda r: r["tokens_per_word"])
print(f"\n{'tokenizer':<13}{'vocab':>8}{'tok/word':>10}{'tok/char':>10}{'byte/tok':>10}{'tok/s':>10}{'rt/50':>7}  vocab_sha")
for r in rows:
    print(
        f"{r['tokenizer']:<13}{r['vocab_size']:>8}{r['tokens_per_word']:>10}{r['tokens_per_char']:>10}"
        f"{r['bytes_per_token']:>10}{r['tokens_per_sec']:>10}{r['roundtrip_ok_of_50']:>7}  {r['vocab_sha']}"
    )
