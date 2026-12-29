---
language:
- kn
- en
license: apache-2.0
base_model: Qwen/Qwen3-1.7B
library_name: transformers
pipeline_tag: text-generation
tags:
- kannada
- tokenizer-adaptation
- embedding-adaptation
---

# kannada-qwen3-1.7b

Qwen3-1.7B with 16,000 added Kannada tokens. Only the 16,000 new embedding rows were trained. Every other weight is the original Qwen3-1.7B, frozen. The goal: make Kannada text cheaper and faster for a compact open-weight model without hurting its Kannada likelihood or its English.

This is a research artifact, not a finished Kannada assistant. Kannada generation quality was not evaluated (see Limitations).

Code, locked specification, every run log and every number below: https://github.com/nitishpatil18/kannada-lm (SPEC.md, results/runs.jsonl).

Demo (token counter in the browser, generation is not hosted): https://huggingface.co/spaces/nitishpatil18/kannada-lm-demo

## What changed

- tokenizer: 16,000 Kannada tokens added to the Qwen3 vocabulary (tokenizer.json sha256_16 `64ae2e7f0748c442`). Real vocabulary 167,669 rows. The embedding matrix has 167,680 rows; the last 11 are padding and are suppressed in `generation_config.json`.
- weights: the 16,000 new rows are trained in two stages with the body frozen. The output head is tied to the embeddings, so the rows serve both input and output.
  - stage 1: 1,190 steps, lr 3e-3, about 39M tokens (38,080 sequences of 1,024 tokens, 10% of them English Wikipedia)
  - stage 2 (leak and drift fixes, below): 300 steps, lr 3e-4, 16 Kannada plus 16 English sequences per batch, with two penalties: one on probability mass sent to the new Kannada tokens at English positions, and one on probability mass sent to tokens of other Indic scripts at Kannada positions
- model file sha256_16 `c6d71f83c2d9236b`
- training data: Kannada Wikipedia and Kannada web text (25,561 and 5,378 training documents, 35.1M tokens with the extended tokenizer) and English Wikipedia (2,600 documents, 12.1M tokens). Exact sources and revisions are in results/runs.jsonl.

## Results

All thresholds were locked in SPEC.md before the runs. A miss is reported as a miss.

| check | result |
|---|---|
| Kannada tokens per text, wiki / web | 5.59x / 5.56x fewer than the original tokenizer |
| bits per byte ratio (adapted over original, lower is better), Kannada wiki | 0.7341 (limit 1.05) |
| same ratio, Kannada web | 0.8150 (limit 1.05) |
| same ratio, English | 1.0001 (limit 1.02) |
| IndicXNLI (Kannada) LoRA fine-tune, test accuracy | 75.83% against 72.24% for the original model (n=5010, one seed; the previous adapted version scored 76.11%), 5.31x fewer tokens per example |
| English text with Kannada characters in sampled output | 0 of 200 prompts (95% upper bound 1.9%) on 200 held-out English documents; on an earlier set of 200 the original had 0 and the first adapted version 30 |
| Kannada prompt continued in another Indic script in sampled output | 1 of 200 fresh prompts (0.1% to 2.8%) and 4 of 100 earlier prompts (1.6% to 9.8%); on the earlier prompts the original had 0, the first adapted version 5 and the previous one 9; on the fresh prompts the original had 0 of 200, the first adapted version 6 and the previous version 15 |

Inference cost on a Kaggle T4 (fp16, the stage 1 rows; the architecture and shapes are identical, so these costs do not depend on the row values; this exact set of weights was not re-measured):

- decode time per 1,000 Kannada words: 5.30x lower (530.8 s to 100.2 s)
- time to first token for a 200-word prompt: 9.78x lower (1.322 s to 0.135 s)
- KV cache per 1,000 words: 5.85x smaller (1,328.6 MB to 227.1 MB)
- time per generated token is equal (50.1 ms and 49.8 ms), so the saving comes from needing fewer tokens
- weights are 1.9% larger (3.44 GB to 3.51 GB)

The T4 numbers were recomputed from the run's per-prompt detail file because the screen output was lost; the same formulas reproduce the Mac run exactly. They are marked as such in results/runs.jsonl.

## The English code-switching problem and its fix

After stage 1 the model sometimes inserted Kannada into English continuations (30 of 200 fresh English Wikipedia prompts, default sampling); the original model never did. Bits per byte on English could not see this, because it measures likelihood and not sampled text. A first fix attempt (plain cross-entropy replay) cut it to 17 of 200 and missed its locked limit of 4. A second attempt added a penalty on the total probability of the new tokens at English positions and met all three locked conditions: 0 of 200 on a fresh evaluation set, gate 4 rerun, and the IndicXNLI rerun. Both attempts are reported in the repository.

## The Hindi script drift and its fix

The version that fixed the English leak had a different weakness. When a Kannada prompt was continued with sampling, it drifted into Hindi script (Devanagari) in 9 of 100 prompts, against 5 of 100 for the first adapted version and 0 of 100 for the original. A probe of the probability mass on other-script tokens showed the mass was larger than in the first version, mostly on tokens that start a word, and concentrated in the first positions of a continuation. The cause of the drift itself was not tested. This version is a third attempt, locked in SPEC.md before training: stage 2 from the same stage 1 rows with the same recipe, plus one extra penalty on the probability mass of other-Indic-script tokens at Kannada positions. All four locked conditions were met: 1 of 200 drifting continuations on 200 fresh prompts (limit 8, and at most half of the previous version, which had 15), 0 of 200 English leaks on 200 new English documents, bits per byte ratios within 0.01 of the previous version, and IndicXNLI accuracy of 75.83% (limit 75.11%). The drift is reduced, not gone; see Limitations.

## Use

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "nitishpatil18/kannada-qwen3-1.7b"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)

ids = tok("ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ", return_tensors="pt")
out = model.generate(**ids, max_new_tokens=60)
print(tok.decode(out[0], skip_special_tokens=True))
```

Tested with transformers 5.27.1 and torch 2.16.0. The default `generation_config.json` samples (temperature 0.6, top_k 20, top_p 0.95) and suppresses the padding rows. The English leak test of this version was run at repetition penalty 1.0 only (the previous version was also tested at 1.1).

## Limitations

- Kannada generation quality was not evaluated, and free-running Kannada has measured weaknesses. (1) Drift into other scripts: on 200 fresh held-out Kannada Wikipedia prompts (10 words, 120 new tokens, default sampling) 1 continuation drifted into another Indic script (10 or more characters) and on 100 earlier prompts 4 did, 5 of 300 together (1.7%). The original model had 0 of 100 on the earlier prompts and 0 of 200 on the fresh ones. The probability mass on other-script tokens is lowest after the first few tokens and still highest in the first ten positions of a continuation, and a greedy continuation of a two-word prompt was still in Gujarati script. (2) Broken characters: 13 of 300 continuations (4.3%) contained a replacement character that was not the last character, against 0 of 100 for the original on the earlier prompts (the previous adapted version had 20 of 300). (3) Repetition loops are visible in samples and were not measured. Likelihood metrics such as bits per byte cannot see these failures. Samples can also be incoherent or factually wrong. No claim of better Kannada generation is made; the evidence is likelihood, token cost, and one fine-tuned classification task.
- The IndicXNLI data is machine translated, the fine-tune used one seed, and the token reduction margin over the 5x limit is small and tied to the fixed prompt template.
- The English leak bound covers 200 English Wikipedia prompts with 120 new tokens at one seed. It does not cover other prompt styles or other languages.
- Only the embedding rows were adapted. The body is unchanged, so this model has no new Kannada knowledge beyond what the new rows can express.
- Inference cost was measured on one T4 setup; other hardware and servers may differ.

## License

Apache-2.0, as the base model Qwen/Qwen3-1.7B.
