# KannadaLM Systems Lab

Can a compact open-weight LLM be made cheaper and faster at Kannada generation without hurting Kannada or English quality?

This project tests that on Qwen3-1.7B by adapting the tokenizer, training only the new embeddings, and measuring quality and cost with pre-registered pass/fail gates. Every number below comes from `results/runs.jsonl`, and every gate threshold was locked in `SPEC.md` before the run.

## Headline results

| what | result |
|---|---|
| Kannada tokens per word | 11.56 (original Qwen3) down to 2.08 (Wikipedia) and 1.91 (web) |
| tokens on held-out Kannada text | 5.59x fewer (Wikipedia), 5.56x fewer (web) |
| English | identical tokenization, bits per byte ratio 1.002 (limit 1.02) |
| Kannada language modelling (gate 4) | bits per byte ratio 0.723 (Wikipedia) and 0.806 (web), limit 1.05, PASS |
| Kannada task, IndicXNLI test (gate 5) | 76.3% vs 72.2% accuracy, +4.05 points (95% CI +2.9 to +5.2), PASS |
| cost of that task | 5.31x fewer tokens per example, fine-tuning 5.5x faster, test scoring 5.0x faster |

A bits per byte ratio below 1 means the adapted model needs fewer bits per byte of text than the original. Both Kannada sets are held out, but they come from the same two domains (Wikipedia and web) as the embedding training data. Other domains were not tested.

## Why the original model is slow and costly in Kannada

Qwen3's pre-tokenizer regex has no rule for Unicode combining marks, which Kannada uses inside every word. Words get cut into fragments before byte-pair merging even starts, so the model needs about 11.6 tokens for an average Kannada word (measured on 300 Wikipedia articles). More tokens means more compute, a shorter effective context and a higher bill per word.

## What was changed

1. Continued byte-pair encoding on top of Qwen3's own merges, with the combining marks handled correctly, adds 16,000 Kannada tokens. The vocabulary grows from 151,669 to 167,669 real rows (the embedding matrix is padded to 167,680).
2. The new embedding rows are initialised from the mean of the original sub-token embeddings.
3. Only those 16,000 embedding rows are trained: 1,190 steps, learning rate 3e-3, about 39M tokens of Kannada Wikipedia and web text, on 2x T4. The transformer body is frozen, so English behaviour cannot drift through the body.
4. The adapted model is exported with the old rows verified identical to the original.

The base model is pinned to revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` of `Qwen/Qwen3-1.7B`.

## Gates

| gate | question | threshold (locked in SPEC.md) | result |
|---|---|---|---|
| 4 | does language modelling quality hold? | bits per byte ratio at most 1.05 on Kannada, 1.02 on English | PASS (0.723, 0.806, 1.002) |
| 5 | does it still do a Kannada task, cheaper? | accuracy within 2.0 points of the original and at least 5x fewer tokens | PASS (+4.05 points, 5.31x) |
| 6 | faster inference, real latency and cost, demo, release | to be locked before running | not started |

### Gate 5 setup

Both models get the same LoRA fine-tune (rank 16, 20,000 IndicXNLI training rows, learning rate 4e-4 chosen on dev, 625 steps, one seed each). The test set (5,010 examples) was scored once per model. Per-example predictions are in `results/`.

### Extra zero-shot benchmarks (reported, not gated)

| benchmark | n | chance | original | adapted | difference (95% CI) | token reduction |
|---|---|---|---|---|---|---|
| Belebele (Kannada) | 900 | 0.25 | 0.388 | 0.373 | -0.014 (-0.052 to +0.022) | 5.86x |
| IndicCOPA (Kannada) | 500 | 0.50 | 0.486 | 0.516 | +0.030 (-0.016 to +0.078) | 5.97x |
| IndicSentiment (Kannada) | 998 | 0.50 | 0.735 | 0.843 | +0.107 (+0.073 to +0.139) | 5.62x |
| Kannada-ARC | 2514 | 0.25 | 0.312 | 0.334 | +0.022 (+0.002 to +0.043) | 5.07x |

Reading these honestly: IndicCOPA is at chance for both models, so it says nothing. Belebele shows no clear difference. ARC is borderline and is machine-translated data. Part of the IndicSentiment gain is a smaller positive-label bias in the original model, but positive recall also rose, so it is not only bias.

## Limitations

- One training seed per model, so the confidence intervals cover test-set sampling only, not seed variance.
- IndicXNLI is machine-translated.
- The 5.31x token reduction on IndicXNLI is a small margin over the 5x threshold and depends on the fixed prompt template.
- Only the tokenizer and the new embeddings changed. The body was not trained, and continued training of the body was not run.
- A leakage check on English text found a small probability mass on the new Kannada tokens. The figure is in `results/runs.jsonl` (record type `leakage_check`).
- Embedding rows 167,669 to 167,679 are padding and must be masked at inference.
- Gate 5 fine-tuning ran in fp16 on T4 GPUs; the earlier zero-shot and gate 4 evaluations ran in bf16 on a Mac.
- IndicXNLI label meaning (0, 1, 2) was assumed to be entailment, neutral, contradiction and not verified.

## Repository

- `SPEC.md`: the locked specification, gate thresholds and every dated result note
- `results/runs.jsonl`: append-only log; every number in this README comes from it
- `results/`: per-example predictions for the benchmarks
- `artifacts/tokenizer_kn16k.json`: the extended tokenizer
- `src/`: scripts for corpus building, tokenizer extension, embedding warmup, gate 4 evaluation, export, leakage check, zero-shot benchmarks and the gate 5 fine-tune and bootstrap

Model weights and training data are not in the repository.

## Status

Gates 4 and 5 are done. Next is gate 6: KV cache and speculative decoding on the adapted model, real latency and cost per 1,000 Kannada words (including the larger-vocabulary overhead), a demo and a model release.
