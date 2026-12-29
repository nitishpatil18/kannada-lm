# KannadaLM Systems Lab

Can a compact open-weight LLM be made cheaper and faster at Kannada generation without hurting Kannada or English quality?

This project tests that on Qwen3-1.7B by adapting the tokenizer, training only the new embeddings, and measuring quality and cost with pre-registered pass/fail gates. Every number below comes from `results/runs.jsonl`, and every gate threshold was locked in `SPEC.md` before the run.

Released model (v3): https://huggingface.co/nitishpatil18/kannada-qwen3-1.7b (weights revision `8d937b6004a3e615588df080fe3da3ec9f524813`, Apache-2.0). The previous release, v2b, stays available at revision `829f1e3e3a8260b7f4867767c5969b77954edca2`.

Live demo (token counter, runs in your browser): https://huggingface.co/spaces/nitishpatil18/kannada-lm-demo

## Headline results

| what | result |
|---|---|
| Kannada tokens per word | 11.56 (original Qwen3) down to 2.08 (Wikipedia) and 1.91 (web) |
| tokens on held-out Kannada text | 5.59x fewer (Wikipedia), 5.56x fewer (web) |
| English likelihood | identical tokenization, bits per byte ratio 1.0001 for the released model (limit 1.02) |
| English sampled text (report only) | the stage 1 model put Kannada characters into 30 of 200 sampled English continuations on a fresh prompt set (earlier sets: 8% and 10%), the original into 0 of 200. A first fix (v2) cut it to 17 of 200 and missed its limit. A second fix with a penalty term (v2b) gave 0 of 200, and the released v3 gave 0 of 200 on another fresh set (95% upper bound 1.9% each) |
| Kannada free-running generation (report only) | continued in another Indic script on 1 of 200 fresh held-out Kannada prompts (0.1% to 2.8%) and 4 of 100 earlier prompts (1.6% to 9.8%) for the released v3, against 15 of 200 and 9 of 100 for the previous v2b, 6 of 200 and 5 of 100 for v1, and 0 of 200 and 0 of 100 for the original; broken characters mid-text in 13 of 300 against 0 of 100 for the original. See limitations |
| Kannada language modelling (gate 4) | released model: bits per byte ratio 0.734 (Wikipedia) and 0.815 (web), limit 1.05, PASS (stage 1: 0.723 and 0.806) |
| Kannada task, IndicXNLI test (gate 5) | released model: 75.8% vs 72.2% accuracy, +3.59 points, PASS (stage 1: 76.3%, +4.05 points, 95% CI +2.9 to +5.2; no interval computed for the released model) |
| cost of that task | 5.31x fewer tokens per example, fine-tuning 5.5x faster (1,450 s against 7,918 s), test scoring 4.9x faster (74 s against 361 s) |
| inference cost (gate 6a, Tesla T4, fp16) | decode latency per 1,000 words 5.30x lower, time to first token 9.78x lower, KV cache 5.85x smaller, PASS (measured with the stage 1 rows, same architecture and tokenizer as the released model) |

A bits per byte ratio below 1 means the adapted model needs fewer bits per byte of text than the original. Both Kannada sets are held out, but they come from the same two domains (Wikipedia and web) as the embedding training data. Other domains were not tested.

## Why the original model is slow and costly in Kannada

Qwen3's pre-tokenizer regex has no rule for Unicode combining marks, which Kannada uses inside every word. Words get cut into fragments before byte-pair merging even starts, so the model needs about 11.6 tokens for an average Kannada word (measured on 300 Wikipedia articles). More tokens means more compute, a shorter effective context and a higher bill per word.

## What was changed

1. Continued byte-pair encoding on top of Qwen3's own merges, with the combining marks handled correctly, adds 16,000 Kannada tokens. The vocabulary grows from 151,669 to 167,669 real rows (the embedding matrix is padded to 167,680).
2. The new embedding rows are initialised from the mean of the original sub-token embeddings.
3. Only those 16,000 embedding rows are trained, in two stages. Stage 1: 1,190 steps, learning rate 3e-3, about 39M tokens of Kannada Wikipedia and web text (10% of the sequences are English Wikipedia), on 2x T4. Stage 2 (the English leak fix and the script drift fix, see below): 300 steps from the stage 1 rows with two penalty terms, one on English text and one on Kannada text. The transformer body is frozen, so English behaviour cannot drift through the body.
4. The adapted model is exported with the old rows verified identical to the original.

The base model is pinned to revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` of `Qwen/Qwen3-1.7B`.

## Gates

| gate | question | threshold (locked in SPEC.md) | result |
|---|---|---|---|
| 4 | does language modelling quality hold? | bits per byte ratio at most 1.05 on Kannada, 1.02 on English | PASS on the stage 1 model (0.723, 0.806, 1.002) |
| 5 | does it still do a Kannada task, cheaper? | accuracy within 2.0 points of the original and at least 5x fewer tokens | PASS on the stage 1 model (+4.05 points, 5.31x) |
| 6a | is inference cheaper in real measured terms? | decode latency, time to first token and KV cache per 1,000 words each at least 4.0x better on a T4 | PASS on the stage 1 rows (5.30x, 9.78x, 5.85x) |
| v2 | does a second embedding stage remove the English leak? | at most 2.0% of 200 fresh English outputs contain Kannada, and gates 4 and 5 still pass | MISS (6.0%, v1 had 10.0%) |
| v2b | does a second stage with a penalty term remove the English leak? | at most 4 of 200 fresh English outputs contain Kannada, gate 4 and gate 5 pass again with the same thresholds | PASS (0 of 200; gate 4 0.729, 0.812, 1.0001; gate 5 +3.87 points, 5.31x), previous release |
| v3 | does a third attempt with a script-drift penalty cut the drift without bringing back the English leak or hurting gates 4 and 5? | all four conditions locked in SPEC.md | PASS (drift 1 of 200 against 15 for v2b; English leak 0 of 200; gate 4 0.734, 0.815, 1.0001; gate 5 +3.59 points, 5.31x), released |
| 6b | speculative decoding | to be locked before running | not started |
| 6c | model release and demo | no threshold | model released (v3, revision `8d937b6004a3e615588df080fe3da3ec9f524813`), demo live (token counter Space; generation runs locally with `demo/app.py`) |

### Gate 5 setup

Both models get the same LoRA fine-tune (rank 16, 20,000 IndicXNLI training rows, learning rate 4e-4 chosen on dev, 625 steps, one seed each). The test set (5,010 examples) was scored once per model. Per-example predictions are in `results/`.

### Gate 6a setup (inference cost)

Both models run through the same transformers generate path with a KV cache, greedy decoding and batch size 1. Prompts are held-out Kannada Wikipedia articles: 50 prompts of 30 words for decoding (256 new tokens each, after 3 warmup runs) and 20 prompts of 200 words for time to first token. Latency per 1,000 words is seconds per token times tokens per word of the generated text. KV cache per 1,000 words comes from the model config and the measured tokens per word. The gate was decided on a Kaggle T4 in fp16 with a 4.0x threshold on all three measures.

| measure (T4, fp16) | original | adapted | ratio |
|---|---|---|---|
| decode latency per 1,000 words | 530.8 s | 100.2 s | 5.30x |
| time to first token, 200-word prompt | 1.322 s | 0.135 s | 9.78x |
| KV cache per 1,000 words | 1328.6 MB | 227.1 MB | 5.85x |
| decode time per token | 50.1 ms | 49.8 ms | 1.01x |

The speedup comes from needing fewer tokens, not from faster steps: time per token is the same. The first-token gain is larger than the token ratio because prefill cost grows faster than linearly with prompt length. A report-only run on a Mac (bf16) gave 4.80x, 4.91x and 5.85x. The weights grow 1.9% (3.44 to 3.51 GB) because of the larger vocabulary.

These numbers were measured with the stage 1 rows. The released model has the same architecture and tokenizer and was not remeasured.

### Extra zero-shot benchmarks (reported, not gated)

| benchmark | n | chance | original | adapted | difference (95% CI) | token reduction |
|---|---|---|---|---|---|---|
| Belebele (Kannada) | 900 | 0.25 | 0.388 | 0.373 | -0.014 (-0.052 to +0.022) | 5.86x |
| IndicCOPA (Kannada) | 500 | 0.50 | 0.486 | 0.516 | +0.030 (-0.016 to +0.078) | 5.97x |
| IndicSentiment (Kannada) | 998 | 0.50 | 0.735 | 0.843 | +0.107 (+0.073 to +0.139) | 5.62x |
| Kannada-ARC | 2514 | 0.25 | 0.312 | 0.334 | +0.022 (+0.002 to +0.043) | 5.07x |

Reading these honestly: IndicCOPA is at chance for both models, so it says nothing. Belebele shows no clear difference. ARC is borderline and is machine-translated data. Part of the IndicSentiment gain is a smaller positive-label bias in the original model, but positive recall also rose, so it is not only bias.

### v2 attempt: English leak fix (missed its gate)

A 300-step second embedding stage started from the v1 rows, with half English and half Kannada sequences (the English ones unseen in stage 1) at a tenth of the learning rate. The plan and the pass conditions were locked in `SPEC.md` before training. On 200 fresh held-out English prompts, v2 put Kannada into 12 outputs (6.0%, 95% CI 3.5% to 10.2%), against 20 for v1 (10.0%) and 0 for the original. Every v2 leak was also a v1 leak (sign test p = 0.008) and long switches fell from 4 to 1, but the limit was 2.0%, so v2 failed and was not released. Gates 4 and 5 were not rerun for v2 because the plan required all three conditions.

### v2b attempt: English leak fix with a penalty term (passed, released)

v2 stopped improving because plain cross-entropy barely pushes down a wrong token that already has a tiny probability (its gradient equals that probability). This is an interpretation and was not tested as a cause. Attempt 2 (v2b) started again from the v1 rows with the same 300 steps and batch mix and added a penalty on English sequences: the log of the total probability on the 16,000 new tokens above a threshold of 1e-4, weight 1.0. The plan and all three pass conditions were locked in `SPEC.md` before training, and the attempt is disclosed as attempt 2.

All three conditions were met. (1) On 200 fresh held-out English prompts that were in no training stage, v2b put Kannada into 0 outputs (95% upper bound 1.9%), against 30 for v1, 17 for v2 and 0 for the original; at repetition penalty 1.1 it was also 0 of 200. (2) Gate 4 rerun: Kannada Wikipedia and web ratios 0.729 and 0.812, English 1.0001. (3) Gate 5 rerun with the same recipe: 76.1% against 72.2% for the original (+3.87 points; v1 was 76.3%), 5.31x fewer tokens. v2b is the released model. One training run and one seed. Gate 6a was not rerun because shapes and tokenizer are unchanged.

### Kannada script drift (report only, found after the release)

One sample of the released model continued a Kannada prompt in Gujarati script, so a probe was planned and locked before running: 100 held-out Kannada Wikipedia prompts of 10 words, 120 new tokens, default sampling, the same prompts for every model. The continuation moved into another Indic script (always Devanagari, which is Hindi) in 9 of 100 for v2b (4.8% to 16.2%), 5 of 100 for v1 (2.2% to 11.2%) and 0 of 100 for the original (0 to 3.7%). v2b and v1 are not distinguishable on the same prompts (5 against 1 discordant, sign test p=0.22). Drift mostly starts at the first generated word: 7 of 100 v2b continuations and 4 of 100 v1 continuations begin with a Devanagari letter, none for the original. Characters broken in the middle of the text: 0 for the original, 6 for v1, 7 for v2b. A first whole-output repetition comparison was confounded by length (120 tokens give about 11 words for the original, 43 for v1 and 29 for v2b) and is not used. Bits per byte measures likelihood and cannot see this failure. The cause was not tested. A fix was attempted next (attempt 3, below).

### v3 attempt: script drift fix (passed, released)

The probe above, and a post hoc check of the probability mass on other-Indic-script tokens at Kannada positions (a lower bound, because bare byte tokens are in no set), showed that v2b put about 1.7 times as much mass on other-script tokens as v1 (0.0137 against 0.0079 on average), mostly Devanagari, mostly on tokens that start a word, and highest in the first positions of a continuation. Attempt 3 (v3) started from the v1 rows again with the v2b recipe and added one penalty on Kannada sequences: the log of the total probability on the 277 other-script tokens above a threshold of 1e-3, weight 1.0, skipping positions whose true next token is itself one of those tokens. The plan and the four pass conditions were locked in `SPEC.md` before training, the attempt is disclosed as attempt 3, and the threshold and weight were not tuned.

All four conditions were met. (1) On 200 fresh held-out Kannada prompts, v3 drifted into another script in 1 output (0.1% to 2.8%), against 15 for v2b (limit: at most 8 and at most half of v2b's count). (2) On 200 further held-out English documents, 0 outputs contained Kannada (95% upper bound 1.9%, limit 4). (3) Gate 4 rerun: Kannada Wikipedia and web ratios 0.734 and 0.815 (v2b 0.729 and 0.812, limit v2b plus 0.01), English 1.0001. (4) Gate 5 rerun: 75.8% against 72.2% for the original (+3.59 points; v2b 76.1%), 5.31x fewer tokens. v3 is the released model.

What is left: on the 100 earlier prompts v3 drifted in 4 (1.6% to 9.8%; v2b 9, v1 5, original 0), so over all 300 prompts it is 5 against 24 for v2b (a post hoc pooling). The mean other-script mass at Kannada positions fell from 0.0137 (v2b) to 0.0016, but the first ten positions of a continuation still carry about 0.01, and a greedy continuation of a two-word prompt was still in Gujarati script. Broken characters in the middle of the text appeared in 13 of 300 continuations (v2b 20 of 300, original 0 of 100). Cost versus v2b: +0.005 in the Kannada Wikipedia ratio, +0.003 in web and 0.28 points less on IndicXNLI (within test-set noise, no interval computed). The explanation that short openings are rare in the 1,024-token training chunks is a guess and was not tested. One training run and one seed. Gate 6a was not rerun because shapes and tokenizer are unchanged. Reference runs on the same fresh sets, done afterwards: on the 200 fresh Kannada prompts the original drifted in 0 (0% to 1.9%) and v1 in 6 (1.4% to 6.4%); on the 200 new English documents v2b put Kannada into 0 outputs (95% upper bound 1.9%). Pooled over all 300 Kannada prompts (post hoc): original 0, v1 11, v3 5, v2b 24.

## Limitations

- One training seed per model, so the confidence intervals cover test-set sampling only, not seed variance.
- IndicXNLI is machine-translated.
- The 5.31x token reduction on IndicXNLI is a small margin over the 5x threshold and depends on the fixed prompt template.
- Only the tokenizer and the new embeddings changed. The body was not trained, and continued training of the body was not run.
- A leakage check on English text found a small probability mass on the new Kannada tokens (measured on the stage 1 model). The figure is in `results/runs.jsonl` (record type `leakage_check`).
- Embedding rows 167,669 to 167,679 are padding and must be masked at inference.
- Gate 5 fine-tuning ran in fp16 on T4 GPUs; the earlier zero-shot and gate 4 evaluations ran in bf16 on a Mac.
- IndicXNLI label meaning (0, 1, 2) was assumed to be entailment, neutral, contradiction and not verified.
- Gate 6a is one run on one T4. Its record was recomputed from the run's per-prompt detail file because the screen output was lost (marked `recomputed_from_detail` in the log). The detail file is not in the repository and peak memory was not recorded on the T4.
- Gate 6a was measured with the stage 1 rows. The released model has the same architecture and tokenizer and was not remeasured.
- Greedy generations from both models fall into repetition loops, so generated text is not quality evidence. The quality claims rest on gates 4 and 5. Generation quality has not been rated by humans or a judge model.
- English leak: the stage 1 model sometimes switched into Kannada while continuing English text (30 of 200 fresh prompts, and 8 of 100 and 20 of 200 on earlier sets, against 0 for the original). The previous v2b had 0 of 200 on a fresh set at repetition penalty 1.0 and at 1.1, and the released v3 had 0 of 200 on another fresh set at 1.0 only (95% upper bound 1.9% each). The probe used English Wikipedia openings, 120 new tokens, one seed and one device; other prompt styles and other languages were not tested.
- Kannada free-running generation still drifts into another Indic script in a small share of prompts (1 of 200 fresh and 4 of 100 earlier prompts for the released v3, 0 of 300 for the original) and sometimes produces broken characters mid-text (13 of 300); see the drift and v3 sections. Bits per byte and the IndicXNLI result cannot see this.

## Repository

- `SPEC.md`: the locked specification, gate thresholds and every dated result note
- `results/runs.jsonl`: append-only log; every number in this README comes from it
- `results/`: per-example predictions for the benchmarks
- `artifacts/tokenizer_kn16k.json`: the extended tokenizer
- `src/`: scripts for corpus building, tokenizer extension, embedding warmup, gate 4 evaluation, export, leakage check, zero-shot benchmarks, the gate 5 fine-tune and bootstrap, the script drift probe and diagnostic, and the v2b and v3 trainers
- `demo_static/`: the token counter page published as a static Hugging Face Space
- `demo/`: a local Gradio app with the token counter and a generation tab (`python demo/app.py`)

Model weights are on Hugging Face (link at the top). Training data is not in the repository.

## Status

Gates 4, 5 and 6a are done. The English leak is fixed and most of the script drift is gone in the released model (v3, attempt 3), which is on Hugging Face. Open: free-running Kannada still drifts into another script on a small share of prompts (5 of 300 in a post hoc pooling) and shows broken characters mid-text (13 of 300), and the public demo shows token counts only: generation is not hosted, because Gradio hosting on free CPU now needs a paid Hugging Face plan, so it runs locally. Speculative decoding (6b) is optional and not started.
