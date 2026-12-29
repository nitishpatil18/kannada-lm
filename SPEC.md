# kannada-lm spec

question: can a compact open-weight llm be made cheaper and faster at kannada generation without hurting kannada or english quality?

## rules
- every number in a report comes from results/runs.jsonl
- pin model and tokenizer revisions (exact hf commit)
- normalize text with unicode nfc before any measurement
- measure on held-out text the tokenizer never trained on
- no resume claim without a logged result

## gates (thresholds locked 2026-12-18, before any data)
1. tokenizer audit: measure tokens per word, tokens per char, bytes per token for existing models
2. headroom probe: train standalone kannada bpe on train split, measure on held-out split. go only if it beats the best baseline by >= 15% tokens per word
3. tokenizer adaptation: extended tokenizer must beat the best baseline by >= 10% tokens per word
4. model adaptation: embedding warmup plus small continued pretraining, fp16 on t4, token budget set only after measured throughput
5. fine-tuning and evaluation: qlora, existing benchmarks plus ~200 verified samples, adapted vs untouched model on same data and hardware
6. inference: kv cache and speculative decoding, report latency and cost per 1k words including larger-vocab overhead

## if gate 2 fails
skip tokenizer expansion and redirect effort to evaluation and inference optimization

## log fields (results/runs.jsonl)
model, tokenizer_revision, dataset_version, hardware, precision, train_tokens, train_time_s, eval_before, eval_after, result

## decisions
- 2026-12-18 gate 2 PASS: standalone mark_aware 64k bpe gets 1.7638 tok/word vs threshold 2.3496 (best baseline sarvam-1 2.7642). caveats: wikipedia only, kannada-only vocab, so this is an upper bound

- 2026-12-18 domain check rule (locked before running): the wiki-trained mark_aware 64k probe must be <= 0.85 x best baseline tok/word on web held-out, else retrain on a wiki plus web mix

- 2026-12-18 gate 2 domain check PASS: wiki-trained mark_aware 64k gets 1.6422 tok/word on web vs threshold 2.1292 (best web baseline sarvam-1 2.5050)
- 2026-12-18 gate 3 definition (locked before building): extended tokenizer must be <= 0.90 x best baseline tok/word on BOTH held-out sets (wiki 2.4878, web 2.2545), and english docs with no combining marks must tokenize identically (100 percent)

- 2026-12-18 gate 3 PASS: continued bpe on qwen3 with mark-aware regex reaches wiki 2.323 and web 2.161 tok/word at 8000 new tokens (thresholds 2.4878 and 2.2545), 300/300 roundtrip, special token ids unchanged, english identical on docs without marks. 4000 new tokens fails, exact minimum between 4000 and 8000 not measured
- 2026-12-18 cost proxy (corrected in 0c678ed): at 16000 new tokens, qwen3-1.7b goes from 39.8 to 7.3 gflops per wiki word (5.4x) and qwen3-0.6b from 13.8 to 2.5 (5.4x). proxy only, real latency is measured at gate 6.
- 2026-12-18 cost proxy comparison: qwen3-1.7b+16k is about equal to gemma3-1b (7.3 vs 7.0) and about 1.8x below sarvam-1 (13.2). no cost claim against gemma3-1b. quality is not measured yet.
- 2026-12-18 decision, locked before any training: 16000 new tokens for the main run. 8000 is the fallback if embedding warmup fails. 32000 rejected, the tail merge occurs about 106 times against about 289 at 16k, and it saves only about 7% more.

- 2026-12-21 bits per byte baseline (5acd4ca): 30 docs x 1500 chars per set, same start token for both models, logits restricted to real vocab rows. original qwen3-1.7b: wiki 0.7173, web 0.7329. 16k mean-init model before any training: wiki 1.1619, web 1.2153, with 5.8x and 5.6x fewer tokens. caveat: qwen3 pretraining may include kannada wikipedia or web text, so the original baseline may be optimistic.
- 2026-12-21 gate 4 definition (locked before any training): adapted qwen3-1.7b+16k must reach bits per byte <= 1.05 x the original on BOTH kannada held-out sets (about 0.753 wiki, 0.770 web on the baseline sample) and <= 1.02 x the original on english held-out docs, all measured on identical text with the same script, at least 100 docs per set. hindi is reported only. both checkpoints are logged: after embedding warmup and after continued pretraining. thresholds are not changed after seeing results, a miss is reported as a miss.

- 2026-12-21 throughput benchmark (one tesla t4, fp16 frozen body, fp32 master new rows, grad scaler, qwen3-1.7b at 70d244cc): best is seq 1024, micro-batch 1, no gradient checkpointing, 1051 tok/s, 9.74 GB peak, 3.8M tokens per gpu-hour. with checkpointing 874 tok/s at micro-batch 1 and about 830 up to micro-batch 16. seq 2048 drops to about 615 tok/s and no-checkpointing ooms, so context stays 1024. random token ids, so this measures throughput and memory only. the loss scaler fell from 65536 to 2048 during the grid (a few skipped steps), the real run logs scale and skipped steps. two-gpu scaling not measured.
- 2026-12-21 gate 4 token budget (set from the measured throughput above, locked before training): embedding warmup is one pass over the train split, about 35M tokens (train words x measured tokens per word), about 9.4 t4-hours on one gpu, about 4.7 hours on two if data-parallel scaling is near ideal. the continued pretraining budget is set after the warmup result and a separate throughput measurement with the body trainable.
- 2026-12-21 gate 4 evaluation protocol (locked before training): intermediate checkpoints are scored on a validation slice cut from the train split and excluded from training. the kannada and english held-out sets are scored only for the two gate 4 checkpoints, after warmup and after continued pretraining.

- 2026-12-21 data (pack_data ebc2270, pack_english c6655db): kannada train array is 34,273 sequences of 1024 (35,095,743 tokens, array sha c3bd34556e9e7025), validation slice is 314 docs cut as every 100th train doc. english is wikimedia/wikipedia 20231101.en at revision b04c8d1ceb2f5cd4588862100d08de323dccfbaa: train array 11,771 sequences (sha 3c539f32961d7481), validation 109 docs, held-out 300 docs chosen by md5(id) mod 10 (disjoint from train). english token ids are identical under the 16k and original tokenizers on 288 of 288 checked docs.
- 2026-12-21 gate 4 warmup mix (locked before training): all 34,273 kannada sequences plus the first 3,808 sequences of the english array (already shuffled), so 10.0 percent english, 38,081 sequences, 38.99M tokens, one pass. about 10.3 t4-hours on one gpu at the measured 1051 tok/s, about 5.2 hours on two if scaling is near ideal. this replaces the 35M estimate above. limitations: english is wikipedia only, 338 of the 16000 new tokens (2.1 percent) occur under 100 times in the kannada train data and 3 never occur.

### gate 4 warmup learning rate (locked before the full run)
- pilots: 3 learning rates, 50 steps each, sched-steps 50, global batch 32, 2x t4, same seeded data order. scored on the validation slice (40 kn docs, 20 en docs), not on held-out data. original model on that slice: kn 0.7571 bpb, en 0.8527 bpb.
- kn ratio at step 50 (start 1.595): lr 3e-4 1.323, lr 1e-3 1.225, lr 3e-3 1.173. en ratio stayed at 1.0001 or less in all three. skipped steps: 0, 0, 2.
- grid change: the planned 1e-4 pilot was replaced by 3e-3, because the trend across 3e-4 and 1e-3 was already monotone and 1e-4 would only have confirmed it.
- decision: full warmup run uses lr 3e-3 (1190 steps, 40 step linear warmup, cosine to 10% of peak).
- fallback rule: restart at lr 1e-3 if skipped steps pass 20, or if the kn validation ratio rises across two consecutive evals (every 100 steps).
- limitations: one seed per rate, a 50 step horizon favors high rates, and a 4% gap between 1e-3 and 3e-3 may be partly noise. gate 4 thresholds are unchanged.

### gate 4 warmup run result (validation slice only, not the gate)
- full embedding warmup finished: lr 3e-3, 1190 steps, 38.99M tokens, 360 min on 2x t4 (median 1814 tok/s, slower than the 2058 of the pilots), 2 skipped steps, both before step 50. the fallback rule did not trigger.
- on the validation slice the kn bpb ratio fell from 1.595 to 0.722 (0.5469 vs 0.7571 for the original) and the en ratio ended at 1.002 (0.8547 vs 0.8527). the kn ratio was still falling slowly: 0.745 at step 900, 0.722 at step 1190.
- this is the after-warmup checkpoint of gate 4. rows saved and verified (16000 x 2048 fp32, finite, sha256_16 6ebf2f634bebf762 matches the training log). mean row norm 2.209.
- the validation slice is cut from our own train split and is mostly wikipedia, and part of the kn gain is domain fit. gate 4 is decided only by the held-out evaluation (kn wiki, kn web, en, at least 100 docs each). nothing here changes the thresholds.

### gate 4 result (held-out): pass at the after-warmup checkpoint
- script src/eval_gate4.py (commit 78e560f), 100 docs per set, first 1500 chars of each doc, original scored in the same run, bf16 on mps, rows sha256_16 6ebf2f634bebf762, bootstrap over docs (2000 resamples).
- kn wiki: 0.5395 vs 0.7463 bpb, ratio 0.7229 (95% ci 0.7131 to 0.7322), gate 1.05, pass.
- kn web: 0.6147 vs 0.7625 bpb, ratio 0.8062 (95% ci 0.7950 to 0.8172), gate 1.05, pass.
- en: 0.8531 vs 0.8516 bpb, ratio 1.0018 (95% ci 1.0015 to 1.0020), gate 1.02, pass.
- tokens for the same text: 5.59x fewer on wiki, 5.56x fewer on web, english unchanged.
- caveats: held out only from our own training and qwen3 may have seen this text in pretraining; both kn sets are formal written text and part of the gain is domain fit; english is wikipedia only; measured in bf16 on a mac while training used fp16; hindi not yet measured.
- continued pretraining of the body (second checkpoint of the gate 4 definition) has not been run. whether to run it is decided separately. thresholds were not changed.

### gate 5 definition (locked before any benchmark run)
- question: after the same fine-tuning, does the adapted model stay as accurate as the original on a kannada task while using far fewer tokens.
- data (revisions pinned in results/runs.jsonl, record gate5_data): indicxnli kn forward (train file 232 MB, dev 2490, test 5010), belebele kan_Knda (900), indiccopa kn (500), indicsentiment kn test (1000 rows, 2 without a label, so 998 used), kannada-arc-c-2.5k (2523 rows, choices stored as text, used only if parsing is verified).
- gated test (fine-tuned): both models get the same qlora recipe (same lora config, same training examples in the same order, same number of optimizer steps, same seed) on a fixed random subset of indicxnli kn forward train. the subset size is set after a measured throughput run and is identical for both models. hyperparameters are chosen on forward/dev only. forward/test (5010) is scored once per final model.
- gate 5 passes if the adapted test accuracy is at least the original test accuracy minus 2.0 points, and the mean tokens per test example is at least 5x lower with the adapted tokenizer. the 95% paired bootstrap interval of the accuracy difference is reported but is not part of the decision.
- report-only tests: belebele, indiccopa, indicsentiment and (if parsed) kannada-arc, zero-shot or few-shot, with answer choices scored by log-likelihood normalized by bytes so the two tokenizers stay comparable. accuracy with a 95% bootstrap interval and the chance level are reported. no claim of improvement unless the interval of the difference excludes zero. if both models are within the interval of chance, we say so.
- known limitations before running: one training seed per model unless time allows more; indicxnli is machine translated with known quality issues; belebele and arc may be at chance for a 1.7b model.
- these thresholds are not changed after seeing results.

## gate 5 zero-shot report-only results (2026-12-22)

all numbers are in results/runs.jsonl (gate5_zeroshot, gate5_zeroshot_bias). bf16 on mac, one prompt format per task, 95% bootstrap CIs over examples.

- belebele kn (n=900, chance 0.25): original 0.388, adapted 0.373, diff -0.014 (CI -0.052 to +0.022), 5.86x fewer tokens. no detectable difference.
- indiccopa kn (n=500, chance 0.50): original 0.486, adapted 0.516, diff +0.030 (CI -0.016 to +0.078), 5.97x fewer tokens. both at chance, uninformative at this model size.
- indicsentiment kn (n=998, chance 0.50): original 0.735, adapted 0.843, diff +0.107 (CI +0.073 to +0.139), 5.62x fewer tokens.
- sentiment label-bias check: the original predicts positive 58.3% of the time (true rate 50.7%) with negative recall 0.654. the adapted model predicts positive 50.8% with negative recall 0.839, and positive recall also rose (0.814 to 0.846). so the gain is not only a shift in label bias, but only hard predictions were stored, so bias and discrimination are not fully separated.

limits: zero-shot accuracy for a 1.7B model is near chance on two of three tasks; sentiment labels are scored as english words; no claim of general quality improvement is made from these. the gate 5 IndicXNLI fine-tune is the decision test.

## gate 5 fine-tune recipe amendment (2026-12-22, before any fine-tune run)

- plain LoRA replaces QLoRA. base weights frozen in fp16, LoRA parameters in fp32 (T4 has no bf16), same recipe for both models. reason: the 1.7B model is 3.4 GB in fp16, so 4-bit quantization saves nothing on a 15 GB T4 and only adds dequantization cost and failure modes. no threshold changes.
- prompt (fixed): "Premise: {premise}\nHypothesis: {hypothesis}\nAnswer:". answer words for labels 0, 1, 2 are " yes", " maybe", " no" (single tokens in both tokenizers). the label meaning of 0, 1, 2 is not verified; the mapping is arbitrary and identical for both models.
- training loss: next-token cross-entropy on the answer word only. prediction: argmax over the three answer-word logits at the last prompt position. both models use the same rule.
- training rows: a seeded random subset of forward/train drawn only from rows whose original-tokenizer prompt is at most 512 tokens (so no model sees a truncated example), same rows in the same order for both models. max length 640, so no test example is truncated for either model (longest test prompt is 594 original tokens). subset size is set after a throughput measurement and is identical for both.
- token condition, deterministic data check (record gate5_xnli_prep): mean prompt tokens on forward/test are 237.9 original and 44.8 adapted, 5.31x fewer, which clears the 5x condition with a small margin that depends on this fixed template. the accuracy condition (within 2.0 points) is decided by the fine-tune.
- leakage: no exact (premise, hypothesis) pair from train appears in dev or test. 24 of 5010 test premises and 18 of 2490 dev premises also appear among train premises. reported as a limitation, not removed.

## gate 5 fine-tune plan (2026-12-22, locked after the throughput run, before any dev sweep)

- throughput run (record gate5_xnli_throughput): original 2.62 examples/s (615 tokens/s, peak 5.2 GB), adapted 14.44 examples/s (641 tokens/s, peak 4.1 GB). tokens per second are about equal, so the adapted model trains faster per example only because each example has about 5.3x fewer tokens.
- lr sweep: lr in {1e-4, 2e-4, 4e-4}, first 4000 rows of the fixed sampling sequence, both models, scored on all of forward/dev (2490). all other settings as in the recipe. the lr is the one with the highest mean of the two models' dev accuracies; ties go to the lower lr. forward/test is not scored in the sweep.
- final run: 20000 rows (625 steps at global batch 32), the first 20000 rows of the same sequence, one run per model at the chosen lr, forward/test scored once per model.
- one training seed per model. reported as a limitation.

## gate 5 kannada-arc report-only result (2026-12-22)

record gate5_arc in results/runs.jsonl. n=2514 after dropping 9 rows (answer not among the choices, or missing stem or choice text). chance 0.25. original 0.312 (95% CI 0.293 to 0.330), adapted 0.334 (0.315 to 0.352), diff +0.022 (CI +0.002 to +0.043), 5.07x fewer tokens. the lower edge of the difference CI is barely above zero, the data is a noisy machine translation, and four report-only benchmarks were looked at with no multiple-comparison correction, so this is reported as no clear difference with a possible small gain, not as an improvement.

## gate 5 lr sweep result and choice (2026-12-22)

record gate5_xnli_sweep. dev accuracy (all 2490 rows) after 4000 training rows: original 0.685 / 0.693 / 0.694 and adapted 0.723 / 0.732 / 0.732 at lr 1e-4 / 2e-4 / 4e-4. mean of the two models: 0.7042 / 0.7122 / 0.7131. by the locked rule the final lr is 4e-4 (the margin over 2e-4 is 4 examples of the original model, so the choice is close to a tie). no step was skipped in any run. these are dev numbers used only to choose the lr; the gate is decided on forward/test.

## gate 5 result (2026-12-22): PASS

record gate5_xnli_final. same lora recipe for both models (lr 4e-4 chosen on dev, 20000 rows, 625 steps, global batch 32, one seed), forward/test scored once per model.

- forward/test accuracy: original 0.7224, adapted 0.7629 (adapted +4.05 points). accuracy condition (adapted at least original minus 2.0 points): met.
- mean prompt tokens per test example: original 237.9, adapted 44.8, 5.31x fewer. token condition (at least 5x): met, with a margin that depends on the fixed prompt template.
- dev accuracy (used for the lr choice only): original 0.7337, adapted 0.7747.
- fine-tune cost on the same kind of T4: 7918 s for the original and 1441 s for the adapted model (5.5x faster per run); test scoring 361 s against 72 s. tokens per second were about equal (598 against 616), so the saving comes from shorter sequences.
- the 95% paired bootstrap CI of the accuracy difference is reported but is not part of the decision (from per-example predictions, added separately).

limits: one training seed per model; IndicXNLI is machine translated; the token margin over 5x is small and tied to this template; fp16 on T4 for training and test scoring while earlier gates used bf16 on a mac; the lr was chosen by a near-tie (4 dev examples). continued pretraining of the body (the second gate 4 checkpoint) was not run and was not needed for gates 4 or 5.

## gate 5 bootstrap CI (2026-12-23)

reported only, not part of the gate 5 decision. forward/test n=5010, paired bootstrap, 2000 resamples, seed 20261222, script src/bootstrap_gate5.py, record gate5_xnli_bootstrap in results/runs.jsonl.

- accuracy: original 0.7224 (95% CI 0.7096 to 0.7345), adapted 0.7629 (0.7513 to 0.7749)
- difference: +4.05 points, 95% CI +2.91 to +5.17 resampling examples
- the test file comes as consecutive triples that each hold all three labels once, which matches one premise with three hypotheses (all 1670 triples checked; premise text not re-checked). resampling whole triples gives +2.93 to +5.13
- adapted right and original wrong on 527 examples, the reverse on 324
- token reduction 5.3117x, 95% CI 5.27 to 5.35 resampling triples
- the interval covers test-set sampling only. each model is one training seed, so seed variance is not in it
- per-example predictions: results/gate5_xnli_final_orig_perexample.json and results/gate5_xnli_final_adapted_perexample.json

## gate 6a plan: measured inference cost (locked 2026-12-23, before any run)

question: does the 5.5x token reduction become a real latency and memory reduction at inference?

setup:
- models: original Qwen3-1.7B at the pinned revision, and the adapted model (data/kannada_qwen3_1.7b_warmup). same code path for both: transformers generate with kv cache, greedy, batch size 1
- gated hardware: kaggle T4, fp16. mac (bf16) is reported only
- prompts: held-out kannada wikipedia articles, same held-out split as gate 4. 50 prompts of 30 words for decoding, 20 prompts of 200 words for time to first token
- decode: 256 new tokens per prompt, 3 warmup runs discarded. seconds per generated token is measured excluding the first token. tokens per word is measured on the generated text (whitespace words). latency per 1000 words = seconds per token x tokens per word x 1000. median over prompts
- time to first token: 200-word prompt, prefill plus first token, median
- kv cache per 1000 words: computed from the model config and the measured tokens per word of held-out text

pass condition, all three on the T4:
1. decode latency per 1000 words at least 4.0x lower for the adapted model
2. time to first token for a 200-word prompt at least 4.0x lower
3. kv cache per 1000 words at least 4.0x smaller

not gated, reported: mac numbers, peak memory, weight size, generated text samples, repetition. a miss is reported as a miss.

why 4.0x: the token reduction is about 5.5x, but per-step overhead does not shrink and the larger vocabulary adds a little cost per token, so the real gain should sit below 5.5x.

## gate 6a mac result (report only, 2026-12-23)

apple silicon, mps, bf16, same code path for both models, 50 decode prompts, 20 time-to-first-token prompts, 256 new tokens. not the gated hardware: the gate is decided on the kaggle T4 run, which is still to do.

- decode latency per 1000 words: 313.2 s original, 65.3 s adapted, 4.80x lower
- time to first token, 200-word prompt: 1.009 s vs 0.205 s, 4.91x lower
- kv cache per 1000 words: 1328.6 MB vs 227.1 MB, 5.85x smaller
- decode seconds per token: 29.5 ms vs 30.9 ms. the adapted model is 4.7% slower per token, so the gain comes from needing fewer tokens
- tokens per word on generated text: 10.63 vs 2.12. on the 200-word prompts: 11.58 vs 1.98
- weights: 3.441 GB vs 3.506 GB (+1.9%)
- record gate6a_infer in results/runs.jsonl. per-prompt timings and text samples in results/gate6a_infer_mps_bf16_detail.json

## gate 6a result: PASS (kaggle T4, fp16, 2026-12-23)

gated run on a tesla T4, fp16, transformers generate with kv cache, greedy, batch size 1, same code path for both models, 50 decode prompts, 20 time-to-first-token prompts, 256 new tokens. thresholds were locked at 4.0x before any run.

- decode latency per 1000 words: 530.8 s original, 100.2 s adapted, 5.30x lower (pass)
- time to first token, 200-word prompt: 1.322 s vs 0.135 s, 9.78x lower (pass)
- kv cache per 1000 words: 1328.6 MB vs 227.1 MB, 5.85x smaller (pass)
- decode seconds per token: 50.1 ms vs 49.8 ms, equal within 1%. the gain comes from needing fewer tokens
- tokens per word on generated text: 10.59 vs 2.01. on the 200-word prompts: 11.58 vs 1.98
- the first-token gain is larger than the token ratio because prefill attention cost grows faster than linearly with prompt length

caveats:
- the screen output of the run was lost, so the logged record was recomputed from the run's per-prompt detail file with the same formulas. the same formulas reproduce the mac record exactly (latency ratio 4.796997826330285). the record is marked recomputed_from_detail. peak memory and weight size were not recorded for the T4 run
- the T4 detail file was not saved to the repo
- one run on one T4, no repeat runs
- greedy generations of both models fall into repetition loops, so the generated-text token ratio (5.27x) is measured on loops. the prompt-text ratio (5.85x) is not affected. generation quality is not claimed here. the quality claims rest on gates 4 and 5

## english code-switching probe (report only, locked 2026-12-23, before the run)

question: does the adapted model switch into Kannada when it continues English text?

why: an exploratory check on 2026-12-23 used 6 hand-written English prompts, one seed. the original model produced Kannada characters in 0 of 6 outputs at repetition penalty 1.0 and 1.1. the adapted model did in 1 of 6 at penalty 1.0 and 3 of 6 at 1.1. this is only a signal. gate 4 measures likelihood on English text, not sampled text, so it cannot see this.

design:
- prompts: 100 documents from data/pack/en_heldout_docs.jsonl, ordered by md5 of the text, first 30 words of each as the prompt
- both models, transformers generate with a kv cache, sampling with the default generation settings (temperature 0.6, top_k 20, top_p 0.95), 120 new tokens, batch size 1, the random seed reset to 0 before every generation
- two settings per model: repetition penalty 1.0 and 1.1
- device: the Mac (mps, bf16), one device, one seed
- the adapted model is loaded from data/kannada_qwen3_1.7b_warmup, whose generation config suppresses the 11 padding rows
- metric: the share of outputs with at least one Kannada character (U+0C80 to U+0CFF) in the generated text, with a Wilson 95% interval, and the mean number of Kannada characters per output
- report only, no pass or fail threshold. the result goes into the README limitations whatever it is
- this does not test other languages, longer generations or other prompt styles

## english code-switching probe result (report only, 2026-12-23)

mac, mps, bf16, plan as locked above. 100 held-out english document openings, 120 new tokens, default sampling, seed reset to 0 before every generation. the adapted model is the release folder (model.safetensors sha256_16 73e3051b2d0cffa8).

- original, penalty 1.0: 0 of 100 outputs contain Kannada characters (95% interval 0 to 3.7%)
- original, penalty 1.1: 0 of 100 (0 to 3.7%)
- adapted, penalty 1.0: 8 of 100 (95% interval 4.1% to 15.0%). mean 4.2 Kannada characters per output, max 300
- adapted, penalty 1.1: 20 of 100 (13.3% to 28.9%). mean 1.8 characters per output, max 23
- paired: every leaking output is adapted-only. no prompt leaked in the original and not in the adapted model

reading it:
- the adapted model sometimes drops a Kannada word, or in one case a long stretch, into English text. the original never did on these prompts. the repetition penalty makes it about 2.5x more frequent. the demo must not use a repetition penalty
- gate 4 measures likelihood on English text and passed (ratio 1.002), so it could not see this. the english claim in the README must say "likelihood unchanged", not "english unaffected"
- consistent with the earlier leakage check (mean probability mass on new tokens at english positions 0.4%), which compounds over a 120 token generation. this is an explanation that fits, not a test of the cause
- the embedding warmup already had about 10% english sequences, so more of the same english replay is not guaranteed to fix it

limits: one device, one seed, english Wikipedia openings only, 120 tokens. this says nothing about other prompt styles, longer outputs or how often a user would notice.

## v2 english leak fix (plan locked 2026-12-23, before any training)

problem: the v1 adapted model (rows sha256_16 6ebf2f634bebf762) put Kannada characters into 8 of 100 sampled english outputs. the original did so in 0 of 100.

change: a short second embedding stage on top of the v1 rows. only the 16,000 new rows train, the body stays frozen, same fp16 pipeline and same 2x T4 setup as stage 1.
- start: the v1 rows, fresh optimizer state
- data: every batch of 32 sequences has 16 Kannada replay sequences (random, from the same Kannada training array as stage 1) and 16 english sequences taken in order from en_train_1024.npy starting at index 3808. stage 1 used indices 0 to 3807 only, so these are unseen. 4,800 of the 7,963 unused english sequences are used
- schedule: 300 steps, global batch 32, peak learning rate 3e-4 (one tenth of stage 1), same warmup and cosine shape, one run, one seed, no sweep
- a failed run is reported as a miss. a second attempt would get its own locked plan and be disclosed as attempt 2

leak evaluation set: the held-out english documents ranked 101 to 300 by md5 of the text (the first 100 were used in the v1 probe and in this decision, so they do not judge v2). generation settings as in the probe: default sampling, 120 new tokens, seed reset to 0 before each generation, Mac, bf16. models: original, v1 and v2 at repetition penalty 1.0, and v2 at 1.1 (reported, not gated).

v2 passes only if all three hold:
1. leak: at most 4 of 200 v2 outputs (2.0%) contain Kannada characters at penalty 1.0
2. gate 4 rerun on the v2 rows, same thresholds as before: bits per byte ratio at most 1.05 on Kannada wiki and web, at most 1.02 on english
3. gate 5 rerun with the same recipe and settings: v2 test accuracy at least the original's minus 2.0 points, and at least 5x fewer tokens per example

if v2 passes, it is the released model and the v1 limitation is replaced by the v2 numbers. if it misses, v1 stays the released model, the miss is reported in the README, and the leak limitation stays.

not rerun: gate 6a. the architecture and tokenizer are unchanged and per-token speed does not depend on the row values. the 6a numbers are v1 numbers and the README will say so if v2 is released.

## v2 english leak fix result: MISS (2026-12-23)

training: 300 steps in 80.4 minutes on 2x T4, no skipped steps, rows sha256_16 3816b993e41a5137 (record leakfix_run). on the small validation subsets used during training (40 Kannada and 20 english documents): Kannada bits per byte ratio 0.7223 to 0.7179, english 1.0024 to 1.0015, mean probability mass on new tokens at english positions 0.00467 to 0.00308, english positions with more than half the mass on new tokens 6 to 4. these are training-time checks, not gate results.

leak evaluation as locked: the 200 held-out english documents ranked 101 to 300 by md5, 120 new tokens, default sampling, seed 0, Mac, bf16.
- original, penalty 1.0: 0 of 200 (95% interval 0 to 1.9%)
- v1, penalty 1.0: 20 of 200 = 10.0% (6.6% to 14.9%), mean 3.96 Kannada characters per output, max 552
- v2, penalty 1.0: 12 of 200 = 6.0% (3.5% to 10.2%), mean 0.66 characters, max 48
- v2, penalty 1.1: 18 of 200 = 9.0% (5.8% to 13.8%), mean 1.16 characters (reported, not gated)

paired v1 against v2 on the same prompts: both leak 12, v1 only 8, v2 only 0, neither 180. exact two-sided sign test p = 0.008. outputs with 20 or more Kannada characters: v1 4, v2 1.

verdict: condition 1 needed at most 4 of 200 (2.0%). v2 had 12. v2 fails. conditions 2 and 3 (gate 4 and gate 5 reruns) were not run, since the plan requires all three. as locked, v1 stays the released model and the leak limitation stays in the README. the v2 weights exist locally (data/kannada_qwen3_1.7b_leakfix_v2, model sha256_16 d7ddb532e2c458dd) and are not released.

reading it:
- the second stage helps: every v2 leak was also a v1 leak, a third of the leaks went away and the long switches mostly went away. it does not get close to the limit
- more english likelihood training alone does not remove the leak. a leak is a plausible continuation for the model, so the training signal on english text stays weak where it matters. this is an interpretation, not a tested cause
- untested ideas for a next attempt: an explicit penalty on probability mass on new tokens at english positions, or a script-aware decoding option for english-only use
- all 300 held-out english documents are now used (1 to 100 in the probe and for this decision, 101 to 300 here), so another attempt needs new english documents for judging

## attempt 2 of the english leak fix: v2b (plan locked 2026-12-23, before any training)

background: attempt 1 (v2, more english replay with plain cross-entropy) missed the 2% limit with 6.0%. the gradient of cross-entropy on a wrong token's logit equals that token's probability, so it is almost zero at the english positions where the new-token probability is small but not negligible. the training log flattened at a mean new-token mass of 0.003. this explains the plateau, it was not tested directly.

change: add a loss term at english positions that does not vanish with the probability.
- at every position of an english sequence, p_new is the total probability on the 16,000 new tokens (softmax over all 167,669 real rows). penalty per position = max(0, log p_new - log 1e-4). the english sequence loss = mean cross-entropy + 1.0 x mean penalty. kannada sequences use cross-entropy only
- start: the v1 rows (not v2), fresh optimizer state
- data, schedule and setup as attempt 1: 300 steps, global batch 32 (16 kannada replay + 16 english from index 3808 on), peak learning rate 3e-4, same cosine shape, 2x T4 fp16, one run, no sweep
- a miss is reported as a miss. a third attempt would need its own locked plan

leak evaluation set: 200 english documents from the same held-out stream (wikimedia/wikipedia 20231101.en at revision b04c8d1ceb2f5cd4588862100d08de323dccfbaa, held-out = md5 of the doc id divisible by 10, at least 200 characters after NFC normalisation) that come after the first 300 held-out documents. they are not in any training stage, the first probe or the attempt 1 evaluation. same generation settings as before: first 30 words as the prompt, default sampling, 120 new tokens, seed reset to 0 before each generation, Mac, bf16, ordered by md5 of the text.
models: v2b, v1, v2 and the original at repetition penalty 1.0, and v2b at 1.1 (reported, not gated).

v2b passes only if all three hold:
1. at most 4 of 200 v2b outputs (2.0%) contain Kannada characters at penalty 1.0
2. gate 4 rerun on the v2b rows with the same thresholds: bits per byte ratio at most 1.05 on Kannada wiki and web, at most 1.02 on english
3. gate 5 rerun with the same recipe: v2b test accuracy at least the original's minus 2.0 points and at least 5x fewer tokens per example

if v2b passes it becomes the released model. if it misses, v1 stays the released model and the attempt is reported in the README next to attempt 1.
not rerun: gate 6a, for the same reason as before (architecture and tokenizer unchanged).

## attempt 2 (v2b) result, conditions 1 and 2 (2026-12-23)

condition 3 (gate 5 rerun) is still running at the time of writing, so there is no final verdict yet. v1 stays the release until all three conditions are met.

training (record leakfix2_run, tag leakfix_v2b): 300 steps, 100.1 min on 2x T4, no skipped steps, new rows sha256_16 00042510af2662a1, model file sha256_16 49fd929a2f721dec. the penalty value fell from 1.10 at step 10 to about 0.06 and stayed there. small validation subsets at the end: new-token mass on english 0.00467 to 0.00040, positions with mass over half 6 to 0, english bpb ratio 1.0001, kannada bpb ratio 0.7285.

condition 1 (sampled english on the fresh 200 held-out docs, penalty 1.0, limit 4 of 200): PASS. records english_leak_eval, labels original_fresh, v1_fresh, v2_fresh, v2b_fresh, same 200 prompts, same settings, seed 0 before each generation.
- original 0 of 200 (0 to 1.9%)
- v1 30 of 200 = 15.0% (10.7% to 20.6%), mean 1.57 kannada characters, max 48
- v2 (attempt 1) 17 of 200 = 8.5% (5.4% to 13.2%), mean 2.02, max 248
- v2b 0 of 200 (0 to 1.9%), mean 0, max 0

condition 2 (gate 4 rerun, label after_leakfix_v2b, same thresholds): PASS. kannada wiki ratio 0.7292 (v1 0.7229), kannada web 0.8116 (v1 0.8062), english 1.0001 (v1 1.0018). token reduction 5.59x on wiki and 5.56x on web. the kannada cost of the second stage is about 0.005 to 0.006 in ratio, english is unchanged or slightly better.

limits of this result: one training run and one seed; 0 of 200 bounds the leak rate at about 1.9% at 95% confidence, it does not show zero; the eval is greedy-free sampling with one seed on 120 new tokens, english wikipedia prompts only; the training english data comes from the same wikipedia stream as the eval prompts, but the eval documents were never in any training stage. the outcome is consistent with the earlier reading that the cross-entropy gradient vanishes at low-probability leaking positions, but this was not a controlled test of that cause. the repetition penalty 1.1 result for v2b is report-only and has not been run yet.

## attempt 2 (v2b) verdict (2026-12-26): PASS, v2b becomes the release model

all three locked conditions are met (this is attempt 2 of the english leak fix; attempt 1, v2, missed condition 1 and is reported above).

1. sampled english on the fresh 200 held-out docs, penalty 1.0: v2b 0 of 200 (limit 4 of 200). v1 had 30 of 200 on the same docs.
2. gate 4 rerun: kannada wiki 0.7292, kannada web 0.8116, english 1.0001 (limits 1.05, 1.05, 1.02).
3. gate 5 rerun (record gate5_xnli_rerun_v2b, same lora recipe, same seed, forward/test scored once): accuracy 0.7611 against the original 0.7224 (+3.87 points; v1 was 0.7629, so v2b is 0.18 points lower), mean tokens per example 44.8 against 237.9, 5.31x fewer. no step skipped. dev accuracy 0.7687 (v1 0.7747).

report-only: v2b at repetition penalty 1.1 on the same docs, 0 of 200.

decision: the released model is v2b (rows sha256_16 00042510af2662a1, model file sha256_16 49fd929a2f721dec). v1 (rows 6ebf2f634bebf762) stays in the log as the stage 1 result.

gate 6a was not rerun, as planned: the architecture, tokenizer and tensor shapes are identical to v1, so weights size, kv cache per token and prompt token counts are the same, and per-token decode time depends on shapes and not on the values in the rows. the gate 6a numbers were measured with the v1 rows and are reported as such.

limits: one training run and one seed for v2b; one seed for the gate 5 fine-tune; the paired bootstrap interval of the v2b accuracy difference was not computed; the leak rate bound is 1.9% at 95% confidence on 200 english wikipedia prompts and does not cover other prompt styles or other languages; generation quality in kannada is not claimed.

## kannada script drift probe, plan (2026-12-26, report only, locked before running)

trigger: one 30-token sample of the released v2b model continued the prompt "ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ" in gujarati script. no gate covers this, so it is measured and reported, with no pass limit.

- prompts: the first 10 words of kannada wikipedia held-out documents (data/kn_wiki_heldout.jsonl, the same file gate 4 uses), documents with at least 10 words, ordered by md5 of the text, ranks 1 to 100.
- models: the original Qwen/Qwen3-1.7B at the pinned revision, v1 (data/kannada_qwen3_1.7b_warmup) and v2b (data/kannada_qwen3_1.7b_leakfix_v2b).
- generation: 120 new tokens, default sampling (temperature 0.6, top_k 20, top_p 0.95), repetition penalty 1.0, torch seed 0 before each generation, mac mps bf16. only the generated continuation is scored, not the prompt.
- metrics per model: (a) share of outputs with at least 10 characters of another indic script (devanagari, bengali, gurmukhi, gujarati, oriya, tamil, telugu, malayalam, sinhala); (b) share of outputs with at least one replacement character (U+FFFD); (c) mean share of kannada characters among all script letters in the continuation. wilson 95% intervals for (a) and (b).
- result is reported whatever it is. if v2b drifts more than v1 this is reported as a side effect of the second stage. the model card limitations are updated with the measured numbers.

## kannada script drift probe, result (2026-12-26, report only)

records kannada_drift_probe (labels original, v1, v2b), per-prompt files results/kannada_drift_<label>.json, script src/kn_drift_probe.py. 100 held-out kannada wikipedia prompts of 10 words, 120 new tokens, default sampling, repetition penalty 1.0, seed 0 before each generation, mac mps bf16, same prompts for all three models. plan locked before running (see above).

| | other indic script in 10+ characters | continuations with U+FFFD | mean kannada share of letters |
|---|---|---|---|
| original | 0 of 100 (0 to 3.7%) | 45 | 99.9% |
| v1 | 5 of 100 (2.2% to 11.2%) | 17 | 92.4% |
| v2b (released) | 9 of 100 (4.8% to 16.2%) | 26 | 85.4% |

post-hoc analysis of the same per-prompt files (not part of the locked plan):
- paired on the same prompts, drift in v2b only 5, in v1 only 1, in both 4, exact two-sided sign test p=0.219. v2b and v1 cannot be distinguished. no prompt that drifts in the original exists (0 of 100).
- all other-script characters are devanagari (v1 482, v2b 867 characters). no gujarati in these 100 continuations; the single gujarati continuation seen earlier was an outlier.
- continuations whose first script letter is devanagari: v1 4 of 100, v2b 7 of 100, original 0.
- the raw U+FFFD counts are confounded by the 120 token limit cutting a character at the end, which the original (about 11 tokens per word) suffers most. counting only U+FFFD that is not the final character: original 0, v1 6, v2b 7 of 100. this one is a real defect of the adapted models.
- words per 120 tokens: original 11.0, v1 43.0, v2b 29.0 on average. an earlier whole-output unique-word comparison (0.88 against 0.51 and 0.60) was confounded by this length difference and is not used. at equal length the unique-word share in the first 8 words (no-drift outputs) is original 0.914, v1 0.874, v2b 0.840, and in the first 12 words 0.814 (n=34), 0.772, 0.745. the small gap is not tested.

reading and limits: free-running kannada from the adapted models drifts into hindi script and sometimes produces invalid byte sequences, which the original does not, even though bits per byte is better for the adapted models. this is a weakness that the likelihood gates cannot see. one seed, 100 prompts from one source, 10 word prompts; the cause is not tested. nothing in this section changes a gate result. the model card limitations are updated with these numbers.


## Attempt 3 (v3): Kannada script drift fix, plan locked before training

Disclosed as attempt 3 of the post-stage-1 fixes (attempt 1 = v2, attempt 2 = v2b). The released model stays v2b unless every condition below is met.

Motivation (measured, see the drift probe and the post-hoc script mass diagnostic): v2b continues 9 of 100 held-out Kannada prompts in another indic script (v1 5, original 0), and it puts about 1.7x v1's probability mass on other-indic tokens at Kannada positions (0.0137 vs 0.0079), mostly Devanagari, concentrated at word starts and early positions. The cause is not tested.

Recipe (one change from v2b): stage 2 starts from the v1 rows (sha256_16 6ebf2f634bebf762), 300 steps, lr 3e-4, batch 16 Kannada + 16 English, same data order, same seed, same English penalty (weight 1.0, floor 1e-4 on total new-token mass) as v2b. Added term: on the Kannada sequences, per position, max(0, log p_other - log 1e-3), averaged over positions, weight 1.0, where p_other is the total probability on the tokens of the 9 non-Kannada indic scripts in artifacts/script_token_sets.json (sha256_16 6d5fd735838d4429), computed over the real vocabulary rows. Positions whose true next token is itself in the other-script sets are excluded from this term. Floor 1e-3 and weight 1.0 are fixed here, no sweep. Model name: driftfix_v3, folder data/kannada_qwen3_1.7b_driftfix_v3. Only the 16,000 new rows train, the body stays frozen.

Known limits of the idea: the sets only cover classifiable tokens (bare byte tokens are in no set), the old rows are frozen so the penalty can only act by raising new Kannada token logits, and it pulls against the English penalty through the same 16,000 rows.

Conditions, all required for v3 to replace v2b:
1. Drift probe on 200 FRESH held-out Kannada prompts (ranks 101 to 300 of the md5-sorted eligible list, indices 100 to 299, same settings as the earlier probe: 10 word prompt, 120 new tokens, temp 0.6, top_k 20, top_p 0.95, repetition penalty 1.0, seed 0 before each generation). v3 must have at most 8 of 200 continuations with 10 or more characters in another indic script, AND at most half of the count v2b has on the same 200 prompts. original, v1 and v2b are rerun on the same 200 prompts and reported.
2. English leak on 200 NEW held-out English docs (docs 501 to 700 of the pinned held-out order, after the 300 training-time and 200 fresh docs already used), sampled continuations, penalty 1.0, at most 4 of 200 (same rule as before). v2b on the same docs is reported.
3. Gate 4 rerun: each of the three bits per byte ratios (kannada wiki, kannada web, english) at most 0.01 above v2b (0.7292, 0.8116, 1.0001) and within the original limits (1.05, 1.05, 1.02).
4. Gate 5 rerun with the same recipe (IndicXNLI LoRA, lr 4e-4, 20000 rows, 625 steps, global batch 32, seed 20261222): test accuracy at least the original's 72.24 and at most 1.0 point below v2b's 76.11 (so at least 75.11).
Not rerun: gate 6a (same shapes and tokenizer, the same limits as for v2b apply and are stated).

Report only: rerun of the script mass diagnostic on v3, drift probe on ranks 1 to 100 for comparison with the earlier numbers, unicode replacement character counts.

If any condition is missed: v2b stays released, v3 is reported as a miss with the numbers, and no attempt 4 starts without its own locked plan. If all hold: v3 is uploaded as a new revision of the same Hugging Face repo only after the user says so in chat, and the card and README are updated.


## Attempt 3 (v3) verdict: PASS, v3 becomes the release model (upload needs the user's go-ahead)

All four conditions locked above are met. Model: driftfix_v3, new rows sha256_16 b52e5ca11a0c093f, model file sha256_16 c6d71f83c2d9236b, trained 300 steps in 92.6 min on 2x T4 with no skipped steps.

1. Drift probe, 200 fresh Kannada prompts (ranks 101 to 300): v3 1 of 200 (95% CI 0.1% to 2.8%), v2b 15 of 200 (4.6% to 12.0%). Limit was at most 8 and at most half of v2b's count. PASS. Mean Kannada share of letters 0.960 (v2b 0.892).
2. English leak, 200 new held-out English docs (docs 501 to 700), penalty 1.0: v3 0 of 200 (95% upper bound 1.9%), limit at most 4. PASS.
3. Gate 4 rerun (label after_driftfix_v3): kannada wiki 0.7341, web 0.8150, english 1.0001, against v2b 0.7292, 0.8116, 1.0001 and limits v2b + 0.01. PASS. Token reduction 5.59x wiki, 5.56x web. Cost of the fix versus v2b: +0.0049 wiki, +0.0034 web, english unchanged.
4. Gate 5 rerun (same recipe, Kaggle Version #6): test accuracy 75.83% (dev 76.95%) against original 72.24%, v1 76.29%, v2b 76.11%. Limits were at least 72.24 and at least 75.11. PASS. Token reduction 5.31x, LoRA training 1450 s. v3 is 0.28 points below v2b, within the noise of a 5010 row test set (no bootstrap CI computed).

Report only (not gates): drift probe on ranks 1 to 100: v3 4 of 100 (CI 1.6% to 9.8%), v2b 9, v1 5, original 0. The two prompt sets differ more than hoped (4% vs 0.5% for v3). Pooled over all 300 prompts (post-hoc) v3 is 5 of 300 and v2b 24 of 300. Script mass diagnostic on ranks 1 to 100 (post-hoc, lower bounds): mean other-indic mass at Kannada positions v3 0.0016, v2b 0.0137, v1 0.0079; at the first position 0.0102, 0.0401, 0.019; after position 10 0.0007, 0.0107, 0.0061; documents with any position above 0.20: 5, 19, 13 of 100. Kannada-token mass at the first position 0.838 (v2b 0.717, v1 0.847).

Residual and limits: v3 does not reach the original's 0 drift. The first ten positions after a short opening still carry about 0.01 other-indic mass, and one greedy continuation of the two word prompt "ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ" was still in Gujarati script. The reason (training sequences are 1024 token chunks, so positions right after a short opening are rare) is a guess, not tested. Repetition loops appear in samples of v2b and v3 and are not measured here. Not run yet: original and v1 on the 200 fresh Kannada prompts and v2b on the 200 new English docs (reported only, to be appended). Gate 6a not re-measured (same shapes and tokenizer, stage 1 numbers apply, as for v2b).


## Attempt 3 reference reruns (report only, appended after the verdict, the verdict is unchanged)

The runs listed as not yet run in the verdict were done afterwards with the same settings. Drift probe on the 200 fresh Kannada prompts (ranks 101 to 300): original 0 of 200 (95% CI 0.0% to 1.9%), v1 6 of 200 (1.4% to 6.4%), v2b 15 of 200, v3 1 of 200. English leak on the 200 new English documents (docs 501 to 700), penalty 1.0: v2b 0 of 200 (95% upper bound 1.9%), v3 0 of 200. Pooled over all 300 Kannada prompts (post hoc): original 0, v1 11, v3 5, v2b 24. The replacement character counts of the original on the fresh prompts (92 of 200) are not comparable with the adapted models, because its Kannada is raw bytes and the 120 token cut splits characters much more often.
