# Results

Every number here comes from an executed run. Runs used **different evaluation settings**, so numbers are compared only within a run unless stated otherwise. Runs 4–6 used the original generator (dataset version 1, with the growth-label bug described under Run 6); runs 2–3 used an earlier version of it. Runs 1–5 quote a rough standard error, SE = 100·√(0.25/n) pp for one proportion at its own n; that is a precision guide, not a test of a difference. From v2.0.0 the pipeline saves per-question results and compares before/after with the paired McNemar test.

**Reproducing Run 6.** `grpo run configs/run6.yaml` uses the same settings. Greedy numbers should match on the same GPU type and library versions; sampled numbers (training, pass@k) are comparable, not bit-identical, because GPU sampling is not deterministic and evaluation now seeds pass@k sampling at its start.

## Run index

| run | what | steps | eval n | max tokens | notes |
|---|---|---|---|---|---|
| 1 | toy 600K char-level model | 300 | — | — | the negative control |
| 2 | Qwen, plain prompt | 100 | 40 | 160 | stalled |
| 3 | Qwen + one-shot prompt | 100 | 40 | 160 | first successful run |
| 4 | reward ablation, 3 arms | 60/arm | 60 | 112 | arm-vs-arm valid |
| 5 | adversarial runs | 60/run | 40 | 112 | partial-credit telemetry contaminated (see LESSONS) |
| **6** | **master pipeline** | **60** | **60** | **160** | **`configs/run6.yaml`; the reported run** |
| phase 0 | Run 6 reproduced with v2.1 code, plus diagnostics | 60 | 60 | 160 | Tesla T4, 2026-12-14; below |
| precision | the base model stored four ways, same work | — | 20 | 160 | Tesla T4, 2026-12-14; below |
| noise floor | `base.yaml` under seeds 1, 2, 3, float32 and 4-bit | 60 | 200 | 160 | Tesla T4, 2026-12-15; below |
| batched evaluation | the base model's evaluation, one at a time and in batches of 8–64 | — | 200 | 160 | Tesla T4, 2026-12-16; below |
| sampled strict accuracy | the noise-floor models re-scored with 8 samples per question | — | 200 | 160 | Tesla T4, 2026-12-16; below |
| learning curve | `base.yaml` for 120 steps (seed 1) with the progress chart every 10 steps | 120 | 200 | 160 | Tesla T4, 2026-12-16; below |
| 8 questions per update | `base.yaml` with `training.questions_per_step: 8` (seed 1), progress chart every 10 updates | 60 updates | 200 | 160 | Tesla T4, 2026-12-16; below |
| 8 questions per update, three seeds | seeds 2 and 3 of the same, compared with one question per update; adopted in `base.yaml` | 60 updates | 200 | 160 | Tesla T4, 2026-12-17; below |
| corrected objective | `configs/unbiased.yaml` (mean-centred advantages, every token weighted alike, k2 KL gradient), seeds 1–3, against the three 8-question `base.yaml` runs; not adopted | 60 updates | 200 | 160 | Tesla T4, 2026-12-17; below |
| corrected objective, matched β | `unbiased.yaml` with β = 0.0123 (the published 0.04 at the same relative strength), seeds 1–3, against the same `base.yaml` runs; adopted in `base.yaml` | 60 updates | 200 | 160 | Tesla T4, 2026-12-18; below |
| gated reward | `configs/gated.yaml` (correctness only inside the `Answer: <number>` contract), seeds 1–3, against the three `base.yaml` runs; inconclusive, not adopted | 60 updates | 200 | 160 | Tesla T4, 2026-12-18; below |

---

## Run 6 — the reported run

Produced by `notebooks/archive/grpo_master.ipynb`; reproduced by `configs/run6.yaml` (dataset version 1). The raw per-question outputs of this run were not saved, which limits the statistics below.

**Before vs after** (greedy, held-out questions 400–459, same questions for both models):

| metric | n | BEFORE | AFTER | change | paired test (range over possible pairings) |
|---|---|---|---|---|---|
| Overall accuracy | 60 | 16.7% (10) | 43.3% (26) | +26.7 pp | McNemar p from 0.011 to 0.00003: **significant under any pairing** |
| 1-step accuracy | 23 | 21.7% (5) | 56.5% (13) | +34.8 pp | p from 0.096 to 0.008: probably real, not established alone |
| 2-step accuracy | 37 | 13.5% (5) | 35.1% (13) | +21.6 pp | p from 0.096 to 0.008: probably real, not established alone |
| Format compliance | 60 | 61.7% (37) | 20.0% (12) | **−41.7 pp** | p from 0.0005 to 6e-8: **significant under any pairing** |
| pass@1 (6 samples) | 60 | 15.8% | 24.4% | +8.6 pp | weak (per-question values not saved) |
| pass@6 | 60 | 48.3% | 58.3% | +10.0 pp | weak |
| Mean length | 60 | 57 tok | 47 tok | −10 tok | |

**Correction (v2.0.0).** The original report gave "4.1 SE", "3.3 SE", "2.6 SE" and "6.5 SE", dividing each change by the standard error of a *single* proportion. A before/after change on the same questions needs a paired test, which depends on how many questions went right→wrong. That count is unknown because per-question results were not saved, so the table gives the range over every pairing consistent with the totals. The pipeline now saves per-question records and reports the exact McNemar test.

**Data-quality caveat (found in v2.0.0).** In dataset version 1, the growth template's label is computed from the exact growth rate while the question shows the new revenue rounded to one decimal. 11 of these 60 held-out questions (all growth, all 2-step) have a label the shown numbers do not give (e.g. "$1.2B compared to $1.0B": 20%, labelled 17%). A model that calculates perfectly from the question could score at most 49/60 (81.7%) overall and 26/37 on 2-step. Both models faced the same labels, so the *change* is a fair comparison; the absolute accuracies are understated and the 1-step/2-step split is distorted. Version 2 fixes the labels.

**Training** (15-step windows): exact correctness (sampled) 0.256 → 0.111 → 0.278 → 0.333; pass@6 0.733 → 0.867; format 0.333 → 0.444; KL 0.0019 → 0.0276; degenerate groups **0.0%** of 60 steps; clip fraction 0.0038; 15.8 min; adapter magnitude 355.58. Each training step uses a different question, so window-to-window changes mix learning with question difficulty.

**Validation**: gradient-direction correlation 0.9948; advantages mean +2.98e-08 / std 0.9998; k3 KL minimum 0.0; clip fraction over inner epochs `[0.0, 0.917, 0.917, 0.917]` (tests 1–6 run on a tiny CPU model: they verify the loss math, not the training run); reference vs trained policy mean |Δlog p| = 0.148, sample KL = 0.073 (test 7, on the trained model: PASS).

### Interpretation

**1. Accuracy improved significantly** on the four training templates, at one seed.

**2. Format compliance collapsed, more significantly still.** The trained model writes `Final answer: 8.7`. `extract_answer` falls back to "the last number in the text", so that completion earns the full 1.0 correctness reward and forfeits only the 0.1 format reward. Within a group, `Final answer: 8.7` (reward 1.0) beats `Answer: 24.3` (reward 0.1), so the policy moves toward whatever style co-occurs with correct answers. The 10:1 weighting stops format from *outbidding* correctness; it does nothing to stop correctness from *starving* format once the parser decouples them. The step-0 rollout already said `Final answer:`, so this style was present in the sampling distribution from the start.

**3. Training format rose while evaluation format fell** (0.333 → 0.444 sampled, 61.7% → 20.0% greedy). The tails of the distribution still produce `Answer:`; the mode moved away from it. Training telemetry could not have caught this. Only the greedy evaluation did.

**4. Mostly sharpening, probably.** Greedy accuracy rose 26.7 pp while sampled pass@1 rose 8.6 pp, and the trained model's greedy accuracy (43.3%) is below the base model's pass@6 (48.3%). That pattern fits RL concentrating probability on answers the base model could already sample. It is consistent with that reading, not proof of it; the pass@1↔pass@6 gap moved 32.5% → 33.9%, inside the noise.

**5. The mode is far better than the samples.** Greedy 43.3% vs sampled pass@1 24.4%. Reported accuracy depends heavily on decoding; always quote both.

**6. The ρ ≡ 1 identity was violated.** Clip fraction 0.0038 where the mathematics predicts exactly 0 at μ=1. Cause: `logp_old` is scored in eval mode and `logp_new` in train mode, so LoRA dropout (0.05) makes them differ. Reproduced on CPU (`test_lora_dropout_breaks_the_ratio_identity`); `configs/gated.yaml` sets dropout to 0.

### Reproduced with the v2.1 code (phase 0, Tesla T4, 2026-12-14)

`notebooks/phase0_t4_diagnostics.ipynb`, code 147e15e, torch 2.14.1, transformers 5.24.1, peft 0.22.0, bitsandbytes 0.51.0.

| metric | reported | reproduced |
|---|---|---|
| accuracy (lenient), before → after | 16.7% → 43.3% | 16.7% → 43.3% |
| format compliance | 61.7% → 20.0% | 61.7% → 20.0% |
| pass@1 (sampled) | 15.8% → 24.4% | 15.8% → 24.4% |
| pass@6 (sampled) | 48.3% → 58.3% | 48.3% → **68.3%** |
| mean length | 57 → 47 tok | 57 → 47 tok |
| strict accuracy (not reported then) | | **10.0% → 10.0%** (3 better, 3 worse, McNemar p = 1) |

Everything deterministic matches, and so does the training: the greedy numbers after training are identical. The one difference, pass@6 after training, is sampled: the original notebook did not reseed before the AFTER evaluation (LESSONS row 18), so its six samples per question were other draws. The base pass@6, sampled right after seeding in both, matches.

**What the reproduction adds**

- **Strict accuracy did not move.** The +26.7 pp is entirely lenient: answers credited by the parser fallback while the `Answer:` line disappeared. Interpretation 1 above holds for lenient accuracy only.
- **Run 6's evaluation decoding handicapped the base model.** On the first 30 of these test questions, the base model scores strict 10.0% / lenient 20.0% / format 56.7% with Run 6's decoding (inherited repetition penalty 1.1) and **26.7% / 26.7% / 93.3% with plain greedy**. The penalty lowers the score of every token already in the context, and the one-shot example in the prompt contains `Answer: 25`, as the question contains the numbers to compute with.
- **Run 6's rollouts were measurably off-policy.** Per answer token, the filters removed 3.6% of the policy's probability on average and more than 10% on one token in ten (total variation 0.108, KL(q‖π) 0.111 nats per token). With `base.yaml`'s sampling all three are 0.0.
- **The strict rules do not reject correct answers in practice.** With plain greedy, strict and lenient accuracy were equal (8 of 30 on Run 6's questions; 2 of 10 on `base.yaml`'s).
- **Speed and memory (4-bit, G = 6):** about 20 s per GRPO step and 7 GB peak; G = 12 peaks at 13.6 GB of the T4's 15 GB. Unquantised (bfloat16) steps looked faster, on two questions only; `grpo precision` measures it properly. Stage times: base evaluation 18.8 min, training 16.0 min, evaluation after 15.0 min, probes 8.9 min.
- **Not recorded:** the model commit (`commit: null`; fixed in 2.1, read from the Hugging Face cache now).

### Precision check (`grpo precision`, Tesla T4, 2026-12-14)

`notebooks/precision_t4.ipynb`, code 6a9141c, model commit 7ae557604adf67be50417f59c2c2f167def9a775, `base.yaml` (dataset version 2, plain decoding). The base model stored four ways, each doing identical work: sampling 6 answers forced to 160 tokens, scoring and updating on the same 18 reference answers, and greedy answers to the same 20 test questions.

| precision | s/group | s/update | s/question | load / peak GB | mean \|Δ log p\| vs float32 | max | same greedy answer | strict | format | NaN/inf |
|---|---|---|---|---|---|---|---|---|---|---|
| **float32** | **9.2** | **2.0** | **2.5** | 1.9 / 7.1 | 0 | 0 | 20/20 | 55% | 100% | 0 |
| float16 | 10.9 | 2.2 | 3.1 | 1.0 / 5.4 | 0.0016 | 0.05 | 17/20 | 60% | 100% | 0 |
| bfloat16 | 12.6 | 3.0 | 3.7 | 1.0 / 6.1 | 0.013 | 0.23 | 16/20 | 60% | 100% | 0 |
| 4-bit (Run 6) | 18.4 | 3.4 | 6.3 | 0.5 / 5.6 | 0.19 | 4.8 | **1/20** | **30%** | 90% | 0 |

- **float32 is the fastest on a T4 and is the model exactly.** For a 0.5B model the work is too small to profit from half precision; the T4 has no native bfloat16; 4-bit layers dequantise on every call. `base.yaml` now uses float32, pinned to the commit above.
- **4-bit changed the model.** Its greedy answer matched float32's on 1 of 20 questions, and it answered 6 of 20 correctly against 11 for float32 (n = 20; indicative). Run 6 trained and measured this 4-bit model; together with the repetition penalty above, its base model was a weakened one.
- Memory is not a constraint: float32 peaks at 7.1 GB of 15.

### Noise floor (`notebooks/noise_floor_t4.ipynb`, Tesla T4, 2026-12-15)

`base.yaml` trained three times with only `experiment.seed` changed: 60 steps, 200 held-out questions (dataset version 2), greedy strict accuracy, one shared baseline. Float32: code 6cbce94, model commit 7ae5576. For comparison, a first attempt ran the earlier `base.yaml` (code 6a9141c), which differed only in loading the model in 4-bit with the revision unpinned; same seeds, same questions.

| model | before | after (seeds 1 / 2 / 3) | change, mean ± sd | range | significant | KL at the end |
|---|---|---|---|---|---|---|
| **float32** | **56.5%** | 61.0 / 60.5 / 56.0% | **+2.7 ± 2.8 pp** | −0.5 .. +4.5 | 0 of 3 (p = 0.11, 0.12, 1) | 0.020–0.032 |
| 4-bit | 28.5% | 37.0 / 45.5 / 47.5% | +14.8 ± 5.6 pp | +8.5 .. +19.0 | 3 of 3 (Holm p ≤ 0.0015) | 0.023–0.033 |

- **The untrained float32 model beats every trained 4-bit model** (56.5% against 37.0–47.5%). Loading the model in 4-bit cost 28 points of strict accuracy, and 60 GRPO steps won back about half of that. Much of what training gained on the 4-bit model, Run 6 included, was compensating for quantisation.
- **On the float32 model, 60 steps barely move the greedy answers.** The change is +2.7 pp on average and significant in no seed; its 95% interval is −4.2 to +9.5 pp (t, 2 df). Format was already 97% before training and 100% after. *(Corrected 2026-12-16: this first read the KL of 0.02–0.03 as "the policy barely moves". That KL is per token, about 1.2 nats per answer, and the policy's own samples doubled their strict accuracy; see "Sampled strict accuracy" below. Greedy accuracy was the score that missed it.)*
- **The noise floor is an sd of 2.8 pp between seeds.** Three seeds make this a rough estimate: the 95% interval for the sd is 1.4 to 17 pp (χ², 2 df). It is smaller than the binomial standard error of one 200-question accuracy (3.5 pp) because every run answers the same questions greedily and stays close to the base model.
- **Three seeds per config cannot resolve differences of the size training produces, on greedy accuracy.** (Superseded for comparisons by the sampled strict accuracy below: sd 2.0 pp against an effect of +23 pp.) With an sd of 2.75 pp, comparing two configs at three seeds each detects a difference of 8.5 pp with 80% power (two-sided t-test, α = 0.05); a 3 pp difference is detected 18% of the time. Detecting 3 pp needs about 15 seeds per config, and 5 pp about 6.
- **Training reward fell while held-out accuracy rose** (`gain` −0.11 to −0.13 on float32, +0.08 to +0.11 on 4-bit). `gain` compares the first 15 training questions with the last 15, which are the same in every run (TECH_DEBT C2), and the last 15 hold 11 percentage questions (margin, growth) against 6. It mixes learning with the question mix; only the held-out comparison is paired.
- Times (float32): baseline 13.6 min once, training 7.8 min and evaluation after 13.5–13.9 min per seed.

### Batched evaluation (`notebooks/batched_eval_t4.ipynb`, Tesla T4, 2026-12-16)

`base.yaml`'s base model (float32, model commit 7ae5576, code 450afca) answering the 200 held-out questions greedily, first one per `generate` call (the reference, in the same session), then in left-padded batches.

| batch size | greedy minutes | speed-up | identical answers | identical token counts | strict |
|---|---|---|---|---|---|
| 1 (reference) | 7.96 | 1× | — | — | 56.5% |
| 8 | 1.54 | 5.2× | 200/200 | 200/200 | 56.5% |
| 16 | 0.92 | 8.7× | 200/200 | 200/200 | 56.5% |
| 32 | 0.56 | 14.2× | 200/200 | 200/200 | 56.5% |
| **64** | **0.42** | **19.0×** | 200/200 | 200/200 | 56.5% |

- **Batching changed no answer.** Every batch size reproduced all 200 answers and their token counts, so every size passed (the threshold was 198). `base.yaml` now evaluates in batches of 64.
- **The full evaluation went from 13.6 to 5.7 minutes.** That is 200 greedy answers in batches of 64, plus 6 samples on each of the first 60 questions. Its pass@1 (28.6%) and pass@6 (75.0%) equal the noise-floor run's. Of the 5.7 minutes, about 5.3 are now the pass@k sampling, which still runs one question per call (roadmap step 1b).
- **Across sessions the answers did not move either.** The one-at-a-time answers in this session were identical, all 200, to the noise-floor run's base-model evaluation from an earlier session.

### Sampled strict accuracy (`notebooks/sampled_eval_t4.ipynb`, Tesla T4, 2026-12-16)

The base model and the three noise-floor models (their saved adapters, not retrained) re-scored on the 200 held-out questions with 8 samples per question (`base.yaml`'s on-policy decoding, temperature 1). Code 2603869, model commit 7ae5576. The sampled strict accuracy is the share of a question's samples that are correct and in the `Answer: <number>` format, averaged over questions. The columns `signal / noise` (mean change ÷ its sd across the seeds) and `z in a run` (one run's change ÷ its standard error over the questions) say how clearly a score shows training.

| score | base | after (seeds 1 / 2 / 3) | change, mean ± sd | signal / noise | z in a run |
|---|---|---|---|---|---|
| greedy strict accuracy | 56.5% | 61.0 / 60.5 / 56.0% | +2.7 ± 2.8 pp | 1.0 | 1.1 |
| sampled strict, 1 sample | 27.5% | 51.0 / 45.5 / 48.0% | +20.7 ± 2.8 pp | 7.5 | 5.0 |
| sampled strict, 2 samples | 24.8% | 49.8 / 47.0 / 45.5% | +22.7 ± 2.2 pp | 10.5 | 7.6 |
| sampled strict, 4 samples | 23.9% | 47.5 / 45.6 / 43.8% | +21.8 ± 1.9 pp | 11.6 | 9.3 |
| **sampled strict, 8 samples** | **23.2%** | **48.1 / 46.9 / 44.3%** | **+23.2 ± 2.0 pp** | **11.7** | **12.3** |

- **Training doubled how often the policy's own answers are right.** It went from 23.2% to 46.4% on average: +23.2 pp, 95% interval +18.3 to +28.1 (t, 2 df), significant in every seed. The same runs moved greedy accuracy by +2.7 pp. GRPO raises the probability of the answers that earn reward; the most likely answer, which greedy decoding reads, was already right on most questions where the model could be right. So the model became much more consistent, and its best guess only a little better.
- **The sampled score shows training 12 times more clearly** (signal-to-noise 11.7 against 1.0; z 12.3 against 1.1). Most of that is the size of the effect: even one sample per question gives 7.5. More samples lower the measurement noise, from 4.1 pp (1 sample) to 1.9 pp (8 samples) over 200 questions.
- **Decision (fixed before the run): adopted.** The sampled score won on both measures, so the sampled strict accuracy with 8 samples is the primary metric from now on: `base.yaml` samples 8 answers for all 200 questions, the verdict and the summary table use it with a paired z-test over questions, and greedy strict accuracy is reported next to it. One evaluation takes about 5 minutes on a T4.
- **Three seeds per config now detect differences of about 6 pp** (sd 2.0 pp; 80% power, two-sided t, α = 0.05), against 8.5 pp on greedy accuracy, for an effect of +23 pp instead of +3. 5 pp needs 4 seeds and 3 pp needs 8. The sd still comes from three seeds (95% interval 1.0 to 12.4 pp).
- **Checks.** Batched samples agree with the one-question-per-call samples of the noise-floor run: 28.96% against 28.61% lenient on the first 60 questions, z = +0.12 (pass: |z| ≤ 2). Re-scoring each trained model reproduced its noise-floor greedy answers, 200 of 200 for every seed.

### Learning curve (`notebooks/learning_curve_t4.ipynb`, Tesla T4, 2026-12-16)

`base.yaml` trained for 120 steps instead of 60 (seed 1, code 08cda29) with the progress chart: a held-out mini-test before step 1 and every 10 steps (the first 64 held-out questions, 4 samples each), and the full evaluation (200 questions, 8 samples) before and after. A 120-step schedule starts with the 60-step one, so up to step 60 this run repeats the noise floor's seed 1 (the same model up to GPU sampling nondeterminism); steps 61–120 are extra training.

| step | 0 | 10 | 20 | 30 | 40 | 50 | **60** | 70 | 80 | 90 | 100 | 110 | 120 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sampled strict (64 questions) | 19.1 | 29.7 | 37.5 | 40.2 | 41.0 | 44.9 | **49.6** | 46.9 | 46.9 | 46.5 | 45.3 | 46.9 | 47.3 |
| greedy strict (64 questions) | 51.6 | 56.3 | 54.7 | 54.7 | 51.6 | 54.7 | 60.9 | 57.8 | 53.1 | 53.1 | 57.8 | 59.4 | 62.5 |
| mean length (tokens) | 49 | 49 | 49 | 51 | 66 | 57 | 50 | 51 | 51 | 48 | 49 | 48 | 48 |

- **The gain comes in the first 60 steps, most of it early.** On the chart, sampled strict accuracy rose 30.5 points by step 60, 69% of that by step 30. From step 60 to 120 it moved −2.3 points: flat. The points from 70 to 120 average 46.6%, and one point's sampling noise alone is about 3 points.
- **The full evaluation agrees that extra steps buy little.** After 120 steps: sampled strict 23.2% → 52.1% (+28.9 pp) and greedy strict 56.5% → 62.5%, on 200 questions. The same seed after 60 steps (noise floor) reached 48.1% and 61.0%. The extra 60 steps add at most about 4 points of sampled accuracy, from one seed, against +25 in the first 60.
- **The plateau is near what the model can do consistently.** Sampled strict accuracy levels off about 10 points below greedy strict accuracy (47–52% against 59–63%). As argued above, the policy has made its best answer much more likely, and moving beyond that needs better answers rather than more of the same steps.
- **A transient change in length.** Answers grew from 49 to 66 tokens around step 40, then returned to about 48 by step 90. Format stayed at 98–100% throughout.
- **The chart measures the right thing.** At steps 0 and 120 its greedy accuracy equals the full evaluation's on the same 64 questions exactly (51.6% and 62.5%), and its sampled accuracy agrees within sampling luck (19.1% vs 20.7%, 47.3% vs 45.7%; the chart uses 4 samples, the full evaluation 8).
- **Cost.** Training took 13.7 minutes for 120 steps, plus 12.9 minutes for the 13 mini-tests (about 1 minute each). `base.yaml` keeps 60 steps and the chart off. Experiments about the schedule turn the chart on; every 20 steps adds about 4 minutes to a 60-step run.

### Eight questions per update, seed 1 (`notebooks/batched_training_t4.ipynb`, Tesla T4, 2026-12-16)

`base.yaml` trained with `training.questions_per_step: 8` for 60 updates (seed 1, code 042328f, model commit 7ae5576): each update averages the GRPO gradients of 8 questions, 6 answers each, where every earlier run used one question per update. Progress chart every 10 updates; full evaluation (200 held-out questions, 8 samples each) before and after.

| | sampled strict | greedy strict | training time |
|---|---|---|---|
| untrained model | 23.2% | 56.5% | — |
| 1 question per update, 60 updates (noise floor, seeds 1 / 2 / 3) | 48.1 / 46.9 / 44.3% (mean 46.4%) | 61.0 / 60.5 / 56.0% (mean 59.2%) | 7.8 min |
| 1 question per update, 120 updates (learning curve, seed 1) | 52.1% | 62.5% | 13.7 min |
| **8 questions per update, 60 updates (seed 1)** | **53.2%** | **66.5%** | **27.2 min** |

| update | 0 | 10 | 20 | 30 | 40 | 50 | 60 |
|---|---|---|---|---|---|---|---|
| sampled strict (64 questions), 1 question per update | 19.1 | 29.7 | 37.5 | 40.2 | 41.0 | 44.9 | 49.6 |
| sampled strict (64 questions), **8 questions per update** | 19.1 | 33.6 | 43.8 | 49.6 | 52.3 | 47.3 | 52.3 |
| greedy strict (64 questions), 8 questions per update | 51.6 | 59.4 | 57.8 | 59.4 | 60.9 | 56.3 | 62.5 |

- **More learning per update.** Sampled strict accuracy rose 30.0 points, against 23.2 ± 2.0 with one question per update: 53.2% is above all three one-question seeds and 3.4 of their seed-sds above their mean. Answer by answer against the same seed with one question per update: +5.1 points (se 1.6, z = 3.1, 200 questions); that z covers the measurement, not the luck of training.
- **The best guess improved too.** Greedy strict accuracy rose 10.0 points (56.5% → 66.5%), against +2.7 ± 2.8 with one question per update: the highest greedy score so far.
- **Faster, to the same plateau.** On the chart the batched run reached at update 30 what the one-question run reached at update 60 (49.6%), then levelled off at about 50–52% from update 30–40, like the one-question run after step 60 (46–50%). A chart point's sampling noise is about 3 points.
- **Not conclusive on its own: one seed** (settled by seeds 2 and 3, next section). Against three one-question seeds, a single new run 6.8 points above their mean gives t = 2.96 with 2 degrees of freedom (the prediction interval of one new run), two-sided p ≈ 0.10, because the seed sd itself is estimated from three runs (its 95% interval is 1.0 to 12.4 points). Seeds 2 and 3 run in `notebooks/batched_seeds_t4.ipynb`, with the decision rule fixed beforehand: switch `base.yaml` to 8 questions per update if the three batched seeds' sampled strict accuracy is higher with Welch's t-test, two-sided p < 0.05.
- **Cost.** 27.1 s per update against about 7–8 s (3.5–4×), and 3.4 s per question against 6.9–7.8 s (2×): one generate call serves 48 answers. Per minute of training the batched run is not ahead on sampled accuracy: one question per update for 120 updates took 13.7 minutes for 52.1%, against 27.2 minutes for 53.2%. It is ahead on greedy accuracy (66.5% against 62.5%, one seed each). The chart took 6.1 minutes (7 mini-tests).

### Eight questions per update, three seeds (`notebooks/batched_seeds_t4.ipynb`, Tesla T4, 2026-12-17)

Seeds 2 and 3 of the run above (code 5d59815), with the same settings, library versions (torch 2.14.1, transformers 5.24.1, peft 0.22.0) and base-model evaluation; seed 1's run was reused after the notebook checked that its settings matched and that the code under `src/` had only gained code at the end of one file (`stats.py`, the Welch test). The decision rule was fixed in the notebook before the run: `base.yaml` switches to 8 questions per update if the three batched seeds' sampled strict accuracy is higher than the three one-question seeds' with Welch's t-test, two-sided p < 0.05.

| seed | sampled strict, 1 question per update | sampled strict, **8 questions per update** | greedy strict, 1 question | greedy strict, **8 questions** | s per update (8 questions) |
|---|---|---|---|---|---|
| 1 | 48.1% | **53.2%** | 61.0% | **66.5%** | 27.1 |
| 2 | 46.9% | **53.2%** | 60.5% | **62.0%** | 27.3 |
| 3 | 44.3% | **54.2%** | 56.0% | **62.5%** | 29.0 |
| mean ± sd | 46.4 ± 2.0% | **53.5 ± 0.6%** | 59.2 ± 2.8% | **63.7 ± 2.5%** | 27.8 |

Untrained model: 23.2% sampled, 56.5% greedy strict (the same evaluation for all six runs). Seeds 1 and 2 both scored 851 of 1600 sampled answers; they are different models (greedy 66.5% against 62.0%).

- **Adopted.** Sampled strict accuracy +7.1 points (95% CI +2.6 to +11.6), Welch t = 5.97 with 2.3 degrees of freedom, **p = 0.018**: the rule is met, and `base.yaml` now uses `training.questions_per_step: 8` (checked independently with SciPy's Welch test). Every batched seed is above every one-question seed; answer by answer against the same seed the gains are +5.1, +6.3 and +9.9 points (z = 3.1, 3.6, 6.1), and across the 200 questions the mean of the three batched models is +7.1 points above the mean of the three one-question models (se 1.1; this measures the evaluation's noise, not the seeds').
- **Greedy accuracy: probably better, not shown.** +4.5 points (95% CI −1.5 to +10.5), p = 0.10. Seed 1's 66.5% was the high end; seeds 2 and 3 gave 62.0% and 62.5%.
- **Steadier runs, probably.** The sd across seeds of sampled strict accuracy was 0.6 points with 8 questions per update against 2.0 with one, as averaging 8 questions' gradients predicts. With three runs a side this is suggestive only (variance ratio 11.7, one-sided F-test p = 0.08; the 95% interval of the batched sd is 0.3 to 3.6 points). If it holds, three seeds per config detect about 2 points instead of about 6 (80% power, two-sided 5%): the next comparisons will tell.
- **Cost.** 27–29 s per update against about 8, so training takes about 28 minutes instead of 8, and a run whose base-model evaluation is cached about 34 minutes instead of 14. This was the price set against the rule; per minute of training the batched run is not ahead on sampled accuracy (one question per update for 120 updates: 52.1% in 13.7 minutes, one seed), and the batched chart levelled off from update 30–40, so fewer updates may cost little. Neither was tested with seeds.
- **What did not change.** `run6.yaml` keeps one question per update (its training fingerprint is unchanged), and every earlier result in this file is for one question per update.

### The corrected objective (`notebooks/objective_t4.ipynb`, Tesla T4, 2026-12-17)

`configs/unbiased.yaml` (code 10ed06d): `base.yaml` with `advantage: group_mean`, `loss_normalisation: constant` and `kl_estimator: k2`, β unchanged at 0.04, seeds 1–3, 60 updates of 8 questions. The reference is the three 8-question `base.yaml` runs of the previous sections, reused after the notebook checked that their settings equal today's `base.yaml` and that `tools/same_training.py` finds today's code training identically to theirs (042328f and 5d59815: adapter, history, samples and evaluation all identical on the CPU stand-in model). All six runs share the base-model evaluation and the library versions (torch 2.14.1, transformers 5.24.1, peft 0.22.0). The decision rule, fixed in the notebook before the run: adopt if the lower end of the 95% Welch interval for (corrected − current) sampled strict accuracy is above −2 points.

| seed | sampled strict, `base.yaml` | sampled strict, `unbiased.yaml` | greedy strict, `base` | greedy strict, `unbiased` | KL per token at the last update, `base` / `unbiased` |
|---|---|---|---|---|---|
| 1 | 53.2% | 49.6% | 66.5% | 61.5% | 0.046 / 0.027 |
| 2 | 53.2% | 47.8% | 62.0% | 61.5% | 0.055 / 0.036 |
| 3 | 54.2% | 47.8% | 62.5% | 60.5% | 0.055 / 0.029 |
| mean ± sd | **53.5 ± 0.6%** | **48.4 ± 1.1%** | 63.7 ± 2.5% | 61.2 ± 0.6% | 0.052 / 0.031 |

- **Not adopted: the corrected objective is worse.** Sampled strict accuracy −5.1 points (95% CI −7.4 to −2.9), Welch t = −7.26 with 3.1 degrees of freedom, p = 0.005, checked independently with SciPy. Every corrected seed is below every `base.yaml` seed; answer by answer against the same seed −3.6, −5.4 and −6.4 points (z = −2.5, −3.3, −4.6). It still learns: +25.2 points from the base model against +30.3. `base.yaml` keeps GRPO as published. (Seeds 2 and 3 both scored 764 of 1600 sampled answers; their greedy scores differ.)
- **Greedy accuracy:** −2.5 points, p = 0.22, not shown. Format compliance 99.8% against 100%.
- **The length fix did what it predicts, a little.** Wrong answers became 1.7 tokens shorter (50.7 against 52.5, 95% CI −3.1 to −0.3, p = 0.03), as Liu et al. predict when long wrong answers are no longer pushed down less per token; right answers 2.7 tokens shorter (p = 0.12).
- **The policy moved less.** The KL to the reference at the last update was 0.031 per token against 0.052 (−41%, p = 0.006). This was the risk named before the run: without the division by the group's spread the advantages are smaller (in reward units), so at the same β the KL pull is relatively two to three times as strong. A stronger pull back to the reference and less learning fit together, but this run does not separate the KL strength from the three corrections themselves (question weighting by spread, token weights, the KL's direction). The next section does: at the matched β the corrected objective matches the published one.

### The corrected objective at a matched KL strength (`notebooks/objective_matched_t4.ipynb`, Tesla T4, 2026-12-18)

The same corrected runs with **only β changed** (code 7bf9b72). For a group with reward spread s, the published loss at β is exactly the mean-centred loss at β·(s + 10⁻⁴), divided by (s + 10⁻⁴), so β·(mean s + 10⁻⁴) keeps the KL pull's old strength relative to the push from the rewards (`grpo.algorithm.advantages.matched_beta`). The notebook computed it from the three published-objective runs' `metrics.jsonl` before training: mean spread 0.308 over 1241 groups with a learning signal (0.297–0.318 per run), **β = 0.04 × 0.3082 = 0.0123**. Seeds 1–3, everything else as in `unbiased.yaml`; the same reference runs, reused after the same checks (`same_training.py` identical against 042328f and 5d59815, and against 10ed06d with the corrected settings for the β = 0.04 runs). The same rule, fixed before the run.

| seed | sampled strict: published (β 0.04) | corrected, β 0.04 | **corrected, β 0.0123** | greedy strict: published / **corrected, β 0.0123** | KL per token, last update: published / β 0.04 / **β 0.0123** |
|---|---|---|---|---|---|
| 1 | 53.2% | 49.6% | **53.4%** | 66.5% / **61.0%** | 0.046 / 0.027 / **0.068** |
| 2 | 53.2% | 47.8% | **53.9%** | 62.0% / **65.5%** | 0.055 / 0.036 / **0.055** |
| 3 | 54.2% | 47.8% | **52.3%** | 62.5% / **61.5%** | 0.055 / 0.029 / **0.057** |
| mean ± sd | 53.5 ± 0.6% | 48.4 ± 1.1% | **53.2 ± 0.8%** | 63.7 ± 2.5% / **62.7 ± 2.5%** | 0.052 / 0.031 / **0.060** |

- **Adopted, by a narrow margin.** Against the published objective: −0.3 points of sampled strict accuracy, 95% CI **−1.97** to +1.3 (Welch t = −0.59, df 3.6, p = 0.59; checked independently with SciPy). The rule's bound is −2, so it passes by 0.03 points: the corrected objective is shown not to be more than 2 points worse, not shown to be better. Answer by answer against the same seed: +0.2, +0.7, −1.9 points (z = 0.1, 0.5, −1.3). `base.yaml` now uses `advantage: group_mean`, `loss_normalisation: constant`, `kl_estimator: k2` and `beta: 0.0123`; `configs/published.yaml` keeps GRPO as published (the earlier `base.yaml`, same training fingerprint).
- **It was the coefficient.** Against the same corrected objective at β = 0.04: +4.8 points (95% CI +2.6 to +7.0, p = 0.005; every seed +3.8 to +6.1), and the KL back up from 0.031 to 0.060 per token (published 0.052, difference not significant, p = 0.19). The 5.1-point loss of the first run came from the stronger relative pull, not from the corrections.
- **Greedy accuracy** −1.0 point (p = 0.65), format 100% in all runs. The shorter wrong answers seen at β = 0.04 are no longer significant (−0.8 tokens, p = 0.62; right answers −1.6, p = 0.38).
- **Same cost:** 26.6–27.5 s per update.
- **What it buys:** an objective without the three biases, whose β has the textbook meaning (reward units per nat of an answer's KL), at the published objective's accuracy. These three runs are the reference for the next comparisons.

### The gated reward (`notebooks/reward_t4.ipynb`, Tesla T4, 2026-12-18)

`configs/gated.yaml` (code 868adae): `base.yaml` with `correct_gated` instead of `correct_graded`, so correctness earns nothing unless the strict parser reads an `Answer: <number>` (inside the contract the two rewards are identical, `tests/test_rewards.py`). Seeds 1–3, 60 updates of 8 questions, the corrected objective at β 0.0123. The reference is the three `base.yaml` runs of the previous section, reused after the settings check and `same_training.py` (identical against 7bf9b72). The decision rule, fixed in the notebook before the run: adopt if the lower end of the 95% Welch interval for (gated − graded) sampled strict accuracy is above −2 points.

| seed | sampled strict, graded (`base.yaml`) | sampled strict, **gated** | greedy strict, graded / **gated** | loophole rate (samples), graded / **gated** |
|---|---|---|---|---|
| 1 | 53.4% | **55.1%** | 61.0% / **59.5%** | 25 / **2** of 1600 |
| 2 | 53.9% | **54.3%** | 65.5% / **62.0%** | 15 / **1** |
| 3 | 52.3% | **51.9%** | 61.5% / **64.0%** | 17 / **2** |
| mean ± sd | 53.2 ± 0.8% | **53.8 ± 1.7%** | 62.7 ± 2.5% / **61.8 ± 2.3%** | 1.2% / **0.1%** |

- **Inconclusive, so not adopted.** +0.6 points (95% CI −3.0 to +4.1, Welch t = 0.52, df 2.9, p = 0.64; checked independently with SciPy): the point estimate favours the gated reward, but the interval reaches below the −2-point margin, so `base.yaml` keeps `correct_graded`. Answer by answer against the same seed: +1.8, +0.4, −0.4 points (|z| ≤ 1.3); across the 200 questions, +0.6 (se 0.8). The gated runs varied twice as much across seeds (sd 1.7 against 0.8; F-test p = 0.37): three seeds a side at that spread give an interval of about ±3 points even with no true difference, and about 5 seeds a side would be needed to resolve a 2-point margin.
- **The loophole closes, and barely mattered.** Answers whose number is right but whose `Answer:` line is missing or unreadable fell from 1.2% of samples to 0.1% (p = 0.03); greedy answers never used it, and format compliance was 100% in all six runs. Once the format is learned (the base model already uses it 97% of the time), paying for untagged answers costs nothing measurable here. Run 6's collapse (61.7% → 20%) happened under different settings (one question per update, LoRA dropout, a 4-bit model, the published objective); this test does not say which of them mattered.
- **Greedy** −0.8 points (p = 0.69); KL 0.062 against 0.060 per token; lengths unchanged; 25.6–28.1 s per update.
- **Coarse rounding is not a problem (TECH_DEBT A4).** Of the base model's 81 strict-parsed wrong greedy answers, none is the label rounded to one decimal and 4 are a whole number (3 growth rates, 1 comparison); after training, 0–1 of 200 per run, and none for projections. The 0.5% tolerance costs nothing through rounding, so the dataset needs no change.

### Production polish (`notebooks/polish_t4.ipynb`, Tesla T4, 2026-12-19)

Code b9e4c59 (pull request #23) against the code before it (ea8b9b4); torch 2.14.1, transformers 5.24.1, peft 0.22.0. Nothing was up for adoption: the notebook checks the two changes of roadmap step 5 on the GPU that trained the earlier results.

| check | result |
|---|---|
| largest \|ρ − 1\| logged by six earlier runs (b8_s1–s3, matched_s1–s3; separate pass) | **exactly 0** in all 360 updates |
| 10 updates of `base.yaml` (8 questions each, seed 1): today's code against the code before | adapters at most 6.4e-6 apart; training samples identical |
| the code before, trained a second time | adapters at most 4.4e-6 apart; training samples identical |
| seconds per update | 32.1 and 32.6 before, **27.3** after: **−15%** |
| export of `matched_s1`, reloaded by `grpo export` | adapter: logits identical (difference 0.0), 8 of 8 greedy answers; merged model: logits at most 2.4e-4 apart, 8 of 8 |
| the export reloaded with transformers + peft alone (`tools/check_export.py`) | adapter 8 of 8, merged model 8 of 8 answers identical to the trained model's |

- **Skipping the pass is exact on the T4.** ρ = exp(log π_θ − log π_old) was exactly 1.0 at every answer token the 360 updates scored. Everything that uses log π_old goes through ρ (the clipped term, the k2 weight and their gradients), so taking log π_old from the update's own pass gives the same values: the change cannot alter what these runs trained.
- **The T4 does not repeat a run bit for bit.** The same code with the same seed gave adapters 4.4e-6 apart after 10 updates. The answers sampled during training were identical, while the evaluations after training were not (the report records only whether they are identical). Today's code differs from the earlier code by the same order, 6.4e-6: GPU run-to-run noise, not the change. Reproducing a T4 run means the same results to within this noise, as Run 6's reproduction found (identical greedy numbers), not identical files. Every earlier same-training check ran on the CPU, which does repeat itself exactly.
- **15% less time per update**: 32.3 s → 27.3 s (the earlier code's two runs agree to 0.5 s), about 5 minutes less per 60-update run. One 10-update run per side.
- **The export works without this project.** The adapter reproduces the trained model exactly. Merging rounds the logits by up to 2.4e-4 (tolerance 1e-3) without changing an answer. The adapter with its tokenizer is 44.5 MB, on Drive in `grpo_results/polish/export/adapter`.

### Why answers are wrong (`notebooks/errors_cpu.ipynb`, 2026-12-19)

The saved greedy answers of the three `base.yaml` runs (`objective_matched/matched_s1–s3`, 200 held-out questions each) and of the base model, sorted by `grpo errors`. The notebook ran the first classifier (0dcbfdf). Reading its 311 wrong answers showed it misread 74 of them: calculations 0.5–1% off called "near misses", "≈" not read as "=", and a slip whose result happened to equal a wrong formula's value called a formula. The classifier was corrected (8ba19cf) and the same 311 answers sorted again; the table is that second pass.

| | trained, three runs | base model |
|---|---|---|
| greedy answers right | 376 of 600 (62.7%) | 113 of 200 (56.5%) |
| wrong | 224 | 87 |
| an arithmetic slip (a written calculation off by more than 0.5%) | 222 | 81 |
| near miss (two multiplications 0.41% and 0.50% off, just under the slip threshold) | 2 | 0 |
| no `Answer:` line | 0 | 6 |
| a wrong formula, sign or scale | 0 | 0 |
| **its own first calculation, evaluated exactly, is right** | **224 of 224** | **87 of 87** |

Trained wrong answers by type: comparison 25 (of 156), growth 57 (of 147), margin 67 (of 141), projection 75 (of 156).

- **Every wrong answer sets up the right calculation on the right numbers, then computes it wrong.** In all 311, the first calculation the answer writes uses only the question's own numbers (and 1 and 100), and evaluated exactly it gives the right answer. In greedy decoding the model never chose a wrong formula, misread a number, or got the sign or scale wrong. What fails is the arithmetic:
  - dividing, for growth and margin: median 2.2% and 2.9% off ("0.7 / 2.6 = 0.2723", true 0.2692);
  - multiplying by 1.xx, for projection: median 1.2% off ("4.8 × 1.06 = 5.008", true 5.088);
  - adding three one-decimal numbers, for comparison: 24 of the 25 wrong sums are off by exactly 1.0, a lost or extra carry ("4.3 + 1.9 + 1.9 = 7.1").
- **A calculator applied to the model's own setup would give 100% greedy accuracy (trained) and 97% (base model; its 6 answers without an `Answer:` line would still fail).** The trained runs score 62.7%, so the whole gap is arithmetic.
- **Training fixed the format, not the arithmetic.**
  - The base model's 6 missing `Answer:` lines are gone.
  - Each run fixed 18–27 of the base model's 87 wrong questions and broke 8–12 of its 113 right ones: a net gain of 9 to 18 questions out of 200.
  - Questions wrong both before and after training mostly keep the same mistake: in about half (34–39 per run), the run writes the base model's exact wrong number.
  - 59 questions are wrong in all three runs, 26 of them with the same wrong number in all three.
- **Little for GRPO to learn from on these questions.** GRPO only reinforces right answers it samples. For 39% of the wrong greedy answers, none of the question's 8 samples was right; for another 22%, only one was. This fits a plateau near 53% sampled (63% greedy): questions whose arithmetic the model rarely gets right give almost no learning signal. These are held-out questions, so this is consistent with that explanation; it does not prove it.
- **Limits.** These are greedy answers only, because the evaluation keeps no sampled texts. There is one task with four formulas. The setup check takes the first calculation an answer writes.

`wrong_answers_classified.csv` (sent with this analysis; not in the repository) lists all 311 answers with their question, label, cause, setup and samples right.

### Question-level A/B (15 questions)

| group | expectation | correct | format |
|---|---|---|---|
| A in-distribution | improve | 0/4 → 2/4 | 50% → 25% |
| B near-distribution | unknown | 2/3 → 3/3 | 67% → 67% |
| C out-of-distribution | no change | not scored | 0% → 0% |
| D adversarial | varies | 2/5 → 3/5 | 83% → 17% |
| **all** | | **4/12 → 8/12** | **60% → 27%** |

**Changes**
- **A1, sum of three values.** Base: `(2.7 + 2.4 + 3.6) * 3 = 24.3`; trained: `2.7 + 2.4 + 3.6 = 8.7`. Stopped multiplying the sum by 3.
- **A4, projection.** Base: `4.8 × 1.06^10 = 8.3134` (ten years of growth for a one-year question). Trained: `4.8 × 1.06 = 5.184`. **Correction:** the formula is right but the arithmetic is wrong (4.8 × 1.06 = 5.088). It was scored correct because the label is 5.09 and the dollar tolerance is ±0.10. The improvement is formula selection, not a correct answer. (Since 2.1, `base.yaml` checks answers to within 0.5% and rejects it; `run6.yaml` keeps the old rule.)
- **B2, reverse direction.** Base looped in LaTeX and hit the 160-token cap; trained solved `3.0 / 0.25 = 12` in 108 tokens.
- **D3, trivial lookup.** Base invented `$3.3 + $1.8 = $5.1`; trained answered 3.3.

**Failures worth naming**
- **A3.** Both models computed `1.4 / 4.5 = 33%`; the answer is 31.1%. A shared arithmetic error that never discriminated within a group, so GRPO had no signal to fix it.
- **D5.** Trained model computed `−0.8 / 4.0 = −0.2` correctly and forgot to multiply by 100. A new failure mode: right division, wrong unit.
- **D1, unanswerable.** Trained model wrote `$2.7 + $2.4 + $2.1 = $7.2`, inventing Q3. Neither model abstains; the trained model's fabrication is more plausible-looking. The reward gives "cannot determine" the lowest score in any group, so nothing in training encourages abstaining.
- **C1, syllogism.** The correct answer is "no" (Priya is not stated to be an analyst). Both models answered "yes".

---

## Earlier runs

### Run 1 — toy character-level model (negative control)
Format compliance 94% → 97.5%; **correctness 0% across 300 steps**. No correct completion ever appeared in a group, so there was nothing to reinforce. *RL elicits capability; pretraining creates it.*

### Run 2 — Qwen, plain prompt
Format 0%; 75–100% of steps degenerate; baseline 7.5%. A 0.5B model ignored the format instruction and wrote bare numbers, so the format reward never fired.

### Run 3 — Qwen + one-shot prompt
| | before | after |
|---|---|---|
| Overall | 27.5% | **52.5%** |
| 1-step | 31.3% | 56.3% |
| 2-step | 25.0% | 50.0% |
| Format | 50.0% | 100.0% |

n=40 (SE ±7.9 pp): the +25 pp gain is 3.2 SE. Adding one worked example lifted the baseline from 7.5% and cut degenerate groups from ~80% to ~10%.

### Run 4 — reward ablation (60 steps per arm)
| arm | held-out | degenerate | distinct rewards / group | format variance |
|---|---|---|---|---|
| binary | 35.0% | 3.3% | 2.50 | 0.1375 |
| **graded** | **43.3%** | **0.0%** | **5.07** | 0.2167 |
| graded, no format | 33.3% | 0.0% | 4.50 | — |

- **Solid:** graded rewards eliminate degenerate groups (averaged over 60 steps).
- **Not established:** graded vs binary on accuracy (+8.3 pp ≈ 1.3 SE, one seed).
- **Refuted:** that the format component was inert. Its within-group variance (0.2167) exceeded correctness (0.1293), and removing it was the only arm whose exact correctness did not improve.

### Run 5 — adversarial runs (n=40, SE ±7.9 pp)
| run | break | held-out | final KL |
|---|---|---|---|
| control | — | 42.5% | 0.0290 |
| λ = 0.6 | violates 2λ < 1 | 35.0% | 0.0268 |
| β = 0 | KL leash removed | 40.0% | 0.0622 (2.14×) |

- **λ = 0.6: −7.5 pp is 0.95 SE — not significant.** Earlier write-ups called it "1.2 SE" using the wrong n. The learning-gain comparison (+0.145 vs +0.077) depends on the estimator: 0.53 of control with 15-step windows, 0.86 with 30-step windows. Treat as suggestive.
- **β = 0** drove KL to 2.14× control within 60 steps, with no measurable accuracy cost yet.
- The raised format-weight run pushed mean training format compliance to about 0.83 vs about 0.49 for control (read from the logged level chart); its held-out accuracy was not captured in the logged output and is not reported.

---

## Consistency across runs

The graded configuration reached 52.5% (run 3), 43.3% (run 4), 42.5% (run 5) and 43.3% (run 6). These runs differ in steps, eval size and token limit, so this shows consistency, not a controlled replication.

Runs 4 and 6 measured an **identical** baseline — 16.7% accuracy, 61.7% format, 57 mean tokens — at 112 and 160 tokens respectively. The base model's greedy completions average 57 tokens, so the 112 cap barely binds. The difference from run 3's 27.5% baseline comes from the eval set (400–439 vs 400–459), not truncation.
