# Looped Transformers in practice: four paradigms, one toy lab

Chandra Kallur · Dec 21, 2026

> Markdown copy of the article. The published version has interactive charts; here they are replaced by the matching figures in `results/`.

## TL;DR

How you train a looped transformer decides whether extra loops at inference help or hurt. I compared four training paradigms head-to-head on one small CPU-trained model, and only two of them turned extra test-time loops into longer reach on harder inputs: random-depth pretraining and a deep-equilibrium solver.

- **Retrofitting a pretrained model learns a loop count, not a loop.** A dense model looped after training was perfect at its trained 3 loops and fell to 33% accuracy at 16 loops (mean of three seeds). My Qwen2.5-0.5B retrofit showed the same pattern: correct at 1 loop, wrong at 3, hallucinating at 6.
- **Random-depth pretraining (the Huginn / Dory recipe) produced a real fixed point.** Its state settled to a 10⁻⁵ relative change per loop, it never degraded on in-distribution inputs, and it reached 66% (54–75% across seeds) on inputs 1.25–3× harder than anything it trained on.
- **Loop-aware mid-training (the Inkling 2 Mini recipe) sat in between**, at half the training compute of random-depth pretraining.
- **A learned exit gate learned when the training depth ran out, not when the answer was ready.**
- **A deep-equilibrium model spent more iterations on harder inputs, linearly**, solved every input up to gap 10 in all three seeds, and half of those at 3× its longest training gap. It was also the most expensive to train.
- **Follow-up experiments: stopping on convergence works, a penalty doesn't make a model converge.** Random depth stopped on convergence spent 8.5 loops on easy inputs and 33 on hard ones with no gate. A random-depth variant trained with a one-step implicit gradient stopped overthinking and was the strongest on the hardest inputs, 3× longer than training (39% vs 2%), though weaker just past the training range. Adding a convergence penalty to the retrofit and mid-training recipes made them worse.

**Caveat up front:** every comparison here is a toy model of about 0.2M parameters on a synthetic task, trained on a laptop CPU. The section on scaling lays out what it takes to test the same claims on 1B+ models. Code, logs and figures: [github.com/ckallur/looped-transformers-lab](https://github.com/ckallur/looped-transformers-lab).

## Why looped transformers matter now

A looped transformer reuses one block of layers several times per token, so depth becomes a setting you choose at inference rather than a fact fixed at training. The usual layout is a **prelude** that encodes the input, a shared **core** that runs K times, and a **coda** that decodes. Parameters stay constant as K grows; compute grows linearly with K.

```latex
h_0 = \mathrm{Prelude}(x), \qquad s_k = \mathrm{Core}(s_{k-1},\, h_0), \quad k = 1 \dots K, \qquad y = \mathrm{Coda}(s_K)
```

```
tokens x ──► Prelude (runs once) ──► h0 ──► Core block (same weights) ──► Coda (runs once) ──► logits
                                      │          ▲         │
                                      │          └─────────┘  repeat K times; K is chosen at inference
                                      └──────────► h0 fed back into every pass (input injection)
```

Only the core repeats. The prelude and coda run once, so extra loops add compute only in the middle of the network.

Three things make this design attractive in 2026:

- **Test-time compute without tokens.** Chain-of-thought buys reasoning by emitting tokens. A loop buys it in latent space, with no extra tokens and no extra KV-cache rows per thought.
- **Memory.** Caching keys and values only from the last loop keeps the KV cache the size of a non-looped model at any K. NVIDIA reports exactly this for [Dory1.0-4B](https://arxiv.org/html/2611.03998v1).
- **Small models that act larger.** [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/) stores 24 layers but applies 48 per token by running its middle 12 layers three times.

The open question is not whether loops can work, but which training recipe makes extra loops at inference *useful*. That is what the experiments below probe.

## Four paradigms for building a looped transformer

The paradigms differ in one thing: when the loop enters training, and how many loops the model sees while it learns.

| Paradigm | When the loop enters | Loops seen in training | Public examples |
| --- | --- | --- | --- |
| **P1 Post-hoc retrofit** | After a normal model is fully trained; a short adaptation follows | Usually one fixed K | On-policy self-distillation retrofits ([TRL OPSD trainer](https://github.com/huggingface/trl/pull/5990)); Relaxed Recursive Transformers (Bae et al., 2024) |
| **P2 Random-depth pretraining** | From the first step | A random K every step, heavy-tailed | [Huginn-0125](https://arxiv.org/abs/2502.05171) (Geiping et al., 2025); [Dory1.0-4B](https://arxiv.org/html/2611.03998v1) |
| **P3 Loop-aware mid-training** | Partway through pretraining, behind a gate that starts closed | Sampled from a small range, then fixed | [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/); [Retrofitted Recurrence](https://arxiv.org/abs/2511.07384v1) (McLeish et al., 2025) |
| **P4 Adaptive depth** | From the start, with a rule for when to stop | Up to a maximum, or until convergence | Universal Transformers with ACT (Dehghani et al., 2018); [Ouro / LoopLM](https://arxiv.org/abs/2510.25741v1); Deep Equilibrium Models (Bai et al., 2019) |

Two placement notes, because the labels get mixed up in posts:

- **Ouro is not a mid-training model.** It was pretrained looped from scratch on 7.7T tokens with a learned, entropy-regularised exit gate, so it sits in P2 and P4 at once.
- **Relaxed Recursive Transformers is a retrofit.** It converts a pretrained model into one with tied layers plus per-layer LoRA, which is P1, even though it also proposes early exit for batching.

P4 splits into two mechanisms that behave very differently, so the experiments test both: a **learned exit gate** (P4a, Ouro-style) and a **deep-equilibrium solver** (P4b), which iterates until the state stops changing.

## Experiment 1: retrofitting Qwen2.5-0.5B with on-policy self-distillation

A short retrofit made the model worse at every loop count except the original one. I looped layers 8–15 of [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) three times, attached LoRA (rank 16) to those layers plus a zero-initialised fusion gate and per-loop embeddings, and trained the looped student to match a frozen teacher that could see the answer key. The loss was Jensen–Shannon divergence over the student's own sampled continuations. The task was a three-example tender-compliance set (does a vendor bid meet a spec).

| Measure | Result |
| --- | --- |
| Trainable parameters | 3.74M of 497.8M (0.75%) |
| Training | 15 optimizer steps (5 epochs × 3 prompts), learning rate 2e-4, CPU, bf16 |
| JSD, epoch 1 → epoch 5 | 0.117 → 0.074 |
| Fusion gate after training | 0.0004 (started at 0) |
| Relative state change at pass 6, before → after | 0.153 → 0.142 |
| Verdict on the first training prompt (correct: PARTIALLY PROVEN) | 1 loop: correct · 3 loops: "Not proven" · 6 loops: "Yes", with invented certifications |

![Untrained trajectory probe](results/experiment1/step2_untrained_trajectory.png)
![Trained trajectory probe](results/experiment1/step4_trained_trajectory.png)

Three findings from this run matter beyond it:

1. **The untrained loop already contracts smoothly.** Before any training, step-to-step cosine similarity rose from 0.79 to 0.995 across six passes. Pretrained middle layers are close to iterative refinements already. What they lack is a stopping point: cosine to the starting state kept falling (0.79 → 0.58), so the state drifts rather than settles.
2. **A zero-initialised gate cannot open fast under Adam.** Adam moves a parameter by about one learning rate per step, so 15 steps at 2e-4 cap the gate near 0.003. The observed 0.0004 is close to that ceiling. Gates and loop embeddings need their own, much larger learning rate.
3. **Two implementation bugs silently corrupt this kind of retrofit.** If only the last loop reads the KV cache, earlier loops see no context during token-by-token decoding, and every on-policy rollout is generated by a broken model. A 151k-way softmax in bf16 also loses the tail mass the divergence is meant to match. The repo fixes both: generation runs without the cache through the looped block, and the loss is computed in fp32.

A related trap showed up in a from-scratch check: with truncated backpropagation through the loop and the gate at exactly zero, layers *before* the loop receive zero gradient (measured 0.0000, against 0.0462 with full backpropagation). The only path from the loss to the prelude runs through the truncated loops until the gate opens.

## Experiment 2: the four paradigms, head-to-head on a toy model

All five variants share one architecture, one task, one data stream and one evaluation, so the training recipe is the main thing that changes.

**The task: fill-forward across gaps.** A row of 48 cells holds marker values (8 possible) with blank cells between them. Every cell must output the value of the nearest marker to its left. Each attention layer sees only its left neighbour and itself, so a value travels about one cell per layer. A gap of g cells therefore needs roughly g/2 loops of a two-layer core, and depth scales linearly with difficulty. Training uses gaps of 1–8 cells; evaluation goes up to 24, so gaps of 10–24 are out of distribution (OOD).

The first task I tried, pointer chasing over a random permutation, was a bad test of depth and is worth naming as a pitfall. With global attention, a model can square the permutation at every position in parallel, so a single pass already scored 100%. Its OOD failure came from untrained hop-count embeddings, not from depth. **A depth benchmark has to make the required number of sequential steps grow with difficulty, and give the model no token that announces the difficulty.**

**The model.** 1 prelude block, a 2-block core, 1 coda block; width 64, 2 heads, no position embeddings (the rule is translation-invariant); 202–207K parameters depending on the variant. Every variant trains for 2,500 steps at batch 128 with AdamW and a cosine schedule from 1e-3.

| Variant | Training recipe | Input re-injection | Training compute (core-block passes × examples) |
| --- | --- | --- | --- |
| **P1 Retrofit** | 85% of steps dense (K = 1), then 15% at K = 3 with only the core and gate trainable | Zero-initialised gate | 0.8M |
| **P2 Random depth** | K drawn each step from a log-normal Poisson (mean 4, clipped to 1–12); state starts as noise; gradients through the last 4 loops only | Concatenate state with input every loop | 2.6M |
| **P3 Mid-training** | 50% dense, then 40% with K sampled from 1–5 in a 1:2:6:2:1 ratio, then 10% at K = 3 | Zero-initialised gate | 1.3M |
| **P4a Learned exit gate** | K = 8; loss = exit-probability-weighted cross-entropy over all loops minus 0.05 × exit entropy; at inference each cell exits when its exit probability passes 0.5 | Concatenate | 5.1M |
| **P4b Deep equilibrium** | Iterate without gradients until the state changes by under 0.1% (max 24), then backpropagate through one extra step | Concatenate | 16.0M |

**The metric.** Exact-sequence accuracy: all 48 cells correct. Per-cell accuracy flatters every model, because cells next to a marker are trivial. Each trained model is evaluated on a grid of gap length × test-time loop count K (1 to 24), 512 sequences per cell.

## Results

Every variant ran with three seeds (0, 1 and 2), each with its own initialisation and data stream. Numbers are means across seeds, with the min–max range in brackets.

| Variant | In distribution, K = 3 | In distribution, K = 16 | Best OOD accuracy (at K) | State change at loop 16 (median) | Training compute |
| --- | --- | --- | --- | --- | --- |
| P1 Retrofit | 100% | 33% (15–48) | 12% (7–22) at K = 6–12 | 7 × 10⁻² | 0.8M |
| P2 Random depth | 100% | 100% | 68% (60–75) at K = 8–10 | 6 × 10⁻⁶ | 2.6M |
| P3 Mid-training | 100% | 80% (46–100) | 24% (21–26) at K = 8–24 | 7 × 10⁻² | 1.3M |
| P4a Exit gate | 100% | 19% (0–46) | 30% (21–41) at K = 8–10 | 3 × 10⁻² | 5.1M |
| P4b Deep equilibrium | 33% (20–40) | 86% (82–90) | 23% (13–39) at K = 24 | 1 × 10⁻² | 16.0M |

The best-OOD column takes each seed's own best K, so it sits a little above the peak of the averaged curve in the first chart.

![Only random-depth pretraining turned extra loops into reach on unseen, harder inputs (OOD accuracy vs K, mean and min–max of 3 seeds)](results/paradigms_seeds.png)

Random depth is the only recipe whose out-of-distribution accuracy kept rising with K and then held: 66% at K = 10, still 57% at K = 24. Retrofit and mid-training flatten near 10% and 22% once K passes 5. The exit-gate model peaks at K = 8, its training depth, then collapses below 1% by K = 16. The DEQ model only starts scoring at K = 16 and above, because it learned to iterate towards a fixed point rather than to stop at a set depth.

![Accuracy by gap length × test-time loops, seed 0](results/paradigms_accuracy_heatmaps.png)

On inputs every model had already learned, extra loops should be harmless. They were harmless only for random depth, which held 100% at every K from 3 to 24. The retrofit fell from 100% at K = 3 to 33% at K = 16, the exit-gate model from 100% at K = 8 to 19%, and mid-training held to K = 10 before sliding to 51% at K = 24. The DEQ curve runs the other way: it needs many iterations even on short gaps, so it is weak at small K and reaches 100% only at K = 24.

![Summary for seed 0: in-distribution and OOD accuracy, convergence, adaptive depth](results/paradigms_summary.png)

Run to convergence instead of a fixed K, the DEQ model did what adaptive depth promises: iterations grew with gap length, from 15 at gap 1 to the 60-iteration cap by gap 12. Accuracy stayed at 100% through gap 10 in every seed, then the seeds split: 25%, 54% and 72% at gap 24, three times the longest training gap. Beyond gap 12 every seed hit the cap, so part of that loss may be iterations cut short rather than a wrong fixed point.

What the three seeds add:

- **The exit gate learned the training depth, not the difficulty.** The cell farthest from its marker exited at loop 4.7 on gap 1 and 6.3 on gap 24, on average: an input 24 times harder got 1.4 times the loops.
- **The retrofit started from a model that could not reach.** The dense model alone (K = 1) solved gaps up to 4 in every seed and 0% from gap 6. Looping it at K = 3 covered the training range and almost nothing beyond it.
- **Convergence predicted extrapolation.** Random depth's state change per loop fell to about 10⁻⁵ by loop 16; every other recipe stayed between 10⁻² and 10⁻¹, and every other recipe lost accuracy somewhere as K grew.
- **Seed variance is largest exactly where it matters.** Random depth's OOD accuracy at K = 10 ranged from 54% to 75%, and DEQ's gap-24 accuracy from 25% to 72%. Three seeds separate random depth from the rest; they do not rank P3, P4a and P4b against each other.
- **Compute.** Random depth used about three times the retrofit's training compute and a sixth of DEQ's. At inference, DEQ also spent up to 60 iterations where random depth peaked at 10.

## Beyond the four paradigms: what made random depth better, and what didn't

The results above point at one property: models whose state converges are the ones that extrapolate. So I tested five ideas that target convergence directly, on the same task, model, data streams and evaluation, three seeds each. Code: [`next_level_lab.py`](next_level_lab.py).

| Idea | What changes |
| --- | --- |
| **Stop on convergence** (evaluation only) | Instead of a fixed K, each sequence loops until its largest per-cell state change falls below 0.1%, with a cap of 64 loops. No learned gate. |
| **P1c, P3c: add a convergence term** | The P1 and P3 recipes, plus a penalty on the state change from one extra loop, plus a "progressive" loss (Bansal et al., 2022): from the detached final state, run 1 to 2K more loops without gradient, then one with gradient, and require the answer to still be right. |
| **P1+: a better retrofit** | P1 with K drawn from 1–6 each step, a 20× learning rate for the gate and fusion adapter, self-distillation from the same model at 2K loops to K loops, and the convergence term. |
| **P2j: random depth with an implicit gradient** | P2's random loop count and noise start, but backpropagation through only the last step (Jacobian-free, as in DEQ training), and a learned damping step s ← (1 − a)·s + a·Core(s). At inference: plain iteration vs Anderson acceleration. |
| **Several attempts** (evaluation only) | 1, 4 or 16 noise starts per input at K = 12, combined by per-cell majority vote or by keeping the most-converged attempt. |

P2 was retrained with its original seeds as a control, and it reproduced the published models exactly on all three seeds.

| Variant | In distribution, K = 16 | Best OOD (each seed's best K) | OOD, stopping on convergence | Loops used, gap 1 → 24 | State change at loop 16 |
| --- | --- | --- | --- | --- | --- |
| P1 Retrofit (from above) | 33% (15–48) | 12% (7–22) | – | – | 7 × 10⁻² |
| P1c Retrofit + convergence term | 0% | 2% (1–3) | 0% | 64 → 64 (cap) | 1 × 10⁻¹ |
| P1+ Better retrofit | 8% (0–21) | 2% (1–4) | 0% | 64 → 64 (cap) | 8 × 10⁻² |
| P3 Mid-training (from above) | 80% (46–100) | 24% (21–26) | – | – | 7 × 10⁻² |
| P3c Mid-training + convergence term | 74% (53–95) | 23% (21–24) | 0% | 64 → 64 (cap) | 7 × 10⁻² |
| P2 Random depth (from above) | 100% | **68% (60–75)** | 58% (51–65) | 8.5 → 33 | 6 × 10⁻⁶ |
| **P2j Random depth, implicit gradient** | 100% | 63% (58–66) | **64% (58–67)** | 13.5 → 37 | 3 × 10⁻⁴ |

![Beyond the four paradigms: OOD accuracy vs K for each family, and loops used when stopping on convergence (mean of 3 seeds)](results/next_level/next_level_summary.png)

What held up, and what didn't:

1. **A convergence term cannot add convergence to a fixed-depth recipe.** P1c, P1+ and P3c never settled: their state still changed by 7–13% per loop at loop 16, and every sequence ran to the 64-loop cap. The term made the retrofit worse (P1c collapsed to 0%; P1+ scored below plain P1) and made mid-training degrade faster past K = 10. I tried one term weight (1.0) and did not tune it, so this is a strong negative signal on this task, not a proof. But it agrees with the main results: convergence came from training with random depth, not from asking for it.
2. **Stopping on convergence works, but only on models that converge.** P2 used 8.5 loops on the easiest inputs and 33 on the hardest, with no gate and no tuning, and every in-distribution input was still solved. Its OOD accuracy under this rule (58%) is below the 68% from picking the best K in hindsight, a choice you cannot make at test time. On models that never settle, the rule simply runs to the cap.
3. **The implicit gradient trades peak accuracy for no overthinking.** P2j's best fixed-K score is lower than P2's, but its accuracy still rose at K = 24 (63%), while P2 peaked at K = 10 and declined. Stopped on convergence, P2j was the best variant overall (64%), The two split by difficulty. P2 is stronger just past the training range (100% vs 74% at gap 12, 73% vs 56% at gap 16). P2j is far stronger at the extremes: 50% and 39% at gaps 20 and 24, against 13% and 2% for P2. It learned a damping factor of about 0.57 in every seed, and its backward pass covers only one loop instead of four.
4. **Several attempts and Anderson acceleration added little.** For P2, 16 noise starts gave the same answer as one, which is what a single fixed point predicts. For P2j, a majority vote over 16 starts added about 3 points (50% → 53% at K = 12). Anderson acceleration cut iterations by about 15% on short gaps, but needed more on long ones (60 vs 46 at gap 24) with no accuracy gain.

The upshot: **train with random depth, then let the model stop when its state stops changing.** If inputs far harder than training are expected, the implicit-gradient variant is the safer choice. For inputs just past training, plain random depth is better. Fixes added to fixed-depth recipes did not help.

## Lessons for practitioners

If you want depth you can dial up at inference, train with variable depth and check that the state actually converges. The rest follows from that.

1. **Train with the loop counts you want to use, and more.** Every fixed-K recipe here (P1, P3's final phase, P4a's K = 8) lost accuracy on already-solved inputs once K ran well past its training depth, from 1.25× for the exit gate to about 3× for mid-training. Variable depth is what teaches a repeatable step.
2. **Measure convergence, not just accuracy at one K.** Plot the relative state change per loop. A model whose change keeps shrinking by orders of magnitude (P2 reached 10⁻⁵) can safely run more loops; one still changing by 10⁻² per loop at loop 16 is not converging to anything, and extra loops will move it somewhere new.
3. **Feed the input back in every loop.** Both variants that extrapolated (P2 and P4b) re-injected the input through an always-on adapter, though P4a did too and still degraded, so injection is necessary but not sufficient here. Gated injection that starts at zero preserves a retrofit's behaviour, but it starts closed, and under Adam it opens slowly.
4. **Give gates and loop embeddings their own learning rate.** Zero-initialised scalars move about one learning rate per Adam step. With a 2e-4 base rate and a short run, they barely leave zero.
5. **Treat a learned exit gate as a learned prior, not an oracle.** The toy gate learned how deep training usually went. Ouro adds a second stage that trains the gate against realised improvement; that stage is the part that would let it track difficulty.
6. **Check your KV-cache path before trusting any looped generation.** Last-loop caching is the right memory design, but it must be paired with a decoding path that gives earlier loops their context. A silent mismatch here poisons on-policy training data.
7. **Stop on convergence rather than at a fixed K, once the model converges.** It needs no gate and spends loops in proportion to difficulty. Check convergence first: on a model that never settles, the rule just runs to its cap.
8. **Don't expect a loss term to fix a fixed-depth recipe.** Adding a convergence penalty to the retrofit and mid-training recipes made them worse here. Change how depth is sampled during training instead.

## Limitations

These are toy-scale results; treat them as hypotheses to test at scale, not as conclusions about billion-parameter models.

- **Scale.** About 0.2M parameters, a synthetic task, a laptop CPU. Language modelling has no single "correct number of steps", and large models may find shortcuts a toy cannot.
- **One task family.** Fill-forward has a clean fixed point by construction, which favours fixed-point methods such as DEQ. Tasks without one (open-ended generation, search) may rank the paradigms differently.
- **Confounded design choices.** P2, P4a and P4b re-inject the input through a concatenation adapter; P1 and P3 use a gate that starts at zero, as their real-world counterparts do. Injection type and training recipe therefore change together.
- **Compute is not matched.** Training compute ranges from 0.8M (P1) to 16.0M (P4b) core-block passes × examples. Results are reported beside their compute, not normalised by it.
- **Simplified recipes.** P4a implements only Ouro's first training stage. P1 fine-tunes the core directly rather than through LoRA, and uses labels rather than an on-policy teacher, because the toy task is not generated token by token.
- **Untuned follow-ups.** The convergence term, damping and self-distillation in the "Beyond the four paradigms" section were each run at one setting. Their negative results hold for that setting on this task.
- **Seeds.** Three seeds per variant. Enough to separate the large effects reported here, not to rank variants whose numbers are close.
- **Experiment 1 is a single, very short run.** Fifteen optimizer steps on three prompts shows the failure mode, not the ceiling of the OPSD retrofit method.

## Taking this to real models

The toy claims can be tested at scale in three tiers, from one rented GPU to a small cluster; each tier answers a different question.

| Tier | Question it answers | Models | Hardware | Rough budget |
| --- | --- | --- | --- | --- |
| **A. Probe released looped models** (no training) | Do production looped models keep improving with more loops on harder inputs, and do their states converge? | [Huginn-0125](https://huggingface.co/tomg-group-umd/huginn-0125) (3.5B), [Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B), [Dory1.0-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16) | 1 GPU with 24 GB | Hours of inference per model |
| **B. Retrofit vs. mid-training at 0.5–1.5B** | Does variable-depth continued training (P3) beat a short fixed-K retrofit (P1) on the same base model? | Qwen2.5-0.5B / 1.5B, Llama-3.2-1B | 1 GPU with 40–80 GB | 50–200M training tokens per run |
| **C. Paradigms from scratch at 125–350M** | Do the toy rankings survive language-model pretraining at matched compute? | New models, one per paradigm | 8 × H100-class GPUs | About 15–20 GPU-hours per 125M run on 10B tokens (estimate below) |

**Tier A** is the cheapest and most informative first step. Sweep the loop count (Huginn takes a num_steps argument at generation and reports gains up to about 64 steps; Ouro exposes an early-exit threshold) on benchmarks where difficulty can be dialled: multi-digit addition by number of digits, maze solving by maze size, graph reachability by path length, then GSM8K and MATH-500. Record accuracy by difficulty × K and the relative state change per loop, the same two plots as the toy. Two practical notes: Huginn needs its own KV-cache class, because a standard cache lets later loops overwrite earlier ones (the same failure Experiment 1 hit), and vLLM does not yet support Ouro's adaptive exit, so that sweep runs in plain transformers.

**Tier B** reuses the Qwen lab in the repo with four changes: a separate learning rate (around 1e-2) for gates and loop embeddings; loop counts sampled per step (for example 1–6) instead of fixed at 3; a real dataset, general text first and task data second, following the two-phase curriculum of McLeish et al.; and a held-out set scored at every K. The comparison that matters is accuracy at K = 1, 3 and 6 for both recipes against the untouched base model, at equal training tokens.

**Tier C** needs a compute estimate. With the standard 6 × parameters × tokens rule and an average of 4 core passes covering about half the layers, a looped 125M model on 10B tokens costs roughly 2–3 × 10¹⁹ FLOPs. At about 40% utilisation of an H100 (roughly 4 × 10¹⁴ useful FLOP/s), that is 15–20 GPU-hours per run, so five paradigms × three seeds is on the order of 250–300 GPU-hours. Two engineering pieces are required at this tier: a KV cache with one entry per loop or a recompute path for decoding, and the second-stage gate training for P4a.

Whatever the tier, keep the toy's discipline: fix the data stream across variants, report training compute next to every number, and evaluate on difficulty levels beyond the training range.

## Reproduce it

Everything above runs on a laptop CPU from one repository: [github.com/ckallur/looped-transformers-lab](https://github.com/ckallur/looped-transformers-lab). It holds both labs, every log, the raw results as JSON and the figures.

| Command | What it does | Time on a laptop CPU |
| --- | --- | --- |
| `python looped_transformer_lab.py` | Experiment 1: toy mechanics checks, then the Qwen2.5-0.5B retrofit, export and reload | About 30 minutes, plus a 1 GB download |
| `python looped_paradigms_lab.py --seed 0` | Experiment 2: all five variants, one seed | About 1 hour |
| `python looped_paradigms_lab.py --only P2` | One variant | 5–30 minutes, depending on the variant |
| `python looped_paradigms_lab.py --replot` | Redraw the figures from saved results | Seconds |
| `python aggregate_seeds.py` | Mean and range across seeds | Seconds |
| `python next_level_lab.py --seed 0` | Beyond the four paradigms: P2 control, P1c, P3c, P1+, P2j, one seed | About 2–3 hours, mostly evaluation |
| `python next_level_lab.py --aggregate` | Table and figure across seeds for those runs | About a minute |

Requirements: Python 3.11, PyTorch 2.4 or later (for `nn.RMSNorm`), transformers, peft and matplotlib. On a GPU, Experiment 1 runs in bf16; on a CPU with under 4 GB free, keep the bf16 default. Two environment variables help on small machines: `LOOPED_LAB_SAVE_DIR` moves the 1 GB checkpoint to another drive, and `LOOPED_LAB_FP32=1` switches to fp32 when memory allows.

## References

- Geiping et al., [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://arxiv.org/abs/2502.05171), NeurIPS 2025 (Huginn-0125). Model card: [tomg-group-umd/huginn-0125](https://huggingface.co/tomg-group-umd/huginn-0125).
- NVIDIA, [Dory1.0-4B: A Looped Normalized-GPT](https://arxiv.org/html/2611.03998v1), 2026. Weights: [NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16).
- Thinking Machines Lab, [Introducing Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/), 2026; S. Raschka, [Inkling 2 Mini Base, a Looped Transformer](https://sebastianraschka.com/blog/2026/inkling-2-mini-base-looped-transformer.html).
- McLeish et al., [Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence](https://arxiv.org/abs/2511.07384v1), NeurIPS 2025.
- ByteDance Seed and collaborators, [Scaling Latent Reasoning via Looped Language Models](https://arxiv.org/abs/2510.25741v1) (Ouro / LoopLM), 2025. Weights: [ByteDance/Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B).
- Bae et al., Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA, 2024.
- Dehghani et al., Universal Transformers, ICLR 2019.
- Bai, Kolter and Koltun, Deep Equilibrium Models, NeurIPS 2019; Fung et al., JFB: Jacobian-Free Backpropagation for Implicit Networks, AAAI 2022.
- Bansal et al., End-to-end Algorithm Synthesis with Recurrent Networks: Logical Extrapolation Without Overthinking, NeurIPS 2022.
- On-policy self-distillation implementations: [Hugging Face TRL PR #5990](https://github.com/huggingface/trl/pull/5990), [verl PR #6909](https://github.com/verl-project/verl/pull/6909).
