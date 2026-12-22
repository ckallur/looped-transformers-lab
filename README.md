# Looped Transformers Lab

Two small, reproducible experiments on **looped (recurrent-depth) transformers**: models that reuse one block of
layers K times per token, so depth becomes an inference-time setting.

1. **Experiment 1: retrofit a real model.** Loop layers 8-15 of Qwen2.5-0.5B-Instruct and adapt them with on-policy
   self-distillation (LoRA + a zero-init fusion gate + loop embeddings), then merge, export, reload and probe.
2. **Experiment 2: four training paradigms, head-to-head.** One ~0.2M-parameter model, one task where the required depth
   grows linearly with difficulty, five training recipes:

| Variant | Paradigm | Real-world counterpart |
| --- | --- | --- |
| P1 | Post-hoc retrofit (train dense, then loop at K = 3) | OPSD retrofits, Relaxed Recursive Transformers |
| P2 | Random-depth pretraining (random K every step, noise init, truncated BPTT) | Huginn-0125, Dory1.0-4B |
| P3 | Loop-aware mid-training (dense, then K ~ 1..5 at 1:2:6:2:1, then K = 3) | Inkling 2 Mini, Retrofitted Recurrence |
| P4a | Adaptive depth with a learned exit gate (Ouro stage-I objective) | Ouro / LoopLM, Universal Transformers (ACT) |
| P4b | Adaptive depth by fixed-point solving (DEQ, Jacobian-free backprop) | Deep Equilibrium Models |

> **Toy-scale caveat.** Experiment 2 uses a ~0.2M-parameter model on a synthetic task, trained on a laptop CPU.
> Treat the results as hypotheses to test at scale, not as claims about billion-parameter models.

Write-up: [ARTICLE.md](ARTICLE.md) (full article with all results); LinkedIn version - _link added once published_.

## Headline result

![OOD accuracy vs test-time loops, mean and range over 3 seeds](results/paradigms_seeds.png)

Exact-sequence accuracy, mean over seeds 0-2 with the (min-max) range. In-dist = gaps 1-8 (the training range); OOD = gaps 10-24. Best OOD takes each seed's own best K. State change = relative change of the core state at loop 16, median over seeds. Compute = training core-block passes x examples.

| Variant | In-dist, K=3 | In-dist, K=16 | Best OOD (K per seed) | State change at loop 16 | Compute |
| --- | --- | --- | --- | --- | --- |
| P1 Retrofit (dense -> loop K=3) | 100.0 (100-100) | 32.6 (15-48) | 11.9 (7-22) (K=6/8/12) | 6.8e-02 | 0.8M |
| P2 From scratch, random depth | 100.0 (100-100) | 100.0 (100-100) | 68.2 (60-75) (K=10/10/8) | 6.1e-06 | 2.6M |
| P3 Loop-aware mid-training | 100.0 (100-100) | 79.7 (46-100) | 24.1 (21-26) (K=8/16/24) | 6.6e-02 | 1.3M |
| P4a Learned exit gate (Ouro-style) | 100.0 (100-100) | 19.2 (0-46) | 30.4 (21-41) (K=10/10/8) | 2.8e-02 | 5.1M |
| P4b Deep equilibrium (DEQ) | 33.4 (20-40) | 86.0 (82-90) | 22.6 (13-39) (K=24/24/24) | 1.2e-02 | 16.0M |

P4b solved to convergence (up to 60 iterations), mean over seeds: 100% exact on every gap up to 10, then 96.2% (gap 12), 86.2% (16), 73.9% (20) and 50.1% (24; seeds 24.8 / 53.5 / 72.1). Iterations grow from 14.7 (gap 1) to the 60 cap by gap 12.
P4a farthest-cell exit loop: 4.7 at gap 1 vs 6.3 at gap 24, so the learned gate barely tracks difficulty.

Per-seed figures: `results/paradigms_*_seed1.png`, `results/paradigms_*_seed2.png`; aggregated numbers: `results/seed_summary.json`; logs: `results/logs/`.

![Accuracy by gap length x test-time loops, seed 0](results/paradigms_accuracy_heatmaps.png)

![Summary: in-distribution and OOD accuracy, convergence, adaptive depth (seed 0)](results/paradigms_summary.png)

## Beyond the four paradigms (`next_level_lab.py`)

Follow-up experiments that target convergence directly, on the same task, model, data streams and evaluation (3 seeds).
P2 is retrained as a control and reproduces the published models exactly on every seed.

- **Stop on convergence** (eval only): loop each sequence until its largest per-cell state change is < 0.1% (cap 64).
- **P1c / P3c**: the P1 / P3 recipes + a convergence term (one-step fixed-point penalty + progressive loss, Bansal et al. 2022).
- **P1+**: retrofit with K ~ U{1..6}, 20x gate/fusion learning rate, self-distillation from 2K to K loops, + the term.
- **P2j**: random depth with a one-step implicit (Jacobian-free) gradient and a learned damping step; plain vs Anderson solving.
- **Several attempts** (eval only): 1 / 4 / 16 noise starts at K = 12, majority vote or most-converged attempt.

| Variant | In-dist, K=16 | Best OOD | OOD, stop on convergence | Loops, gap 1 -> 24 | State change, loop 16 | Compute |
| --- | --- | --- | --- | --- | --- | --- |
| P1 Retrofit (published) | 32.6 (15-48) | 11.9 (7-22) | - | - | 6.8e-02 | 0.8M |
| P1c Retrofit + convergence term | 0.0 (0-0) | 2.3 (1-3) | 0.0 | 64 -> 64 (cap) | 1.3e-01 | 1.4M |
| P1+ Better retrofit | 7.5 (0-21) | 1.9 (1-4) | 0.1 | 64 -> 64 (cap) | 7.7e-02 | 1.8M |
| P3 Mid-training (published) | 79.7 (46-100) | 24.1 (21-26) | - | - | 6.6e-02 | 1.3M |
| P3c Mid-training + convergence term | 74.1 (53-95) | 22.6 (21-24) | 0.0 | 64 -> 64 (cap) | 6.5e-02 | 3.0M |
| P2 Random depth (published) | 100.0 | **68.2 (60-75)** | 57.5 (51-65) | 8.5 -> 32.7 | 6.1e-06 | 2.6M |
| P2j Random depth, implicit gradient | 100.0 | 62.8 (58-66) | **63.7 (58-67)** | 13.5 -> 37.0 | 3.4e-04 | 3.2M |

![Beyond the four paradigms, mean over 3 seeds](results/next_level/next_level_summary.png)

- A convergence term does not make a fixed-depth recipe converge: P1c, P1+ and P3c never settle (every sequence hits
  the 64-loop cap), and the term hurts accuracy. One untuned term weight (1.0).
- Stopping on convergence works on models that converge: P2 spends 8.5 loops on easy inputs and 33 on hard ones, no gate.
- P2j does not overthink (still rising at K = 24) and is far stronger at the extremes: stopped on convergence, 50% / 39%
  at gaps 20 / 24 vs 13% / 2% for P2. P2 is stronger just past training (gap 12: 100% vs 74%; gap 16: 73% vs 56%).
  Learned damping about 0.57 in every seed.
- 16 attempts add nothing for P2 (one fixed point) and about 3 points for P2j; Anderson acceleration saves about 15% of
  iterations on short gaps, costs more on long ones, and does not change accuracy.

Full output: `results/next_level/next_level_summary.md`; per-seed JSON and logs in `results/next_level/`.

## The task (Experiment 2)

```
input   A . . . C . . D . . . . .     markers carry one of 8 values; "." is blank
target  A A A A C C C D D D D D D     every cell outputs its nearest marker to the LEFT
```

Attention is causal-local (each cell sees only its left neighbour and itself), so a value moves one cell per layer and
a gap of g cells needs about g/2 loops of the 2-block core. Training gaps are 1-8; evaluation goes to 24. The metric
is exact-sequence accuracy (all 48 cells right).

An earlier task, pointer chasing over a random permutation, turned out to be a poor depth test: with global attention
a model can square the permutation in parallel, so one pass already scored 100%. A depth benchmark must make the
number of *sequential* steps grow with difficulty and must not announce the difficulty with a token.

## Quick start

```bash
git clone https://github.com/ckallur/looped-transformers-lab.git
cd looped-transformers-lab
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt                      # CPU wheels are fine

python looped_paradigms_lab.py --quick               # ~10-15 min smoke test (accuracies not meaningful)
python looped_paradigms_lab.py --seed 0              # Experiment 2, all five variants (~1 h on a laptop CPU)
python looped_paradigms_lab.py --seed 1              # more seeds -> results/paradigms_results_seed1.json
python looped_paradigms_lab.py --only P2             # a single variant
python looped_paradigms_lab.py --replot              # redraw figures from results/paradigms_results.json
python aggregate_seeds.py                            # mean and range across seeds -> results/paradigms_seeds.png

python next_level_lab.py --seed 0                    # follow-up experiments, one seed (~2-3 h, mostly evaluation)
python next_level_lab.py --aggregate                 # table + figure across seeds -> results/next_level/

python looped_transformer_lab.py                     # Experiment 1 (~30 min on CPU + ~1 GB model download)
```

Experiment 1 environment variables: `LOOPED_LAB_SAVE_DIR` (where the ~1 GB merged checkpoint goes) and
`LOOPED_LAB_FP32=1` (fp32 on CPU; needs ~4 GB free RAM for teacher + student). bf16 is the default.

## Repository layout

```
looped_transformer_lab.py      Experiment 1: toy mechanics checks + Qwen2.5-0.5B OPSD retrofit, export, reload
looped_paradigms_lab.py        Experiment 2: the five variants, evaluation grid, figures
aggregate_seeds.py             Mean / range across seeds, seed figure
next_level_lab.py              Follow-ups: stop on convergence, convergence term, better retrofit, implicit-gradient random depth
results/
  next_level/                  Follow-up results: per-seed JSON, logs, summary table, JSON and figure
  paradigms_results*.json      Raw accuracy grids, convergence curves, exit / DEQ statistics per seed
  paradigms_*.png              Figures
  seed_summary.json            Aggregated numbers used in the write-up
  experiment1/                 Experiment 1 log and before/after trajectory plots
  logs/                        Full training logs per seed
```

## Implementation notes worth knowing

- **Last-loop KV caching needs a matching decode path.** If only the final loop reads the cache, earlier loops see no
  context during token-by-token decoding. `LoopedCoreWrapper` refuses cached incremental decoding; generation uses
  `use_cache=False`. Huginn ships its own cache class for the same reason.
- **Zero-init gates open slowly under Adam** (about one learning rate per step). Give gates and loop embeddings their
  own, larger learning rate.
- **Truncated BPTT + a zero gate starves the prelude**: with the gate at 0, layers before the loop get exactly zero
  gradient until the gate opens (Step 1 of Experiment 1 prints this).
- **Compute the distillation loss in fp32**: a 151k-way softmax in bf16 loses the tail mass JSD is meant to match.

## Limitations

Toy scale; one task family with a clean fixed point (which favours DEQ); injection type is confounded with recipe
(P2/P4 use a concat adapter, P1/P3 a zero-init gate, as their real-world counterparts do); training compute is not
matched across variants and is reported beside every result; P4a implements only Ouro's first training stage;
Experiment 1 is a single 15-step run that shows a failure mode, not the ceiling of OPSD retrofits.

## References

- Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* (Huginn-0125), arXiv:2502.05171
- NVIDIA, *Dory1.0-4B: A Looped Normalized-GPT*, arXiv:2611.03998
- Thinking Machines Lab, *Introducing Inkling 2 Mini* (2026)
- McLeish et al., *Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence*, arXiv:2511.07384
- *Scaling Latent Reasoning via Looped Language Models* (Ouro / LoopLM), arXiv:2510.25741
- Bae et al., *Relaxed Recursive Transformers* (2024); Dehghani et al., *Universal Transformers* (ICLR 2019)
- Bai, Kolter & Koltun, *Deep Equilibrium Models* (NeurIPS 2019); Fung et al., *JFB* (AAAI 2022)
- Bansal et al., *End-to-end Algorithm Synthesis with Recurrent Networks* (NeurIPS 2022)

MIT License.
