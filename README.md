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

Write-up: **LinkedIn article** - _link added once published_.

## Headline result

![OOD accuracy vs test-time loops, mean and range over 3 seeds](results/paradigms_seeds.png)

<!-- SEED_TABLE -->

![Accuracy by gap length x test-time loops, seed 0](results/paradigms_accuracy_heatmaps.png)

![Summary: in-distribution and OOD accuracy, convergence, adaptive depth (seed 0)](results/paradigms_summary.png)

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

python looped_transformer_lab.py                     # Experiment 1 (~30 min on CPU + ~1 GB model download)
```

Experiment 1 environment variables: `LOOPED_LAB_SAVE_DIR` (where the ~1 GB merged checkpoint goes) and
`LOOPED_LAB_FP32=1` (fp32 on CPU; needs ~4 GB free RAM for teacher + student). bf16 is the default.

## Repository layout

```
looped_transformer_lab.py      Experiment 1: toy mechanics checks + Qwen2.5-0.5B OPSD retrofit, export, reload
looped_paradigms_lab.py        Experiment 2: the five variants, evaluation grid, figures
aggregate_seeds.py             Mean / range across seeds, seed figure
results/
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
