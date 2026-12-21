"""
Looped Transformer Paradigms Lab
================================

Four ways to get a looped (recurrent-depth) transformer, trained head-to-head at toy scale on CPU
on ONE shared architecture and ONE task where depth genuinely matters.

  P1  Post-hoc retrofit           Train a normal model, then loop its middle block and adapt briefly with
                                  only the core + a zero-init fusion gate trainable.
                                  (FermiSense-style OPSD retrofit; Relaxed Recursive Transformers, Bae et al. 2024;
                                  your looped_transformer_lab.py Step 3.)
  P2  Pretrain from scratch,      Loop count r is RANDOM every step (log-normal Poisson), input re-injected every
      randomized depth            loop via a concat adapter, state starts from noise, truncated BPTT.
                                  (Huginn-0125, Geiping et al. 2025; NVIDIA Dory1.0-4B elastic depth.)
  P3  Loop-aware mid-training     Pretrain non-looped, then switch the loop on mid-training behind a gate that
                                  starts closed, sampling 1..5 passes in a 1:2:6:2:1 ratio, then post-train at 3.
                                  (Thinking Machines Inkling 2 Mini; McLeish et al. 2025 "Retrofitted Recurrence".)
  P4a Adaptive halting            Loop with a learned per-token exit gate; loss is the exit-weighted CE over all
      (learned exit)              loops minus an entropy bonus. At inference, exit when the exit CDF crosses 0.5.
                                  (Ouro/LoopLM stage-I objective; spiritual heir of Universal Transformers' ACT.)
  P4b Deep equilibrium (DEQ)      Iterate to a fixed point z* = T(z*, x) without gradients, then backprop through
                                  one extra step (Jacobian-free backprop). Depth = "until converged".
                                  (Bai, Kolter & Koltun 2019; Fung et al. 2022.)

TASK - fill-forward over gaps:  input  [A . . . C . . D . . . . . ]  (markers with values, blanks between),
                                target  [A A A A C C C D D D D D D]  (each blank takes its nearest LEFT marker).
Attention is local, so a value travels ~1 cell per layer: a fixed-depth model runs out of reach on long gaps,
while a looped model can buy more reach at test time IF it learned the local rule rather than a depth-specific trick.
Train on gaps 1..8, evaluate gaps up to 24 (10..24 are out-of-distribution) at many loop counts K.

Run:  python looped_paradigms_lab.py            (~1 hour on a laptop CPU; outputs go to results/)
      python looped_paradigms_lab.py --quick    (smoke test, ~5 min; accuracies stay near 0)
      python looped_paradigms_lab.py --only P2  (a single paradigm)
"""
import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


# ==============================================================================
# TASK
# ==============================================================================

N_VALUES = 8                 # marker values A..H
BLANK = N_VALUES             # token id for an empty cell
VOCAB = N_VALUES + 1
SEQ_LEN = 48
ATTN_WINDOW = 1              # each attention layer sees only (left neighbour, self)
TRAIN_GAPS = (1, 8)
EVAL_GAPS = [1, 2, 4, 6, 8, 10, 12, 16, 20, 24]
EVAL_LOOPS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24]
N_CLASSES = N_VALUES


def make_batch(batch_size: int, gen: torch.Generator, gap: int | None = None):
    """Fill-forward: markers carry a value, blanks must output the value of the nearest marker to their LEFT.

    Training: each gap length ~ U[1, 8]. Evaluation: every gap exactly `gap` cells.
    Attention only sees (left neighbour, self), so a value moves 1 cell per layer: a gap of g needs ~g layer
    applications, i.e. depth scales LINEARLY with difficulty and cannot be shortcut by pointer doubling.
    """
    max_segs = SEQ_LEN
    if gap is None:
        gaps = torch.randint(TRAIN_GAPS[0], TRAIN_GAPS[1] + 1, (batch_size, max_segs), generator=gen)
    else:
        gaps = torch.full((batch_size, max_segs), gap)
    starts = torch.cat([torch.zeros(batch_size, 1, dtype=torch.long), (gaps + 1).cumsum(1)[:, :-1]], dim=1)
    vals = torch.randint(0, N_VALUES, (batch_size, max_segs), generator=gen)
    valid = starts < SEQ_LEN
    x = torch.full((batch_size, SEQ_LEN + 1), BLANK)  # +1 column absorbs out-of-range scatters
    x.scatter_(1, torch.where(valid, starts, SEQ_LEN), torch.where(valid, vals, BLANK))
    x = x[:, :SEQ_LEN]
    seg_id = (x != BLANK).long().cumsum(1) - 1  # index of the segment each cell belongs to
    y = vals.gather(1, seg_id)
    return x, y


# ==============================================================================
# SHARED ARCHITECTURE: prelude -> looped core -> coda  (same parameter layout for all paradigms)
# ==============================================================================

class Block(nn.Module):
    """Pre-norm transformer block with causal-local attention: position i attends to i-ATTN_WINDOW..i."""

    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.ln1 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.ln2 = nn.RMSNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d, bias=False), nn.GELU(), nn.Linear(4 * d, d, bias=False))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.n_heads, C // self.n_heads).permute(2, 0, 3, 1, 4)
        idx = torch.arange(T, device=x.device)
        diff = idx[:, None] - idx[None, :]
        band = (diff >= 0) & (diff <= ATTN_WINDOW)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=band).transpose(1, 2).reshape(B, T, C)
        x = x + self.out(a)
        return x + self.mlp(self.ln2(x))


class LoopedModel(nn.Module):
    def __init__(self, d=64, n_heads=2, n_pre=1, n_core=2, n_coda=1, injection="gate", exit_gate=False):
        super().__init__()
        self.injection = injection
        self.tok = nn.Embedding(VOCAB, d)
        self.prelude = nn.ModuleList([Block(d, n_heads) for _ in range(n_pre)])
        self.core = nn.ModuleList([Block(d, n_heads) for _ in range(n_core)])
        self.coda = nn.ModuleList([Block(d, n_heads) for _ in range(n_coda)])
        if injection == "concat":
            # Huginn-style: every loop sees [state ; h0] through a learned adapter. Always "on".
            self.adapter = nn.Linear(2 * d, d, bias=False)
        else:
            # Retrofit/mid-training style: function-preserving at init (gate = 0 -> identical to the dense model).
            self.fusion_proj = nn.Linear(d, d, bias=False)
            self.fusion_gate = nn.Parameter(torch.zeros(1))
        self.ln_f = nn.RMSNorm(d)
        self.head = nn.Linear(d, N_CLASSES, bias=False)
        self.exit_head = nn.Linear(d, 1) if exit_gate else None

    def encode(self, x):
        h = self.tok(x)  # no position embedding: the rule is translation-invariant
        for b in self.prelude:
            h = b(h)
        return h

    def core_step(self, state, h0, k: int):
        if self.injection == "concat":
            state = self.adapter(torch.cat([state, h0], dim=-1))
        elif k > 0:
            state = state + self.fusion_gate * self.fusion_proj(h0)
        for b in self.core:
            state = b(state)
        return state

    def decode(self, state):
        for b in self.coda:
            state = b(state)
        return self.head(self.ln_f(state))

    def exit_prob(self, state):
        return torch.sigmoid(self.exit_head(self.ln_f(state))).squeeze(-1)

    def forward(self, x, K: int, grad_last: int | None = None, init: str = "h0", return_all: bool = False):
        outer_grad = torch.is_grad_enabled()
        h0 = self.encode(x)
        state = torch.randn_like(h0) if init == "noise" else h0
        states = []
        for k in range(K):
            track = grad_last is None or k >= K - grad_last
            with torch.set_grad_enabled(outer_grad and track):
                state = self.core_step(state, h0, k)
            if grad_last is not None and k == K - grad_last - 1:
                state = state.detach()
            if return_all:
                states.append(state)
        if return_all:
            return states
        return self.decode(state)


def ce(logits, y):
    return F.cross_entropy(logits.reshape(-1, N_CLASSES), y.reshape(-1))


def make_optimizer(params, lr):
    return torch.optim.AdamW(params, lr=lr, weight_decay=0.01, betas=(0.9, 0.98))


def exact(logits, y):
    return (logits.argmax(-1) == y).all(-1).float().mean().item()


def distance_to_marker(x):
    """Cells since the most recent marker (0 on the marker itself)."""
    idx = torch.arange(x.shape[1]).expand_as(x)
    last = torch.where(x != BLANK, idx, torch.zeros_like(idx)).cummax(dim=1).values
    return idx - last


def cosine_lr(opt, base_lr, step, total, warmup=100):
    lr = base_lr * min(1.0, (step + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(step, total) / total))
    for g in opt.param_groups:
        g["lr"] = lr * g.get("lr_scale", 1.0)


class Meter:
    """Tracks loss and a compute proxy: core-block applications x examples."""

    def __init__(self, name):
        self.name, self.core_apps, self.log = name, 0, []

    def add(self, step, loss, loops, batch, n_core):
        self.core_apps += loops * batch * n_core
        if step % 250 == 0:
            self.log.append((step, loss))
            print(f"  [{self.name}] step {step:>5} | loss {loss:.4f} | loops this step {loops:>2}")


# ==============================================================================
# THE FOUR PARADIGMS
# ==============================================================================

def train_p1_retrofit(steps, batch, lr, gen, dense_frac=0.85, retrofit_loops=3):
    """P1: dense pretraining (K=1), then a SHORT retrofit with everything frozen except core + fusion gate."""
    m = LoopedModel(injection="gate")
    meter = Meter("P1 retrofit")
    dense_steps = int(steps * dense_frac)

    opt = make_optimizer(m.parameters(), lr)
    for step in range(dense_steps):
        cosine_lr(opt, lr, step, dense_steps)
        x, y = make_batch(batch, gen)
        loss = ce(m(x, K=1), y)
        opt.zero_grad(); loss.backward(); opt.step()
        meter.add(step, loss.item(), 1, batch, len(m.core))
    dense_snapshot = copy.deepcopy(m)

    # Retrofit: freeze the base, adapt only the looped core + fusion (the toy analogue of LoRA-on-core + gate).
    for p in m.parameters():
        p.requires_grad = False
    trainable = list(m.core.parameters()) + [m.fusion_gate, m.fusion_proj.weight]
    for p in trainable:
        p.requires_grad = True
    opt = make_optimizer(trainable, lr * 0.5)
    adapt_steps = steps - dense_steps
    for step in range(adapt_steps):
        cosine_lr(opt, lr * 0.5, step, adapt_steps, warmup=20)
        x, y = make_batch(batch, gen)
        loss = ce(m(x, K=retrofit_loops), y)
        opt.zero_grad(); loss.backward(); opt.step()
        meter.add(dense_steps + step, loss.item(), retrofit_loops, batch, len(m.core))
    for p in m.parameters():
        p.requires_grad = True
    m.train_loops = [retrofit_loops]
    return m, meter, dense_snapshot


def sample_huginn_loops(gen, mean=4.0, sigma=0.5, lo=1, hi=12):
    """Huginn: r ~ Poisson(tau), tau ~ LogNormal(log(mean) - sigma^2/2, sigma). Heavy right tail."""
    tau = math.exp(torch.randn(1, generator=gen).item() * sigma + math.log(mean) - sigma**2 / 2)
    r = int(torch.poisson(torch.tensor([tau]), generator=gen).item())
    return max(lo, min(hi, r))


def train_p2_random_depth(steps, batch, lr, gen, bptt=4):
    """P2: from scratch, random loop count every step, noise-initialised state, truncated BPTT."""
    m = LoopedModel(injection="concat")
    meter = Meter("P2 random-depth")
    opt = make_optimizer(m.parameters(), lr)
    seen = []
    for step in range(steps):
        cosine_lr(opt, lr, step, steps)
        r = sample_huginn_loops(gen)
        seen.append(r)
        x, y = make_batch(batch, gen)
        loss = ce(m(x, K=r, grad_last=bptt, init="noise"), y)
        opt.zero_grad(); loss.backward(); opt.step()
        meter.add(step, loss.item(), r, batch, len(m.core))
    m.train_loops = sorted(set(seen))
    m.init = "noise"
    return m, meter


def train_p3_midtrain(steps, batch, lr, gen, pretrain_frac=0.5, post_frac=0.1):
    """P3: pretrain non-looped, then mid-train with loops ~ {1..5} @ 1:2:6:2:1, then post-train at K=3."""
    m = LoopedModel(injection="gate")
    meter = Meter("P3 mid-train")
    opt = make_optimizer(m.parameters(), lr)
    pre, post = int(steps * pretrain_frac), int(steps * post_frac)
    loop_choices, loop_weights = torch.tensor([1, 2, 3, 4, 5]), torch.tensor([1.0, 2, 6, 2, 1])
    for step in range(steps):
        cosine_lr(opt, lr, step, steps)
        if step < pre:
            K = 1
        elif step < steps - post:
            K = int(loop_choices[torch.multinomial(loop_weights, 1, generator=gen)])
        else:
            K = 3
        x, y = make_batch(batch, gen)
        loss = ce(m(x, K=K), y)
        opt.zero_grad(); loss.backward(); opt.step()
        meter.add(step, loss.item(), K, batch, len(m.core))
    m.train_loops = [1, 2, 3, 4, 5]
    return m, meter


def train_p4a_exit_gate(steps, batch, lr, gen, k_max=8, beta=0.05):
    """P4a: Ouro-style. p(exit at k) = lam_k * prod_{j<k}(1 - lam_j); loss = sum_k p_k CE_k - beta * H(p)."""
    m = LoopedModel(injection="concat", exit_gate=True)
    meter = Meter("P4a exit-gate")
    opt = make_optimizer(m.parameters(), lr)
    for step in range(steps):
        cosine_lr(opt, lr, step, steps)
        x, y = make_batch(batch, gen)
        states = m(x, K=k_max, return_all=True)
        ce_k = torch.stack(
            [F.cross_entropy(m.decode(s).transpose(1, 2), y, reduction="none") for s in states], dim=0
        )  # [K, B, N]
        p_exit = exit_distribution(m, states)  # [K, B, N]
        entropy = -(p_exit * p_exit.clamp_min(1e-9).log()).sum(0)
        loss = ((p_exit * ce_k).sum(0) - beta * entropy).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        meter.add(step, loss.item(), k_max, batch, len(m.core))
    m.train_loops = list(range(1, k_max + 1))
    return m, meter


def exit_distribution(m, states):
    lam = torch.stack([m.exit_prob(s) for s in states], dim=0)  # [K, B, N]
    lam = torch.cat([lam[:-1], torch.ones_like(lam[-1:])], dim=0)  # must exit by the last loop
    survive = torch.cumprod(torch.cat([torch.ones_like(lam[:1]), 1 - lam[:-1]], dim=0), dim=0)
    return lam * survive


def deq_solve(m, x, max_iter=30, tol=1e-3):
    """Fixed-point iteration with no grad. Returns z*, h0 and iterations used."""
    h0 = m.encode(x)
    z = h0
    with torch.no_grad():
        for it in range(1, max_iter + 1):
            z_next = m.core_step(z, h0.detach(), 1)
            rel = ((z_next - z).norm(dim=-1) / z.norm(dim=-1).clamp_min(1e-6)).max().item()
            z = z_next
            if rel < tol:
                break
    return z, h0, it


def train_p4b_deq(steps, batch, lr, gen, max_iter=24, tol=1e-3):
    """P4b: DEQ with Jacobian-free backprop: solve without grad, then ONE differentiable step from z*."""
    m = LoopedModel(injection="concat")
    meter = Meter("P4b DEQ")
    opt = make_optimizer(m.parameters(), lr)
    for step in range(steps):
        cosine_lr(opt, lr, step, steps)
        x, y = make_batch(batch, gen)
        z_star, h0, iters = deq_solve(m, x, max_iter=max_iter, tol=tol)
        z = m.core_step(z_star.detach(), h0, 1)  # gradient flows into core + adapter + prelude (via h0)
        loss = ce(m.decode(z), y)
        opt.zero_grad(); loss.backward(); opt.step()
        meter.add(step, loss.item(), iters + 1, batch, len(m.core))
    m.train_loops = list(range(1, max_iter + 1))
    return m, meter


# ==============================================================================
# EVALUATION
# ==============================================================================

@torch.no_grad()
def eval_grid(m, kind: str, gen, n=512):
    """acc[g_idx, K_idx] = exact-sequence accuracy (all cells right); for DEQ, K = solver iterations."""
    m.eval()
    acc = np.zeros((len(EVAL_GAPS), len(EVAL_LOOPS)))
    init = getattr(m, "init", "h0")
    for hi, h in enumerate(EVAL_GAPS):
        x, y = make_batch(n, gen, gap=h)
        if kind == "deq":
            h0 = m.encode(x)
            z, k_done = h0, 0
            for ki, K in enumerate(EVAL_LOOPS):
                while k_done < K:
                    z = m.core_step(z, h0, 1)
                    k_done += 1
                acc[hi, ki] = exact(m.decode(z), y)
        else:
            states = m(x, K=max(EVAL_LOOPS), init=init, return_all=True)
            for ki, K in enumerate(EVAL_LOOPS):
                acc[hi, ki] = exact(m.decode(states[K - 1]), y)
    m.train()
    return acc


@torch.no_grad()
def convergence_curve(m, kind: str, gen, n=256, K=16):
    """Mean ||s_k - s_{k-1}|| / ||s_{k-1}|| per loop, on in-distribution gaps (same metric as lab Step 2)."""
    m.eval()
    x, _ = make_batch(n, gen)
    if kind == "deq":
        h0 = m.encode(x)
        states, z = [h0], h0
        for _ in range(K):
            z = m.core_step(z, h0, 1)
            states.append(z)
    else:
        h0 = m.encode(x)
        states = [torch.randn_like(h0) if getattr(m, "init", "h0") == "noise" else h0]
        states += m(x, K=K, init=getattr(m, "init", "h0"), return_all=True)
    rel = [((b - a).norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-6)).mean().item() for a, b in zip(states[:-1], states[1:])]
    m.train()
    return rel


@torch.no_grad()
def adaptive_exit_eval(m, gen, n=512, k_max=24, threshold=0.5):
    """P4a at inference: each slot exits at the first loop whose exit-CDF >= threshold."""
    m.eval()
    out = {"gaps": [], "mean_exit": [], "far_exit": [], "acc": []}
    for h in EVAL_GAPS:
        x, y = make_batch(n, gen, gap=h)
        states = m(x, K=k_max, return_all=True)
        p = exit_distribution(m, states)
        cdf = p.cumsum(0)
        exit_k = (cdf < threshold).sum(0).clamp(max=k_max - 1)  # [B, N], 0-based loop index
        preds = torch.stack([m.decode(s).argmax(-1) for s in states], 0)  # [K, B, N]
        chosen = preds.gather(0, exit_k[None]).squeeze(0)
        out["gaps"].append(h)
        out["mean_exit"].append((exit_k + 1).float().mean().item())
        out["acc"].append((chosen == y).all(-1).float().mean().item())
        far = distance_to_marker(x) == h  # the cells that need the most propagation
        out["far_exit"].append((exit_k + 1)[far].float().mean().item())
    m.train()
    return out


@torch.no_grad()
def deq_iters_eval(m, gen, n=512, max_iter=60, tol=1e-3):
    m.eval()
    res = {"gaps": [], "iters": [], "acc": []}
    for h in EVAL_GAPS:
        x, y = make_batch(n, gen, gap=h)
        z, _, it = deq_solve(m, x, max_iter=max_iter, tol=tol)
        res["gaps"].append(h)
        res["iters"].append(it)
        res["acc"].append(exact(m.decode(z), y))
    m.train()
    return res


# ==============================================================================
# PLOTTING  (palette: validated categorical slots 1-5 in fixed order; blue sequential ramp for heatmaps)
# ==============================================================================

COLORS = {"P1": "#257de0", "P2": "#f47230", "P3": "#00b894", "P4a": "#f2a600", "P4b": "#ee7fac"}
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f7fbff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def style_axis(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_heatmaps(results, path):
    names = list(results)
    fig, axes = plt.subplots(1, len(names), figsize=(4.0 * len(names), 4.2), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, name in zip(axes, names):
        r = results[name]
        im = ax.imshow(r["acc"], cmap=SEQ_BLUE, vmin=0, vmax=1, origin="lower", aspect="auto")
        ax.set_title(r["label"], fontsize=10, color=TEXT)
        ax.set_xticks(range(len(EVAL_LOOPS)), EVAL_LOOPS, fontsize=8, color=TEXT2)
        ax.set_yticks(range(len(EVAL_GAPS)), EVAL_GAPS, fontsize=8, color=TEXT2)
        ax.set_xlabel("Test-time loops K" if name != "P4b" else "Solver iterations", fontsize=9, color=TEXT2)
        ax.axhline(EVAL_GAPS.index(TRAIN_GAPS[1]) + 0.5, color="white", linewidth=2)  # above the line = OOD gaps
        for hi in range(len(EVAL_GAPS)):
            for ki in range(len(EVAL_LOOPS)):
                v = r["acc"][hi, ki]
                ax.text(ki, hi, f"{v * 100:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if v > 0.55 else TEXT)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("Gap length g  (rows above white line are OOD)", fontsize=9, color=TEXT2)
    cb = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01)
    cb.set_label("Exact-sequence accuracy", fontsize=9, color=TEXT2)
    cb.outline.set_visible(False)
    fig.suptitle("Exact-sequence accuracy by gap length x test-time depth (numbers are %)", fontsize=12, color=TEXT, x=0.01, ha="left")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_summary(results, exit_res, deq_res, path):
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.4))
    in_rows = [i for i, h in enumerate(EVAL_GAPS) if h <= TRAIN_GAPS[1]]
    ood_rows = [i for i, h in enumerate(EVAL_GAPS) if h > TRAIN_GAPS[1]]

    for ax, rows, title in ((axes[0], in_rows, "In-distribution gaps (1-8)"), (axes[1], ood_rows, "OOD gaps (10-24)")):
        for name, r in results.items():
            ys = r["acc"][rows].mean(0)
            ax.plot(EVAL_LOOPS, ys, color=COLORS[name], linewidth=2, marker="o", markersize=5, label=r["label"])
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("Test-time loops K", fontsize=9, color=TEXT2)
        ax.set_ylabel("Exact-sequence accuracy", fontsize=9, color=TEXT2)
        ax.set_ylim(0, 1.02)
        ax.set_xscale("log", base=2)
        ax.set_xticks(EVAL_LOOPS, EVAL_LOOPS)
        style_axis(ax)
    axes[1].legend(fontsize=7.5, frameon=False, loc="upper left")

    ax = axes[2]
    for name, r in results.items():
        ax.plot(range(1, len(r["conv"]) + 1), r["conv"], color=COLORS[name], linewidth=2, marker="o", markersize=4,
                label=name)
    ax.set_yscale("log")
    ax.set_title("Fixed-point contraction ||s_k - s_k-1|| / ||s_k-1||", fontsize=10, color=TEXT, loc="left")
    ax.set_xlabel("Loop k", fontsize=9, color=TEXT2)
    style_axis(ax)
    ax.legend(fontsize=7.5, frameon=False)

    ax = axes[3]
    ax.plot(exit_res["gaps"], exit_res["far_exit"], color=COLORS["P4a"], linewidth=2, marker="o", markersize=5,
            label="P4a exit loop (farthest cell in each gap)")
    ax.plot(deq_res["gaps"], deq_res["iters"], color=COLORS["P4b"], linewidth=2, marker="s", markersize=5,
            label="P4b DEQ solver iterations")
    ax.axvline(TRAIN_GAPS[1] + 1, color="#bbbbbb", linestyle="--", linewidth=1)
    ax.set_title("Adaptive depth: compute spent vs. difficulty", fontsize=10, color=TEXT, loc="left")
    ax.set_xlabel("Gap length g (dashed = end of training range)", fontsize=9, color=TEXT2)
    ax.set_ylabel("Loops / iterations used", fontsize=9, color=TEXT2)
    style_axis(ax)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2500, help="optimizer steps per paradigm")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--quick", action="store_true", help="tiny smoke-test run")
    ap.add_argument("--only", default="P1,P2,P3,P4a,P4b")
    ap.add_argument("--out-dir", default="results", help="where figures and JSON are written")
    ap.add_argument("--seed", type=int, default=0, help="seed offset; outputs get a _seedN suffix when N != 0")
    ap.add_argument("--replot", action="store_true", help="redraw figures from paradigms_results.json, no training")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    out = lambda name: os.path.join(args.out_dir, name)
    if args.replot:
        with open(out("paradigms_results.json")) as f:
            saved = json.load(f)
        exit_res, deq_res = saved.pop("P4a_exit"), saved.pop("P4b_deq")
        for v in saved.values():
            v["acc"] = np.array(v["acc"])
        plot_heatmaps(saved, out("paradigms_accuracy_heatmaps.png"))
        if exit_res and deq_res:
            plot_summary(saved, exit_res, deq_res, out("paradigms_summary.png"))
        print("Re-plotted from paradigms_results.json")
        return
    if args.quick:
        args.steps, args.batch = 300, 64
    torch.set_num_threads(max(1, torch.get_num_threads()))
    which = args.only.split(",")

    labels = {
        "P1": "P1 Retrofit (dense -> loop K=3)",
        "P2": "P2 From scratch, random depth",
        "P3": "P3 Loop-aware mid-training",
        "P4a": "P4a Learned exit gate (Ouro-style)",
        "P4b": "P4b Deep equilibrium (DEQ)",
    }
    trainers = {
        "P1": lambda g: train_p1_retrofit(args.steps, args.batch, args.lr, g),
        "P2": lambda g: train_p2_random_depth(args.steps, args.batch, args.lr, g),
        "P3": lambda g: train_p3_midtrain(args.steps, args.batch, args.lr, g),
        "P4a": lambda g: train_p4a_exit_gate(args.steps, args.batch, args.lr, g),
        "P4b": lambda g: train_p4b_deq(args.steps, args.batch, args.lr, g),
    }

    results, models = {}, {}
    for name in which:
        print("\n" + "=" * 80 + f"\n{labels[name]}\n" + "=" * 80)
        torch.manual_seed(args.seed)
        gen = torch.Generator().manual_seed(1234 + args.seed)  # identical data stream for every paradigm
        t0 = time.time()
        ret = trainers[name](gen)
        m, meter = ret[0], ret[1]
        kind = "deq" if name == "P4b" else "loop"
        eval_gen = torch.Generator().manual_seed(999 + args.seed)
        acc = eval_grid(m, kind, eval_gen)
        conv = convergence_curve(m, kind, torch.Generator().manual_seed(7))
        results[name] = {"label": labels[name], "acc": acc, "conv": conv, "core_apps": meter.core_apps,
                         "minutes": (time.time() - t0) / 60}
        models[name] = m
        if name == "P1":
            dense_acc = eval_grid(ret[2], "loop", torch.Generator().manual_seed(999))
            results[name]["dense_acc_K1"] = dense_acc[:, 0]
        print(f"  done in {results[name]['minutes']:.1f} min | compute proxy (core-block x example applications): "
              f"{meter.core_apps / 1e6:.1f}M")

    # ---- Report ----
    print("\n" + "=" * 80 + "\nRESULTS  (exact-sequence accuracy %: all 48 cells correct)\n" + "=" * 80)
    k_cols = [EVAL_LOOPS.index(k) for k in (1, 3, 6, 16)]
    in_rows = [i for i, h in enumerate(EVAL_GAPS) if h <= TRAIN_GAPS[1]]
    ood_rows = [i for i, h in enumerate(EVAL_GAPS) if h > TRAIN_GAPS[1]]
    hdr = "".join(f"{'K=' + str(EVAL_LOOPS[c]):>8}" for c in k_cols)
    print(f"{'Paradigm':<40}{'split':<6}{hdr}   best K   compute")
    for name, r in results.items():
        for split, rows in (("in", in_rows), ("OOD", ood_rows)):
            row = r["acc"][rows].mean(0)
            cells = "".join(f"{row[c] * 100:>8.1f}" for c in k_cols)
            print(f"{r['label']:<40}{split:<6}{cells}   {EVAL_LOOPS[int(row.argmax())]:>6}   {r['core_apps'] / 1e6:6.1f}M")
    if "P1" in results:
        print(f"\nP1 dense model before retrofit (K=1), acc by gap {EVAL_GAPS}: "
              f"{np.round(results['P1']['dense_acc_K1'] * 100, 1).tolist()}")

    exit_res = adaptive_exit_eval(models["P4a"], torch.Generator().manual_seed(5)) if "P4a" in models else None
    deq_res = deq_iters_eval(models["P4b"], torch.Generator().manual_seed(5)) if "P4b" in models else None
    if exit_res:
        print("\nP4a adaptive exit (threshold 0.5):")
        for h, e, fe, a in zip(exit_res["gaps"], exit_res["mean_exit"], exit_res["far_exit"], exit_res["acc"]):
            print(f"  gap {h:>2}: mean exit loop {e:5.2f} | farthest-cell exit loop {fe:5.2f} | acc {a * 100:5.1f}%")
    if deq_res:
        print("\nP4b DEQ solve-to-tolerance:")
        for h, it, a in zip(deq_res["gaps"], deq_res["iters"], deq_res["acc"]):
            print(f"  gap {h:>2}: iterations {it:>3} | acc {a * 100:5.1f}%")

    sfx = "" if args.seed == 0 else f"_seed{args.seed}"
    # Write the numbers first so a plotting problem can never lose a finished run.
    with open(out(f"paradigms_results{sfx}.json"), "w") as f:
        json.dump({k: {**v, "acc": v["acc"].tolist(),
                       **({"dense_acc_K1": v["dense_acc_K1"].tolist()} if "dense_acc_K1" in v else {})}
                   for k, v in results.items()} | {"P4a_exit": exit_res, "P4b_deq": deq_res}, f, indent=1)
    plot_heatmaps(results, out(f"paradigms_accuracy_heatmaps{sfx}.png"))
    if exit_res and deq_res:
        plot_summary(results, exit_res, deq_res, out(f"paradigms_summary{sfx}.png"))
    print(f"\nSaved paradigms_results{sfx}.json, paradigms_accuracy_heatmaps{sfx}.png, "
          f"paradigms_summary{sfx}.png in {args.out_dir}/")


if __name__ == "__main__":
    main()
