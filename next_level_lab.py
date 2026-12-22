"""
next_level_lab.py - beyond the four paradigms: convergence as a training target, convergence-based stopping,
cheaper fixed points and a retrofit that keeps improving with more loops. Same toy task, model and evaluation
as looped_paradigms_lab.py (imported), so every number here is directly comparable with that lab's results.

Experiments
  E1  Stop on convergence (eval only): run each model until its state stops changing (per sequence).
  E2  Convergence term bolted onto existing recipes:  P1c = P1 retrofit + term,  P3c = P3 mid-training + term.
      Term = one-step fixed-point penalty  ||s_{K+1} - s_K||^2 / ||s_K||^2   +   "progressive" loss: from the
      detached state, run e ~ U{1..2K} more loops without gradient, then one step with gradient, and ask the
      answer to still be right (Bansal et al., 2022).
  E3  P2j = random depth with an implicit (Jacobian-free) gradient and a learned damping step
      s <- (1 - a) s + a Core(s); at inference, solve to tolerance, plain vs Anderson acceleration.
  E4  P1+ = improved retrofit: random K in {1..6}, gate/fusion at 20x learning rate, depth self-distillation
      (the model at 2K loops is the teacher for itself at K loops) + the convergence term.
  E5  Several attempts (eval only, noise-initialised models): N random starts, majority vote per cell, or the
      attempt whose state converged best.

P2 is retrained with the original trainer and seed, which reproduces the published P2 models exactly
(checked against results/paradigms_results*.json at the end of each run).

Usage
  python next_level_lab.py --seed 0                # all variants, one seed  (about 2-3 h on a laptop CPU; mostly evaluation)
  python next_level_lab.py --seed 0 --only P2      # one variant
  python next_level_lab.py --aggregate             # table + figure across seeds from saved JSON
"""
import argparse
import glob
import json
import math
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from looped_paradigms_lab import (
    COLORS, EVAL_GAPS, EVAL_LOOPS, TEXT, TEXT2, TRAIN_GAPS, LoopedModel, Meter, ce, convergence_curve,
    cosine_lr, distance_to_marker, eval_grid, make_batch, make_optimizer, sample_huginn_loops, style_axis,
    train_p2_random_depth,
)

OUT_DIR = os.path.join("results", "next_level")
TOL, K_MAX_TOL = 1e-3, 64


# ==============================================================================
# SHARED PIECES
# ==============================================================================

def unroll(m, x, K, init="h0", h0=None):
    """K core steps with gradient; returns (h0, final state)."""
    h0 = m.encode(x) if h0 is None else h0
    s = torch.randn_like(h0) if init == "noise" else h0
    for k in range(K):
        s = m.core_step(s, h0, k)
    return h0, s


def rel_change(a, b):
    return (b - a).norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-6)


def convergence_terms(m, y, h0, s_K, K, gen, lam=1.0):
    """Fixed-point penalty on one extra step + progressive loss from a detached, further-iterated state."""
    s_next = m.core_step(s_K, h0, K)
    pen = (rel_change(s_K, s_next) ** 2).mean()
    e = int(torch.randint(1, 2 * K + 1, (1,), generator=gen))
    z = s_K.detach()
    with torch.no_grad():
        for j in range(e):
            z = m.core_step(z, h0, K + 1 + j)
    z = m.core_step(z, h0, K + 1 + e)
    return lam * pen + ce(m.decode(z), y), 2 + e


class DampedLoopedModel(LoopedModel):
    """Core step with a learned damping a = sigmoid(w):  s <- (1 - a) s + a Core(s)."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.damp_logit = torch.nn.Parameter(torch.zeros(1))

    def core_step(self, state, h0, k):
        a = torch.sigmoid(self.damp_logit)
        return (1 - a) * state + a * super().core_step(state, h0, k)


# ==============================================================================
# NEW RECIPES
# ==============================================================================

def _dense_phase(m, meter, steps, batch, lr, gen, dense_frac):
    """Identical to P1's dense phase (same data stream), so retrofit variants share P1's starting point."""
    dense_steps = int(steps * dense_frac)
    opt = make_optimizer(m.parameters(), lr)
    for step in range(dense_steps):
        cosine_lr(opt, lr, step, dense_steps)
        x, y = make_batch(batch, gen)
        loss = ce(m(x, K=1), y)
        opt.zero_grad(); loss.backward(); opt.step()
        meter.add(step, loss.item(), 1, batch, len(m.core))
    for p in m.parameters():
        p.requires_grad = False
    for p in list(m.core.parameters()) + [m.fusion_gate, m.fusion_proj.weight]:
        p.requires_grad = True
    return dense_steps


def train_p1c(steps, batch, lr, gen, dense_frac=0.85, K=3):
    """E2: P1 retrofit at K=3 + convergence term."""
    m = LoopedModel(injection="gate")
    meter = Meter("P1c retrofit+conv")
    dense_steps = _dense_phase(m, meter, steps, batch, lr, gen, dense_frac)
    trainable = [p for p in m.parameters() if p.requires_grad]
    opt = make_optimizer(trainable, lr * 0.5)
    adapt = steps - dense_steps
    for step in range(adapt):
        cosine_lr(opt, lr * 0.5, step, adapt, warmup=20)
        x, y = make_batch(batch, gen)
        h0, s = unroll(m, x, K)
        extra, loops = convergence_terms(m, y, h0, s, K, gen)
        loss = ce(m.decode(s), y) + extra
        opt.zero_grad(); loss.backward(); opt.step()
        meter.add(dense_steps + step, loss.item(), K + loops, batch, len(m.core))
    for p in m.parameters():
        p.requires_grad = True
    return m, meter


def train_p1plus(steps, batch, lr, gen, dense_frac=0.85, k_range=(1, 6), gate_lr_scale=20.0, distill=0.5):
    """E4: retrofit with random K, fast gate, depth self-distillation (2K teaches K) and the convergence term."""
    m = LoopedModel(injection="gate")
    meter = Meter("P1+ better retrofit")
    dense_steps = _dense_phase(m, meter, steps, batch, lr, gen, dense_frac)
    opt = make_optimizer(
        [{"params": list(m.core.parameters())},
         {"params": [m.fusion_gate, m.fusion_proj.weight], "lr_scale": gate_lr_scale}], lr * 0.5)
    adapt = steps - dense_steps
    for step in range(adapt):
        cosine_lr(opt, lr * 0.5, step, adapt, warmup=20)
        K = int(torch.randint(k_range[0], k_range[1] + 1, (1,), generator=gen))
        x, y = make_batch(batch, gen)
        h0, s = unroll(m, x, K)
        logits = m.decode(s)
        with torch.no_grad():
            t = s
            for k in range(K, 2 * K):
                t = m.core_step(t, h0, k)
            teacher = F.log_softmax(m.decode(t), -1)
        kl = F.kl_div(F.log_softmax(logits, -1), teacher, log_target=True, reduction="batchmean") / logits.shape[1]
        extra, loops = convergence_terms(m, y, h0, s, K, gen)
        loss = ce(logits, y) + distill * kl + extra
        opt.zero_grad(); loss.backward(); opt.step()
        meter.add(dense_steps + step, loss.item(), 2 * K + loops, batch, len(m.core))
    for p in m.parameters():
        p.requires_grad = True
    return m, meter


def train_p3c(steps, batch, lr, gen, pretrain_frac=0.5, post_frac=0.1):
    """E2: P3 mid-training schedule + convergence term on every looped step."""
    m = LoopedModel(injection="gate")
    meter = Meter("P3c mid-train+conv")
    opt = make_optimizer(m.parameters(), lr)
    pre, post = int(steps * pretrain_frac), int(steps * post_frac)
    choices, weights = torch.tensor([1, 2, 3, 4, 5]), torch.tensor([1.0, 2, 6, 2, 1])
    for step in range(steps):
        cosine_lr(opt, lr, step, steps)
        if step < pre:
            K = 1
        elif step < steps - post:
            K = int(choices[torch.multinomial(weights, 1, generator=gen)])
        else:
            K = 3
        x, y = make_batch(batch, gen)
        h0, s = unroll(m, x, K)
        loss, loops = ce(m.decode(s), y), K
        if step >= pre:
            extra, more = convergence_terms(m, y, h0, s, K, gen)
            loss, loops = loss + extra, K + more
        opt.zero_grad(); loss.backward(); opt.step()
        meter.add(step, loss.item(), loops, batch, len(m.core))
    return m, meter


def train_p2j(steps, batch, lr, gen):
    """E3: random depth (Huginn sampler, noise init) + damping + one-step implicit gradient instead of TBPTT-4."""
    m = DampedLoopedModel(injection="concat")
    meter = Meter("P2j random-depth+implicit")
    opt = make_optimizer(m.parameters(), lr)
    for step in range(steps):
        cosine_lr(opt, lr, step, steps)
        r = sample_huginn_loops(gen)
        x, y = make_batch(batch, gen)
        h0 = m.encode(x)
        z = torch.randn_like(h0)
        with torch.no_grad():
            for k in range(r):
                z = m.core_step(z, h0.detach(), k)
        z = m.core_step(z, h0, r)  # gradient into core, adapter, damping and (through h0) the prelude
        loss = ce(m.decode(z), y)
        opt.zero_grad(); loss.backward(); opt.step()
        meter.add(step, loss.item(), r + 1, batch, len(m.core))
    m.init = "noise"
    return m, meter


# ==============================================================================
# NEW EVALUATIONS
# ==============================================================================

@torch.no_grad()
def tolerance_eval(m, gen, tol=TOL, k_max=K_MAX_TOL, n=512):
    """E1: per sequence, stop at the first loop where max over cells of the relative state change < tol."""
    m.eval()
    init = getattr(m, "init", "h0")
    res = {"gaps": [], "acc": [], "mean_loops": [], "capped": []}
    for g in EVAL_GAPS:
        x, y = make_batch(n, gen, gap=g)
        h0 = m.encode(x)
        s = torch.randn_like(h0) if init == "noise" else h0
        done = torch.zeros(n, dtype=torch.bool)
        stop = torch.full((n,), k_max)
        pred = torch.zeros_like(y)
        for k in range(1, k_max + 1):
            s_new = m.core_step(s, h0, k - 1)
            newly = (~done) & (rel_change(s, s_new).amax(-1) < tol)
            if newly.any():
                pred[newly] = m.decode(s_new[newly]).argmax(-1)
                stop[newly] = k
                done |= newly
            s = s_new
            if done.all():
                break
        if (~done).any():
            pred[~done] = m.decode(s[~done]).argmax(-1)
        res["gaps"].append(g)
        res["acc"].append((pred == y).all(-1).float().mean().item())
        res["mean_loops"].append(stop.float().mean().item())
        res["capped"].append((~done).float().mean().item())
    m.train()
    return res


@torch.no_grad()
def multistart_eval(m, gen, K=12, starts=(1, 4, 16), n=512):
    """E5: N noise starts at fixed K. 'vote' = per-cell majority; 'converged' = attempt with smallest last-step change."""
    m.eval()
    res = {"K": K, "starts": list(starts), "gaps": [], "vote": [], "converged": []}
    for g in EVAL_GAPS:
        x, y = make_batch(n, gen, gap=g)
        h0 = m.encode(x)
        preds, rels = [], []
        for _ in range(max(starts)):
            s = torch.randn_like(h0)
            for k in range(K):
                prev, s = s, m.core_step(s, h0, k)
            preds.append(m.decode(s).argmax(-1))
            rels.append(rel_change(prev, s).amax(-1))
        preds, rels = torch.stack(preds), torch.stack(rels)  # [S, B, N], [S, B]
        vote_row, conv_row = [], []
        for N in starts:
            counts = F.one_hot(preds[:N], 8).sum(0)  # [B, N, 8]
            vote = counts.argmax(-1)
            best = rels[:N].argmin(0)  # [B]
            conv = preds[:N].gather(0, best[None, :, None].expand(1, n, y.shape[1]))[0]
            vote_row.append((vote == y).all(-1).float().mean().item())
            conv_row.append((conv == y).all(-1).float().mean().item())
        res["gaps"].append(g)
        res["vote"].append(vote_row)
        res["converged"].append(conv_row)
    m.train()
    return res


def anderson(f, x0, m=5, lam=1e-4, max_iter=60, tol=TOL, beta=1.0):
    """Anderson acceleration for z = f(z) (Walker & Ni, 2011; the DEQ-library form). Batch-level stopping."""
    bsz = x0.shape[0]
    X = torch.zeros(bsz, m, x0[0].numel())
    Fx = torch.zeros_like(X)
    X[:, 0], Fx[:, 0] = x0.flatten(1), f(x0).flatten(1)
    X[:, 1], Fx[:, 1] = Fx[:, 0], f(Fx[:, 0].view_as(x0)).flatten(1)
    H = torch.zeros(bsz, m + 1, m + 1)
    H[:, 0, 1:] = H[:, 1:, 0] = 1
    yv = torch.zeros(bsz, m + 1, 1)
    yv[:, 0] = 1
    it = 2
    for k in range(2, max_iter):
        nk = min(k, m)
        G = Fx[:, :nk] - X[:, :nk]
        H[:, 1:nk + 1, 1:nk + 1] = torch.bmm(G, G.transpose(1, 2)) + lam * torch.eye(nk)[None]
        alpha = torch.linalg.solve(H[:, :nk + 1, :nk + 1], yv[:, :nk + 1])[:, 1:nk + 1, 0]
        X[:, k % m] = beta * (alpha[:, None] @ Fx[:, :nk])[:, 0] + (1 - beta) * (alpha[:, None] @ X[:, :nk])[:, 0]
        Fx[:, k % m] = f(X[:, k % m].view_as(x0)).flatten(1)
        it = k + 1
        rel = (Fx[:, k % m] - X[:, k % m]).norm(dim=1) / Fx[:, k % m].norm(dim=1).clamp_min(1e-6)
        if rel.max() < tol:
            break
    return Fx[:, (it - 1) % m].view_as(x0), it


@torch.no_grad()
def solver_eval(m, gen, n=512, max_iter=60, tol=TOL):
    """E3: iterations to reach tol for the whole batch (flattened per-sequence norm), plain vs Anderson."""
    m.eval()
    res = {"gaps": [], "plain_iters": [], "plain_acc": [], "anderson_iters": [], "anderson_acc": []}
    for g in EVAL_GAPS:
        x, y = make_batch(n, gen, gap=g)
        h0 = m.encode(x)
        z0 = torch.randn_like(h0)
        f = lambda z: m.core_step(z, h0, 1)
        z, it = z0, max_iter
        for k in range(1, max_iter + 1):
            z_new = f(z)
            rel = (z_new - z).flatten(1).norm(dim=1) / z_new.flatten(1).norm(dim=1).clamp_min(1e-6)
            z = z_new
            if rel.max() < tol:
                it = k
                break
        za, ita = anderson(f, z0, max_iter=max_iter, tol=tol)
        res["gaps"].append(g)
        res["plain_iters"].append(it)
        res["plain_acc"].append((m.decode(z).argmax(-1) == y).all(-1).float().mean().item())
        res["anderson_iters"].append(ita)
        res["anderson_acc"].append((m.decode(za).argmax(-1) == y).all(-1).float().mean().item())
    m.train()
    return res


# ==============================================================================
# AGGREGATE
# ==============================================================================

LABELS = {
    "P1": "P1 Retrofit (published)", "P1c": "P1c Retrofit + convergence term", "P1+": "P1+ Better retrofit",
    "P2": "P2 Random depth (published)", "P2j": "P2j Random depth, implicit gradient",
    "P3": "P3 Mid-training (published)", "P3c": "P3c Mid-training + convergence term",
}
BASE = {"P1c": "P1", "P1+": "P1", "P3c": "P3", "P2j": "P2"}


def summarise(runs, name):
    ood = [i for i, g in enumerate(EVAL_GAPS) if g > TRAIN_GAPS[1]]
    ind = [i for i, g in enumerate(EVAL_GAPS) if g <= TRAIN_GAPS[1]]
    k16 = EVAL_LOOPS.index(16)
    rows = [r for r in runs if name in r]
    acc = np.array([r[name]["acc"] for r in rows]) * 100  # [S, G, K]
    s = {
        "seeds": len(rows),
        "in_k16": acc[:, ind, k16].mean(1),
        "ood_by_k": acc[:, ood].mean(1),          # [S, K]
        "conv16": np.array([r[name]["conv"][-1] for r in rows]),
        "compute": np.mean([r[name]["core_apps"] for r in rows]) / 1e6,
    }
    s["best_ood"] = s["ood_by_k"].max(1)
    if all("tol" in r[name] for r in rows):
        s["tol_ood"] = np.array([np.mean([r[name]["tol"]["acc"][i] for i in ood]) for r in rows]) * 100
        s["tol_loops"] = np.array([r[name]["tol"]["mean_loops"] for r in rows])  # [S, G]
        s["tol_capped"] = np.array([np.mean(r[name]["tol"]["capped"]) for r in rows]) * 100
    return s


def fmt(a, d=1):
    a = np.asarray(a)
    return f"{a.mean():.{d}f} ({a.min():.0f}-{a.max():.0f})" if len(a) > 1 else f"{a.mean():.{d}f}"


def aggregate():
    files = sorted(glob.glob(os.path.join(OUT_DIR, "next_level_seed*.json")))
    runs = [json.load(open(f)) for f in files]
    seeds = [r["seed"] for r in runs]
    base_runs = []
    for s in seeds:
        p = os.path.join("results", "paradigms_results.json" if s == 0 else f"paradigms_results_seed{s}.json")
        base_runs.append(json.load(open(p)))
    merged = [{**b, **r} for b, r in zip(base_runs, runs)]  # new P2 overrides the published copy (identical)
    print(f"Seeds: {seeds}\n")
    names = ["P1", "P1c", "P1+", "P3", "P3c", "P2", "P2j"]
    print("| Variant | In-dist, K=16 | Best OOD | Stop on convergence: OOD acc | loops at gap 1 -> 24 | capped at 64 | State change, loop 16 | Compute |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    summary = {}
    for nm in names:
        if not any(nm in r for r in merged):
            continue
        s = summarise(merged, nm)
        summary[nm] = s
        tol = (f"{fmt(s['tol_ood'])} | {s['tol_loops'][:, 0].mean():.1f} -> {s['tol_loops'][:, -1].mean():.1f} | "
               f"{s['tol_capped'].mean():.0f}%") if "tol_ood" in s else "- | - | -"
        print(f"| {LABELS[nm]} | {fmt(s['in_k16'])} | {fmt(s['best_ood'])} | {tol} | "
              f"{np.median(s['conv16']):.1e} | {s['compute']:.1f}M |")

    for nm in ("P2", "P2j"):
        ms = [r[nm]["multistart"] for r in runs if nm in r and "multistart" in r[nm]]
        if ms:
            ood = [i for i, g in enumerate(EVAL_GAPS) if g > TRAIN_GAPS[1]]
            print(f"\n{LABELS[nm]}: several attempts at K={ms[0]['K']}, OOD exact accuracy (mean over seeds)")
            for j, N in enumerate(ms[0]["starts"]):
                v = np.mean([np.mean([r["vote"][i][j] for i in ood]) for r in ms]) * 100
                c = np.mean([np.mean([r["converged"][i][j] for i in ood]) for r in ms]) * 100
                print(f"  N={N:>2}: majority vote {v:5.1f}% | most-converged attempt {c:5.1f}%")
    sv = [r["P2j"]["solver"] for r in runs if "P2j" in r]
    if sv:
        print("\nP2j solve to tolerance (whole batch), mean over seeds:")
        for i, g in enumerate(EVAL_GAPS):
            print(f"  gap {g:>2}: plain {np.mean([s['plain_iters'][i] for s in sv]):5.1f} it, "
                  f"{np.mean([s['plain_acc'][i] for s in sv]) * 100:5.1f}% | Anderson "
                  f"{np.mean([s['anderson_iters'][i] for s in sv]):5.1f} it, {np.mean([s['anderson_acc'][i] for s in sv]) * 100:5.1f}%")
        print(f"  learned damping a: {[round(r['P2j']['damping'], 3) for r in runs if 'P2j' in r]}")
    plot(summary, os.path.join(OUT_DIR, "next_level_summary.png"))
    with open(os.path.join(OUT_DIR, "next_level_summary.json"), "w") as f:
        json.dump({k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()}
                   for k, v in summary.items()}, f, indent=1)
    print(f"\nSaved {OUT_DIR}/next_level_summary.png and next_level_summary.json")


def plot(summary, path):
    col = {"P1": COLORS["P1"], "P1c": COLORS["P1"], "P1+": COLORS["P1"], "P3": COLORS["P3"],
           "P3c": COLORS["P3"], "P2": COLORS["P2"], "P2j": COLORS["P2"]}
    style = {"P1": "-", "P1c": "--", "P1+": ":", "P3": "-", "P3c": "--", "P2": "-", "P2j": "--"}
    groups = [("Retrofit", ["P1", "P1c", "P1+"]), ("Mid-training", ["P3", "P3c"]), ("Random depth", ["P2", "P2j"])]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    for ax, (title, names) in zip(axes[:3], groups):
        for nm in names:
            if nm not in summary:
                continue
            y = summary[nm]["ood_by_k"].mean(0)
            ax.plot(range(len(EVAL_LOOPS)), y, style[nm], color=col[nm], lw=2, marker="o", ms=3.5, label=LABELS[nm])
        ax.set_xticks(range(len(EVAL_LOOPS)), EVAL_LOOPS)
        ax.set_ylim(0, 100)
        ax.set_title(f"{title}: OOD accuracy vs K", color=TEXT, fontsize=10.5)
        ax.set_xlabel("Test-time loops K", color=TEXT2)
        ax.legend(fontsize=7.5, frameon=False, loc="upper left")
        style_axis(ax)
    axes[0].set_ylabel("Exact-sequence accuracy, gaps 10-24 (%)", color=TEXT2)
    ax = axes[3]
    capped = []
    for nm, s in summary.items():
        if "tol_loops" in s:
            mean_loops = s["tol_loops"].mean(0)
            if np.all(mean_loops >= K_MAX_TOL - 1e-6):  # never settles: every sequence hits the cap
                capped.append(nm)
                continue
            ax.plot(EVAL_GAPS, mean_loops, style[nm], color=col[nm], lw=2, marker="o", ms=3.5, label=LABELS[nm])
    ax.axvline(TRAIN_GAPS[1], color=TEXT2, ls=":", lw=1)
    ax.text(TRAIN_GAPS[1] - 0.4, 36, "trained up\nto gap 8", color=TEXT2, fontsize=7, ha="right")
    if capped:
        ax.text(0.03, 0.97, f"Never settle (all {K_MAX_TOL} loops on every sequence):\n" + ", ".join(capped),
                transform=ax.transAxes, va="top", fontsize=7, color=TEXT2)
    ax.set_ylim(0, 50)
    ax.set_title("Stop on convergence: loops used vs gap", color=TEXT, fontsize=10.5)
    ax.set_xlabel("Gap length (cells)", color=TEXT2)
    ax.set_ylabel("Mean loops to converge", color=TEXT2)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    style_axis(ax)
    fig.suptitle("Beyond the four paradigms (mean over seeds)", color=TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", default="P2,P1c,P3c,P1+,P2j")
    ap.add_argument("--quick", action="store_true", help="tiny smoke test; results are not meaningful")
    ap.add_argument("--aggregate", action="store_true", help="summarise saved seeds, no training")
    args = ap.parse_args()
    os.makedirs(os.path.join(OUT_DIR, "models"), exist_ok=True)
    if args.aggregate:
        return aggregate()
    if args.quick:
        args.steps, args.batch = 200, 64
    trainers = {
        "P2": lambda g: train_p2_random_depth(args.steps, args.batch, args.lr, g),
        "P1c": lambda g: train_p1c(args.steps, args.batch, args.lr, g),
        "P3c": lambda g: train_p3c(args.steps, args.batch, args.lr, g),
        "P1+": lambda g: train_p1plus(args.steps, args.batch, args.lr, g),
        "P2j": lambda g: train_p2j(args.steps, args.batch, args.lr, g),
    }
    tag = "_quick" if args.quick else ""
    path = os.path.join(OUT_DIR, f"next_level_seed{args.seed}{tag}.json")
    results = json.load(open(path)) if os.path.exists(path) else {"seed": args.seed}
    for name in args.only.split(","):
        print("\n" + "=" * 80 + f"\n{LABELS[name]}  (seed {args.seed})\n" + "=" * 80)
        torch.manual_seed(args.seed)
        gen = torch.Generator().manual_seed(1234 + args.seed)  # same data stream as the original lab
        t0 = time.time()
        m, meter = trainers[name](gen)
        r = {
            "acc": eval_grid(m, "loop", torch.Generator().manual_seed(999 + args.seed)).tolist(),
            "conv": convergence_curve(m, "loop", torch.Generator().manual_seed(7)),
            "core_apps": meter.core_apps,
            "tol": tolerance_eval(m, torch.Generator().manual_seed(555 + args.seed)),
        }
        if getattr(m, "init", "h0") == "noise":
            r["multistart"] = multistart_eval(m, torch.Generator().manual_seed(777 + args.seed))
        if name == "P2j":
            r["solver"] = solver_eval(m, torch.Generator().manual_seed(888 + args.seed))
            r["damping"] = torch.sigmoid(m.damp_logit).item()
        if name.startswith("P1") or name.startswith("P3"):
            r["gate"] = m.fusion_gate.item()
        r["minutes"] = (time.time() - t0) / 60
        results[name] = r
        torch.save(m.state_dict(), os.path.join(OUT_DIR, "models", f"{name}_seed{args.seed}{tag}.pt"))

        ood = [i for i, g in enumerate(EVAL_GAPS) if g > TRAIN_GAPS[1]]
        acc = np.array(r["acc"])
        print(f"  OOD acc by K {EVAL_LOOPS}: {np.round(acc[ood].mean(0) * 100, 1).tolist()}")
        print(f"  stop on convergence: acc by gap {np.round(np.array(r['tol']['acc']) * 100, 1).tolist()}")
        print(f"                       loops by gap {np.round(r['tol']['mean_loops'], 1).tolist()}")
        print(f"  state change at loop 16: {r['conv'][-1]:.1e} | compute {meter.core_apps / 1e6:.1f}M | {r['minutes']:.1f} min")
        if name == "P2" and not args.quick:
            pub = os.path.join("results", "paradigms_results.json" if args.seed == 0 else f"paradigms_results_seed{args.seed}.json")
            if os.path.exists(pub):
                same = np.allclose(np.array(json.load(open(pub))["P2"]["acc"]), acc, atol=1e-6)
                print(f"  matches the published P2 run: {same}")
                r["matches_published"] = bool(same)
        with open(path, "w") as f:  # write after every variant, so a crash keeps what finished
            json.dump(results, f, indent=1)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
