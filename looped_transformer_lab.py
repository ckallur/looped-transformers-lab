"""
Experiment 1: a looped transformer from scratch, then a retrofit of Qwen2.5-0.5B-Instruct.

  Step 1  Toy looped transformer (2 prelude + 4 shared core + 2 coda) in plain PyTorch: parameter count is constant
          in the loop count, last-loop KV caching keeps the cache flat, and truncated BPTT through shared weights.
  Step 2  Wrap Qwen layers 8..15 in LoopedCoreWrapper and probe the UNTRAINED trajectory over 6 passes.
  Step 3  On-policy self-distillation (OPSD): LoRA on the looped core + a zero-init fusion gate + loop embeddings,
          trained so the looped student matches a frozen teacher that sees the answer key (JSD loss). Then merge
          the LoRA deltas and save a standard checkpoint plus loop_metadata.pt.
  Step 4  Reload the checkpoint, probe the trajectory again, and generate at 1, 3 and 6 loops.

Run:  python looped_transformer_lab.py      (CPU ~30 min after a ~1 GB model download; bf16 by default)
Env:  LOOPED_LAB_SAVE_DIR=<dir>  where the ~1 GB merged checkpoint goes (default ./looped_qwen_compliance)
      LOOPED_LAB_FP32=1          use fp32 on CPU (needs ~4 GB free RAM for teacher + student)
Note: generation through the looped block uses use_cache=False on purpose; see the guard in LoopedCoreWrapper.
"""
import copy
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")  # Headless backend so plots save cleanly on servers/Colab/CLI
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model


# ==============================================================================
# PART A: FROM-SCRATCH TOY LOOPED TRANSFORMER (STEP 1)
# ==============================================================================

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        new_kv_cache = (k, v)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1))
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out), new_kv_cache


class ToyTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.ln1 = nn.RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.ln2 = nn.RMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=False),
            nn.SiLU(),
            nn.Linear(d_ff, d_model, bias=False),
        )

    def forward(self, x: torch.Tensor, kv_cache=None):
        attn_out, new_kv = self.attn(self.ln1(x), kv_cache=kv_cache)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x, new_kv


class ToyLoopedTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int = 1000,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 384,
        n_prelude: int = 2,
        n_core: int = 4,
        n_coda: int = 2,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.prelude = nn.ModuleList([ToyTransformerBlock(d_model, n_heads, d_ff) for _ in range(n_prelude)])
        self.core = nn.ModuleList([ToyTransformerBlock(d_model, n_heads, d_ff) for _ in range(n_core)])
        self.coda = nn.ModuleList([ToyTransformerBlock(d_model, n_heads, d_ff) for _ in range(n_coda)])

        self.fusion_proj = nn.Linear(d_model, d_model, bias=False)
        self.fusion_gate = nn.Parameter(torch.zeros(1))
        self.ln_f = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, num_loops: int = 3, grad_loops: int | None = None, kv_mode: str = "last_loop"):
        past_kv = {"prelude": [None] * len(self.prelude), "core": {}, "coda": [None] * len(self.coda)}
        present_kv = {"prelude": [], "core": {}, "coda": []}

        h0 = self.embed(input_ids)
        for i, block in enumerate(self.prelude):
            h0, kv = block(h0, kv_cache=past_kv["prelude"][i])
            present_kv["prelude"].append(kv)

        state = h0
        for loop_idx in range(num_loops):
            track_grad = (grad_loops is None) or (loop_idx >= num_loops - grad_loops)
            with torch.set_grad_enabled(self.training and track_grad):
                if loop_idx > 0:
                    state = state + self.fusion_gate * self.fusion_proj(h0)

                cache_key = "final" if kv_mode == "last_loop" else loop_idx
                loop_past_kv = past_kv["core"].get(cache_key, [None] * len(self.core))
                loop_present_kv = []
                for j, block in enumerate(self.core):
                    state, kv = block(state, kv_cache=loop_past_kv[j])
                    loop_present_kv.append(kv)
                present_kv["core"][cache_key] = loop_present_kv

            if self.training and grad_loops is not None and loop_idx == (num_loops - grad_loops - 1):
                state = state.detach()

        out = state
        for i, block in enumerate(self.coda):
            out, kv = block(out, kv_cache=past_kv["coda"][i])
            present_kv["coda"].append(kv)

        return self.lm_head(self.ln_f(out)), present_kv


def run_step1_toy_verification():
    print("\n" + "=" * 80)
    print("STEP 1: From-Scratch PyTorch Looped Transformer Verification")
    print("=" * 80)
    torch.manual_seed(42)
    toy = ToyLoopedTransformer()
    total_params = sum(p.numel() for p in toy.parameters())
    print(f"Stored layers: 8 (2 prelude + 4 core + 2 coda) | Total params: {total_params:,}")

    def kv_bytes(kv_list):
        return sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in kv_list)

    # (a) Parameters are fixed by the module; depth is a runtime choice.
    # (b) last_loop keeps one core cache regardless of K; per_loop grows linearly with K.
    tokens = torch.randint(0, 1000, (2, 16))
    toy.eval()
    with torch.no_grad():
        for loops in (1, 4, 8):
            _, kv_last = toy(tokens, num_loops=loops, kv_mode="last_loop")
            _, kv_per = toy(tokens, num_loops=loops, kv_mode="per_loop")
            n_params = sum(p.numel() for p in toy.parameters())
            assert n_params == total_params
            last_b = sum(kv_bytes(v) for v in kv_last["core"].values())
            per_b = sum(kv_bytes(v) for v in kv_per["core"].values())
            print(
                f"  num_loops={loops} -> effective depth {2 + loops * 4 + 2:>2} | params {n_params:,} | "
                f"core KV last_loop: {len(kv_last['core'])} slot / {last_b / 1024:.0f} KiB | "
                f"per_loop: {len(kv_per['core'])} slots / {per_b / 1024:.0f} KiB"
            )

    # (c) TBPTT: forward 4 loops, backprop only through the last 2.
    toy.train()
    toy.zero_grad()
    logits, _ = toy(tokens, num_loops=4, grad_loops=2)
    logits.pow(2).mean().backward()
    g = lambda p: 0.0 if p.grad is None else p.grad.norm().item()
    print(f"  TBPTT (4 fwd, 2 grad): core[0] grad {g(toy.core[0].attn.qkv.weight):.4f} | "
          f"fusion_gate grad {g(toy.fusion_gate):.4f} | fusion_proj grad {g(toy.fusion_proj.weight):.4f} | "
          f"prelude[0] grad {g(toy.prelude[0].attn.qkv.weight):.4f}")
    # Lesson: with fusion_gate == 0, the ONLY path from the loss back to the prelude/embedding
    # is through the truncated (detached) loops, so the prelude gets exactly zero gradient
    # until the gate moves off zero. Full backprop (grad_loops=None) does not have this issue.
    toy.zero_grad()
    logits, _ = toy(tokens, num_loops=4, grad_loops=None)
    logits.pow(2).mean().backward()
    print(f"  Full BPTT (4 fwd, 4 grad): prelude[0] grad {g(toy.prelude[0].attn.qkv.weight):.4f}")


# ==============================================================================
# PART B: HUGGING FACE LOOPED WRAPPER + TRAJECTORY DIAGNOSTIC PROBE
# ==============================================================================

class LoopedCoreWrapper(nn.Module):
    def __init__(self, core_layers: nn.ModuleList, hidden_size: int, num_loops: int = 3, max_loops: int = 8):
        super().__init__()
        self.core_layers = core_layers
        self.num_loops = num_loops
        # Newer transformers look up the attention mask by `decoder_layer.attention_type`,
        # so the wrapper must impersonate a decoder layer.
        if hasattr(core_layers[0], "attention_type"):
            self.attention_type = core_layers[0].attention_type

        # Zero-initialized fusion gate & loop-index embeddings
        self.fusion_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.fusion_gate = nn.Parameter(torch.zeros(1))

        self.loop_embeddings = nn.Embedding(max_loops, hidden_size)
        nn.init.zeros_(self.loop_embeddings.weight)

        # Optional trajectory recording toggle for diagnostics
        self.record_trajectory = False
        self.trajectory: list[torch.Tensor] = []

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values=None,
        use_cache: bool | None = False,
        cache_position: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ):
        # KV-cache guard. Only the last loop writes/reads the HF cache. During prefill that is
        # fine (every loop sees the whole sequence), but during cached decoding the earlier
        # loops would run the new token with NO past context -- it would attend only to itself.
        # So incremental decoding through this wrapper is refused: call generate(use_cache=False).
        first_layer_idx = getattr(getattr(self.core_layers[0], "self_attn", None), "layer_idx", 0)
        if past_key_values is not None and self.num_loops > 1 and past_key_values.get_seq_length(first_layer_idx) > 0:
            raise RuntimeError(
                "LoopedCoreWrapper does not support incremental KV-cache decoding "
                "(early loops would lose context). Use generate(..., use_cache=False)."
            )

        if self.record_trajectory:
            self.trajectory = [hidden_states.detach().float().cpu()]

        h0 = hidden_states
        state = hidden_states

        for loop_idx in range(self.num_loops):
            max_idx = self.loop_embeddings.num_embeddings - 1
            step_idx = torch.tensor(min(loop_idx, max_idx), device=state.device)
            state = state + self.loop_embeddings(step_idx)

            if loop_idx > 0:
                state = state + self.fusion_gate * self.fusion_proj(h0)

            is_last_loop = loop_idx == (self.num_loops - 1)
            for layer in self.core_layers:
                layer_outputs = layer(
                    state,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values if is_last_loop else None,
                    use_cache=use_cache if is_last_loop else False,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                    **kwargs,
                )
                state = layer_outputs[0] if isinstance(layer_outputs, tuple) else layer_outputs

            if self.record_trajectory:
                self.trajectory.append(state.detach().float().cpu())

        return state


def probe_and_plot(
    model: nn.Module,
    wrapper: LoopedCoreWrapper,
    tokenizer,
    prompt: str,
    probe_loops: int,
    title_prefix: str,
    save_path: str,
):
    orig_loops = wrapper.num_loops
    wrapper.num_loops = probe_loops
    wrapper.record_trajectory = True
    model.eval()

    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    tokens = [tokenizer.decode([tid]).replace("\n", "\\n").strip() or "<sp>" for tid in inputs["input_ids"][0]]

    with torch.no_grad():
        _ = model(**inputs)

    trajectory = wrapper.trajectory
    wrapper.record_trajectory = False
    wrapper.num_loops = orig_loops

    h0 = trajectory[0]
    step_cos, anchor_cos, rel_deltas, isotropy, per_token_deltas = [], [], [], [], []

    for k in range(1, len(trajectory)):
        s_prev, s_curr = trajectory[k - 1], trajectory[k]
        step_cos.append(F.cosine_similarity(s_prev, s_curr, dim=-1).mean().item())
        anchor_cos.append(F.cosine_similarity(h0, s_curr, dim=-1).mean().item())

        delta = (s_curr - s_prev).norm(dim=-1)
        prev_norm = s_prev.norm(dim=-1).clamp(min=1e-8)
        rel_deltas.append((delta / prev_norm).mean().item())
        per_token_deltas.append((delta / prev_norm)[0].numpy())

        normed = F.normalize(s_curr[0], dim=-1)
        sim_mat = normed @ normed.T
        T = sim_mat.shape[0]
        isotropy.append(((sim_mat.sum() - T) / max(T * (T - 1), 1)).item())

    print(f"\n[{title_prefix}] Trajectory Summary across {probe_loops} loops:")
    print(f"{'Loop':<6} | {'cos(s_k-1, s_k)':<16} | {'cos(h0, s_k)':<14} | {'Rel Delta':<12} | {'Token Isotropy':<14}")
    print("-" * 74)
    for idx in range(len(step_cos)):
        print(f"{idx + 1:<6} | {step_cos[idx]:<16.5f} | {anchor_cos[idx]:<14.5f} | {rel_deltas[idx]:<12.5f} | {isotropy[idx]:<14.5f}")

    loops = list(range(1, len(trajectory)))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    fig.suptitle(title_prefix, fontsize=13, fontweight="bold")

    axes[0].plot(loops, step_cos, marker="o", linewidth=2, label="Step cos(s_{k-1}, s_k)")
    axes[0].plot(loops, anchor_cos, marker="s", linestyle="--", linewidth=2, label="Anchor cos(h_0, s_k)")
    axes[0].plot(loops, isotropy, marker="^", linestyle=":", linewidth=1.8, label="Token Isotropy")
    axes[0].set_title("Cosine Similarity & Rank-Collapse Check")
    axes[0].set_xlabel("Loop Pass (k)")
    axes[0].set_ylabel("Cosine Similarity")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(loops, rel_deltas, marker="o", color="crimson", linewidth=2)
    axes[1].set_yscale("log")
    axes[1].set_title("Fixed-Point Contraction (Log Scale)")
    axes[1].set_xlabel("Loop Pass (k)")
    axes[1].set_ylabel("||s_k - s_{k-1}|| / ||s_{k-1}||")
    axes[1].grid(True, which="both", alpha=0.3)

    heatmap_data = np.stack(per_token_deltas, axis=0)
    im = axes[2].imshow(heatmap_data, aspect="auto", cmap="viridis")
    axes[2].set_title("Per-Token Update Magnitude")
    axes[2].set_xlabel("Token Position")
    axes[2].set_ylabel("Loop Pass (k)")
    axes[2].set_yticks(range(len(loops)))
    axes[2].set_yticklabels([f"Pass {k}" for k in loops])
    if len(tokens) <= 28:
        axes[2].set_xticks(range(len(tokens)))
        axes[2].set_xticklabels(tokens, rotation=45, ha="right", fontsize=8)
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved plot -> {save_path}")
    return {"step_cos": step_cos, "anchor_cos": anchor_cos, "rel_deltas": rel_deltas, "isotropy": isotropy}


# ==============================================================================
# PART C: OPSD TRAINING, MERGING, AND RELOADING (STEPS 3 & 4)
# ==============================================================================

SYNTHETIC_OPSD_DATA = [
    {
        "prompt": (
            "Evaluate vendor bid against tender specs.\n"
            "Spec: Battery backup >= 4 hours; IPX4 splash resistance; data logs exported via encrypted TLS 1.3.\n"
            "Vendor Bid: Portable infusion pump with 210-minute Li-ion battery, IPX4 casing, and TLS 1.3 + AES-256 export.\n"
            "Verdict (PROVEN / PARTIALLY PROVEN / NOT PROVEN) and reason:"
        ),
        "privileged_answer_key": (
            "Verdict: PARTIALLY PROVEN. "
            "Reason: 210 minutes equals 3.5 hours, failing the >= 4 hours battery requirement by 30 minutes, "
            "while IPX4 and TLS 1.3 requirements are satisfied."
        ),
    },
    {
        "prompt": (
            "Evaluate vendor bid against tender specs.\n"
            "Spec: Operating temperature 10°C to 40°C; weight <= 2.5 kg; calibration interval >= 12 months.\n"
            "Vendor Bid: Diagnostic analyzer rated 50°F to 104°F, mass 2,450 grams, annual calibration required.\n"
            "Verdict (PROVEN / PARTIALLY PROVEN / NOT PROVEN) and reason:"
        ),
        "privileged_answer_key": (
            "Verdict: PROVEN. "
            "Reason: 50°F = 10°C and 104°F = 40°C; 2,450 g = 2.45 kg <= 2.5 kg; annual calibration equals 12 months."
        ),
    },
    {
        "prompt": (
            "Evaluate vendor bid against tender specs.\n"
            "Spec: Sterilization via autoclave at 134°C; latex-free tubing; shelf life >= 36 months.\n"
            "Vendor Bid: Single-use catheter, natural rubber elastomer seals, gamma-irradiated, 2-year shelf life.\n"
            "Verdict (PROVEN / PARTIALLY PROVEN / NOT PROVEN) and reason:"
        ),
        "privileged_answer_key": (
            "Verdict: NOT PROVEN. "
            "Reason: Natural rubber contains latex, gamma irradiation is not 134°C autoclave, and 24 months < 36 months."
        ),
    },
]


def compute_jsd_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # Upcast: a 151k-way softmax in bf16 loses most of the tail mass the JSD is supposed to match.
    s_log_probs = F.log_softmax(student_logits.float(), dim=-1)
    t_log_probs = F.log_softmax(teacher_logits.float(), dim=-1)
    s_probs, t_probs = s_log_probs.exp(), t_log_probs.exp()
    m_log_probs = torch.log((0.5 * (s_probs + t_probs)).clamp(min=1e-12))
    # F.kl_div(input=log m, target=p) = sum p * (log p - log m) = KL(p || m)
    kl_s = F.kl_div(m_log_probs, s_log_probs, reduction="none", log_target=True).sum(dim=-1)
    kl_t = F.kl_div(m_log_probs, t_log_probs, reduction="none", log_target=True).sum(dim=-1)
    jsd = 0.5 * (kl_s + kl_t)
    return (jsd * mask).sum() / mask.sum().clamp(min=1.0)


def train_opsd_step(student_model, teacher_model, tokenizer, optimizer, prompt: str, answer_key: str, max_new_tokens: int = 48):
    # 1) On-policy rollout: the looped student samples its own continuation (no answer key).
    student_model.eval()
    device = next(student_model.parameters()).device
    prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    prompt_len = prompt_ids.shape[1]

    with torch.no_grad():
        rollout_ids = student_model.generate(
            prompt_ids,
            attention_mask=torch.ones_like(prompt_ids),
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            use_cache=False,  # see the KV-cache guard in LoopedCoreWrapper
            pad_token_id=tokenizer.eos_token_id,
        )
    gen_ids = rollout_ids[:, prompt_len:]
    if gen_ids.shape[1] == 0:
        return 0.0

    # 2) Teacher scores the SAME tokens, but conditioned on the privileged answer key.
    teacher_prefix = f"Reference Rubric / Answer Key:\n{answer_key}\n\nTask:\n{prompt}"
    teacher_prefix_ids = tokenizer(teacher_prefix, return_tensors="pt").input_ids.to(device)
    t_prefix_len = teacher_prefix_ids.shape[1]
    teacher_full_ids = torch.cat([teacher_prefix_ids, gen_ids], dim=1)
    with torch.no_grad():
        # logits at position i predict token i+1, so [prefix_len-1 : -1] aligns with gen_ids.
        t_logits = teacher_model(teacher_full_ids, use_cache=False).logits[:, t_prefix_len - 1 : -1, :]

    # 3) Student re-scores its own rollout WITH gradients and is pulled toward the teacher.
    student_model.train()
    s_logits = student_model(rollout_ids, use_cache=False).logits[:, prompt_len - 1 : -1, :]
    assert s_logits.shape == t_logits.shape
    mask = torch.ones(s_logits.shape[:2], device=device)
    loss = compute_jsd_loss(s_logits, t_logits, mask)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in student_model.parameters() if p.requires_grad], 1.0)
    optimizer.step()
    return loss.item()


def merge_and_save_looped_model(peft_student, tokenizer, save_dir: str, loop_start: int, loop_end: int, num_loops: int):
    os.makedirs(save_dir, exist_ok=True)
    merged_model = peft_student.merge_and_unload()  # folds LoRA B@A deltas into the base Linear weights
    looped_block: LoopedCoreWrapper = merged_model.model.layers[loop_start]

    # The loop machinery is not part of the HF architecture, so it travels in a sidecar file.
    loop_sidecar = {
        "loop_start": loop_start,
        "loop_end": loop_end,
        "num_loops": num_loops,
        "fusion_proj": looped_block.fusion_proj.state_dict(),
        "fusion_gate": looped_block.fusion_gate.detach().cpu(),
        "loop_embeddings": looped_block.loop_embeddings.state_dict(),
    }
    torch.save(loop_sidecar, os.path.join(save_dir, "loop_metadata.pt"))

    # Unwrap back to a plain 24-layer stack so the checkpoint is a standard Qwen2 checkpoint.
    unwrapped_layers = (
        list(merged_model.model.layers[:loop_start])
        + list(looped_block.core_layers)
        + list(merged_model.model.layers[loop_start + 1 :])
    )
    merged_model.model.layers = nn.ModuleList(unwrapped_layers)
    merged_model.save_pretrained(save_dir, safe_serialization=True)
    tokenizer.save_pretrained(save_dir)
    print(f"\nSaved merged checkpoint & loop_metadata.pt -> {save_dir}")


def load_looped_for_inference(save_dir: str, device: str, dtype: torch.dtype, override_loops: int | None = None):
    meta = torch.load(os.path.join(save_dir, "loop_metadata.pt"), map_location="cpu", weights_only=True)
    model = AutoModelForCausalLM.from_pretrained(save_dir, dtype=dtype).to(device)

    start, end = meta["loop_start"], meta["loop_end"]
    loops = override_loops if override_loops is not None else meta["num_loops"]
    core_slice = nn.ModuleList([model.model.layers[i] for i in range(start, end)])

    wrapper = LoopedCoreWrapper(core_slice, hidden_size=model.config.hidden_size, num_loops=loops)
    wrapper.fusion_proj.load_state_dict(meta["fusion_proj"])
    wrapper.fusion_gate.data.copy_(meta["fusion_gate"])
    wrapper.loop_embeddings.load_state_dict(meta["loop_embeddings"])
    wrapper.to(device=device, dtype=dtype)

    model.model.layers = nn.ModuleList(
        list(model.model.layers[:start]) + [wrapper] + list(model.model.layers[end:])
    )
    return model.eval(), wrapper


# ==============================================================================
# MASTER BENCHMARK RUNNER (ALL 4 STEPS)
# ==============================================================================

def main():
    # Step 1: Verify from-scratch looped transformer mechanics
    run_step1_toy_verification()

    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # bf16 everywhere by default: two 0.5B models in fp32 need ~4 GB before activations.
    # Set LOOPED_LAB_FP32=1 to use fp32 on CPU if you have the RAM.
    dtype = torch.float32 if (device == "cpu" and os.environ.get("LOOPED_LAB_FP32") == "1") else torch.bfloat16
    loop_start, loop_end, train_loops = 8, 16, 3
    save_dir = os.environ.get("LOOPED_LAB_SAVE_DIR", "./looped_qwen_compliance")  # ~1 GB in bf16
    probe_prompt = "Spec: Battery >= 4 hours. Bid: 210 minutes. Verdict:"

    print(f"\nLoading {model_id} on {device} ({dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load frozen Teacher (plain, un-looped model; it differs from the student only by seeing the answer key)
    teacher_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
    for p in teacher_model.parameters():
        p.requires_grad = False

    # Build retrofitted Student: layers 8..15 collapse into ONE wrapper module that runs them K times
    base_student = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
    core_slice = nn.ModuleList([base_student.model.layers[i] for i in range(loop_start, loop_end)])
    looped_block = LoopedCoreWrapper(core_slice, hidden_size=base_student.config.hidden_size, num_loops=train_loops).to(
        device=device, dtype=dtype
    )
    base_student.model.layers = nn.ModuleList(
        list(base_student.model.layers[:loop_start]) + [looped_block] + list(base_student.model.layers[loop_end:])
    )

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        layers_pattern="core_layers",
        layers_to_transform=list(range(loop_end - loop_start)),
        task_type="CAUSAL_LM",
    )
    student_model = get_peft_model(base_student, lora_config)
    for name, param in student_model.named_parameters():
        if any(k in name for k in ("fusion_proj", "fusion_gate", "loop_embeddings")):
            param.requires_grad = True

    print("\nTrainable parameters breakdown:")
    student_model.print_trainable_parameters()
    lora_layers = sorted({n.split(".lora_A")[0].rsplit(".", 1)[0] for n, _ in student_model.named_parameters() if "lora_A" in n})
    print(f"  LoRA attached to {len(lora_layers)} module groups, e.g. {lora_layers[0]}")

    # Step 2: Probe UNTRAINED trajectory baseline across 6 loops
    print("\n" + "=" * 80)
    print("STEP 2: Probing Untrained Looped Trajectory (Baseline)")
    print("=" * 80)
    wrapper_ref: LoopedCoreWrapper = student_model.base_model.model.model.layers[loop_start]
    probe_and_plot(
        model=student_model,
        wrapper=wrapper_ref,
        tokenizer=tokenizer,
        prompt=probe_prompt,
        probe_loops=6,
        title_prefix="Untrained Looped Qwen2.5-0.5B (Before OPSD)",
        save_path="step2_untrained_trajectory.png",
    )

    # Step 3: Run OPSD fine-tuning loop & merge weights
    print("\n" + "=" * 80)
    print("STEP 3: Running On-Policy Self-Distillation (OPSD) Training")
    print("=" * 80)
    optimizer = torch.optim.AdamW([p for p in student_model.parameters() if p.requires_grad], lr=2e-4)

    for epoch in range(1, 6):
        total_loss = 0.0
        for sample in SYNTHETIC_OPSD_DATA:
            total_loss += train_opsd_step(
                student_model=student_model,
                teacher_model=teacher_model,
                tokenizer=tokenizer,
                optimizer=optimizer,
                prompt=sample["prompt"],
                answer_key=sample["privileged_answer_key"],
                max_new_tokens=40,
            )
        gate_val = wrapper_ref.fusion_gate.item()
        emb_norms = [round(x, 4) for x in wrapper_ref.loop_embeddings.weight[:train_loops].norm(dim=-1).tolist()]
        print(
            f"Epoch {epoch}/5 | Avg JSD: {total_loss / len(SYNTHETIC_OPSD_DATA):.4f} "
            f"| fusion_gate: {gate_val:.4f} | loop_emb norms: {emb_norms}"
        )

    merge_and_save_looped_model(student_model, tokenizer, save_dir, loop_start, loop_end, train_loops)

    # Free training models before reload verification
    del student_model, teacher_model
    if device == "cuda":
        torch.cuda.empty_cache()

    # Step 4: Reload merged checkpoint & compare post-training trajectory + generation
    print("\n" + "=" * 80)
    print("STEP 4: Reloading Merged Checkpoint & Verifying Post-OPSD Convergence")
    print("=" * 80)
    inf_model, inf_wrapper = load_looped_for_inference(save_dir, device=device, dtype=dtype, override_loops=3)
    # NOTE: probing 6 loops after training with 3 is an EXTRAPOLATION test: loop_embeddings[3..5]
    # were never trained (still zero), and the core never saw passes 4-6 during OPSD.
    probe_and_plot(
        model=inf_model,
        wrapper=inf_wrapper,
        tokenizer=tokenizer,
        prompt=probe_prompt,
        probe_loops=6,
        title_prefix="OPSD-Trained Looped Qwen2.5-0.5B (After OPSD)",
        save_path="step4_trained_trajectory.png",
    )

    test_inputs = tokenizer(SYNTHETIC_OPSD_DATA[0]["prompt"], return_tensors="pt").to(device)
    for k in (1, 3, 6):
        inf_wrapper.num_loops = k
        with torch.no_grad():
            gen_out = inf_model.generate(
                **test_inputs, max_new_tokens=64, do_sample=False, use_cache=False, pad_token_id=tokenizer.eos_token_id
            )
        print(f"\nSample Inference Output ({k} loop{'s' if k > 1 else ''}):")
        print(tokenizer.decode(gen_out[0][test_inputs["input_ids"].shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
