"""
qwen_moe_quant.py — REAL selective int8 quantization for Qwen MoE models
=========================================================================
Supports Qwen1.5-MoE-A2.7B-Chat (default, 24 layers, 60 experts + shared expert)
and Qwen3-30B-A3B (--model, 48 layers, 128 experts, no shared expert).

Follows the safe-band method from moe-safe-band-quantization, but stores the
weights as real int8 instead of simulating it (quantize -> dequantize -> fp16).

Pipeline:
  1. Inspect   — break the model into its general layers (attention, router,
                 routed experts, shared expert, norms, embeddings) and size them.
  2. Baseline  — BF16 perplexity, top-1 predictions, generation speed.
  3. Search    — single-layer ablation: int8 one decoder layer at a time and
                 measure the PPL delta. Layers below the threshold = safe band.
  4. Quantize  — convert target weights to int8 + per-channel scales, save to
                 disk as safetensors, free the model, reload from disk.
  5. Compute   — on the reloaded int8 model, run the same benchmark suite as
                 the earlier papers (llm optimise 2): WikiText-2 PPL (full test,
                 2048 window / 1024 stride), ARC-C, PIQA, WinoGrande (500 each),
                 MMLU 5-shot (10 subjects x 100), HellaSwag (300); plus per-layer
                 timing, per-token generation profile and expert activity.

Placement (same for BF16 and int8, so speeds are comparable): everything but the
routed experts sits on the GPU; expert blocks fill the remaining GPU budget and
the rest stay in pinned CPU RAM. For each forward only the experts the router
picked are copied to the GPU (expert-aware offloading), not the whole layer.

What gets quantized in a chosen layer (router and norms stay BF16):
  attn    : q/k/v/o projections
  shared  : shared expert gate/up/down projections (Qwen1.5-MoE only)
  experts : all routed experts (fused 3D tensors — bitsandbytes skips these)

The safe band is chosen by single-layer int8 ablation scored on several signals
(KL, top-1 flip, benchmark choice flips, log-likelihood drift, PPL) and selected
by rank. PPL alone does not work: one layer of 48 moves WikiText-2 PPL by ~0.0x%,
which is below the noise of a few-window estimate, so every layer looks "safe".
See the Step 3 section for the details.

Usage:
  python qwen_moe_quant.py --inspect-only
  python qwen_moe_quant.py                              # search + safe_band + all
  python qwen_moe_quant.py --layers 4,5,6,7 --configs safe_band
  python qwen_moe_quant.py --layers 4 --configs safe_band --wiki-windows 4 --n-items 20   # quick run
  python qwen_moe_quant.py --model ./models/Qwen3-30B-A3B-Instruct-2507

  # iterate on the safe band only: no quantize, no 56 GB save/reload
  python qwen_moe_quant.py --configs safe_band --search-only --gpu-gb 60
  # take a fixed budget of the least-sensitive layers instead of the knee cut
  python qwen_moe_quant.py --configs safe_band --select topk:12 --gpu-gb 60
  # weight the signals yourself (here: KL only), or add 5-shot MMLU to the probe
  python qwen_moe_quant.py --configs safe_band --search-weights kl=1,top1=0,flip=0,ll=0,ppl=0
  python qwen_moe_quant.py --configs safe_band --search-bench arc,piqa,winogrande,hellaswag,mmlu

Output: Qwen1.5-MoE -> qwen_moe_quant_output/ and models/qwen-moe-int8-<config>/
        other models -> <model>_quant_output/ and models/<model>-int8-<config>/
"""

import argparse
import gc
import json
import math
import os
import statistics
import threading
import time

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Fused int8 MoE kernel (decode path)
# ---------------------------------------------------------------------------
# The per-expert Python loop below costs two host syncs per expert per layer
# (.tolist() and torch.where), and dequantize->matmul reads the int8 weight AND
# writes a BF16 copy, which is strictly more memory traffic than just reading
# BF16. That is why int8 came out slower than the baseline. During decode each
# routed expert sees a single token, so the matmul is a GEMV: this kernel reads
# the int8 weight straight out of HBM and folds the per-channel scale into the
# fp32 accumulator, so int8 moves half the bytes and no BF16 copy ever exists.
FAST_MOE = os.environ.get("FAST_MOE", "1") != "0"
FAST_MOE_MAX_PAIRS = int(os.environ.get("FAST_MOE_MAX_PAIRS", "256"))
FAST_MOE_BN = int(os.environ.get("FAST_MOE_BN", "256"))
FAST_MOE_BK = int(os.environ.get("FAST_MOE_BK", "256"))
FAST_MOE_WARPS = int(os.environ.get("FAST_MOE_WARPS", "8"))

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:
    HAVE_TRITON = False

if HAVE_TRITON:

    @triton.jit
    def _moe_gemv_i8_kernel(X, Q, S, Y, EIDX, H, N, sq_e, sq_n,
                            KPT: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        """y[p, n] = sum_k x[p // KPT, k] * q[eidx[p], n, k] * s[eidx[p], n]"""
        pid_p = tl.program_id(0)
        pid_n = tl.program_id(1)
        e = tl.load(EIDX + pid_p).to(tl.int64)
        row = pid_p // KPT
        offs_n = pid_n * BN + tl.arange(0, BN)
        nm = offs_n < N
        acc = tl.zeros((BN,), dtype=tl.float32)
        for k0 in range(0, H, BK):
            offs_k = k0 + tl.arange(0, BK)
            km = offs_k < H
            x = tl.load(X + row * H + offs_k, mask=km, other=0.0).to(tl.float32)
            qp = Q + e * sq_e + offs_n[:, None] * sq_n + offs_k[None, :]
            q = tl.load(qp, mask=nm[:, None] & km[None, :], other=0).to(tl.float32)
            acc += tl.sum(q * x[None, :], axis=1)
        s = tl.load(S + e * N + offs_n, mask=nm, other=0.0).to(tl.float32)
        tl.store(Y + pid_p * N + offs_n, (acc * s).to(Y.dtype.element_ty), mask=nm)

    def moe_gemv_i8(x, q, s, eidx, kpt=1):
        """x (T,H) bf16 contiguous; q (E,N,H) int8; s (E,N) fp32; eidx (P,) with
        P = T*kpt -> y (P,N). Row p reads token p // kpt, so the top-k expansion
        costs nothing."""
        H = x.shape[-1]
        N = q.shape[1]
        P = eidx.numel()
        y = torch.empty(P, N, device=x.device, dtype=x.dtype)
        _moe_gemv_i8_kernel[(P, triton.cdiv(N, FAST_MOE_BN))](
            x, q, s, y, eidx, H, N, q.stride(0), q.stride(1),
            KPT=kpt, BN=FAST_MOE_BN, BK=FAST_MOE_BK,
            num_warps=FAST_MOE_WARPS, num_stages=3)
        return y


MODEL_DIR = "./models/Qwen1.5-MoE-A2.7B-Chat"
OUT_DIR = "./qwen_moe_quant_output"
CKPT_ROOT = "./models"
CKPT_PREFIX = "qwen-moe"


def set_model(model_dir):
    """Point MODEL_DIR / OUT_DIR / CKPT_PREFIX at a model. Qwen1.5-MoE keeps its
    original output names so earlier results and checkpoints line up."""
    global MODEL_DIR, OUT_DIR, CKPT_PREFIX
    MODEL_DIR = model_dir.rstrip("/")
    short = os.path.basename(MODEL_DIR)
    if short != "Qwen1.5-MoE-A2.7B-Chat":
        OUT_DIR = f"./{short}_quant_output"
        CKPT_PREFIX = short.lower()


def model_name():
    return os.path.basename(MODEL_DIR)
DTYPE = torch.bfloat16

GEN_PROMPTS = [
    "Explain what a mixture-of-experts language model is in two sentences.",
    "Write a Python function that checks whether a number is prime.",
    "What causes the seasons on Earth?",
]


# ---------------------------------------------------------------------------
# Int8 quantization (same scheme as moe-safe-band-quantization)
# ---------------------------------------------------------------------------

def quantize_int8(w):
    """Per-output-channel symmetric absmax int8. Returns (int8 weights, fp32 scale)."""
    w = w.float()
    scale = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    q = (w / scale).round().clamp(-128, 127).to(torch.int8)
    return q, scale


def dequantize(q, scale, dtype):
    return (q.float() * scale).to(dtype)


class Int8Linear(nn.Module):
    """Linear layer whose weight is stored as int8 + scale; dequantized per call."""

    def __init__(self, in_features, out_features, bias, device=None):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.register_buffer("weight_q", torch.empty(out_features, in_features, dtype=torch.int8, device=device))
        self.register_buffer("weight_scale", torch.empty(out_features, 1, dtype=torch.float32, device=device))
        self.bias = nn.Parameter(torch.empty(out_features, dtype=DTYPE, device=device)) if bias else None

    @classmethod
    def from_linear(cls, lin):
        m = cls(lin.in_features, lin.out_features, lin.bias is not None, lin.weight.device)
        q, s = quantize_int8(lin.weight.data)
        m.weight_q.copy_(q)
        m.weight_scale.copy_(s)
        if lin.bias is not None:
            m.bias.data.copy_(lin.bias.data)
        return m

    def forward(self, x):
        return F.linear(x, dequantize(self.weight_q, self.weight_scale, x.dtype), self.bias)


class OffloadableExperts(nn.Module):
    """Routed experts whose weights may sit on the GPU or in pinned CPU RAM.
    Forward mirrors Qwen2MoeExperts/Qwen3MoeExperts.forward, but fetches weights per expert, so
    when the block lives in CPU RAM only the experts the router picked are copied
    to the GPU (4 of 60 per token during decoding) instead of the whole layer."""

    def expert_weights(self, e, device, dtype):
        raise NotImplementedError

    def fast_decode(self, x, eidx, k):
        """x (T,H) tokens; eidx (T*k,) the expert of each (token, slot) pair,
        pair p belonging to token p // k. Returns (T*k, H), or None when the
        subclass has no fast path (then the caller falls back to the loop)."""
        return None

    def forward(self, hidden_states, top_k_index, top_k_weights):
        T = hidden_states.shape[0]
        k = top_k_index.shape[-1]
        if FAST_MOE and T * k <= FAST_MOE_MAX_PAIRS:
            # No host sync anywhere on this path: the router indices stay on the GPU.
            valid = top_k_index < self.num_experts
            eidx = torch.where(valid, top_k_index, torch.zeros_like(top_k_index))
            out = self.fast_decode(hidden_states.contiguous(),
                                   eidx.reshape(-1).to(torch.int32).contiguous(), k)
            if out is not None:
                # rows are ordered pair = token * k + slot, so the scatter-add
                # back to tokens is just a reshape and a sum over the slot axis
                w = (top_k_weights * valid.to(top_k_weights.dtype)).unsqueeze(-1)
                return (out.view(T, k, -1) * w).sum(1).to(hidden_states.dtype)

        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().flatten().tolist()

        dtype = hidden_states.dtype
        for e in expert_hit:
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            current_state = hidden_states[token_idx]
            w_gu, w_down = self.expert_weights(e, hidden_states.device, dtype)
            gate, up = F.linear(current_state, w_gu).chunk(2, dim=-1)
            current = F.linear(self.act_fn(gate) * up, w_down)
            current = current * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current.to(dtype))
        return final_hidden_states


class BF16Experts(OffloadableExperts):
    """Wraps the original BF16 expert Parameters (same names, so state dicts and
    the safe-band search still work) with the offload-aware forward."""

    def __init__(self, ex):
        super().__init__()
        self.num_experts = ex.gate_up_proj.shape[0]
        self.act_fn = ex.act_fn
        self.gate_up_proj = ex.gate_up_proj
        self.down_proj = ex.down_proj

    def expert_weights(self, e, device, dtype):
        return (self.gate_up_proj[e].to(device, dtype, non_blocking=True),
                self.down_proj[e].to(device, dtype, non_blocking=True))

    def fast_decode(self, x, eidx, k):
        if not self.gate_up_proj.is_cuda:
            return None  # offloaded: the loop copies only the picked experts
        idx = eidx.long()
        x = x.repeat_interleave(k, dim=0) if k > 1 else x
        h = torch.bmm(x.unsqueeze(1), self.gate_up_proj[idx].transpose(1, 2)).squeeze(1)
        g, u = h.chunk(2, dim=-1)
        return torch.bmm((self.act_fn(g) * u).unsqueeze(1),
                         self.down_proj[idx].transpose(1, 2)).squeeze(1)


class Int8Experts(OffloadableExperts):
    """Int8 routed experts. Int8 bytes are what gets copied to the GPU; they are
    dequantized there, one expert at a time, so no full BF16 copy ever exists."""

    def __init__(self, ref):
        super().__init__()
        n_exp, i2, hidden = ref.gate_up_proj.shape
        inter = ref.down_proj.shape[2]
        dev = ref.gate_up_proj.device
        self.num_experts = n_exp
        self.act_fn = ref.act_fn
        self.register_buffer("gate_up_q", torch.empty(n_exp, i2, hidden, dtype=torch.int8, device=dev))
        self.register_buffer("gate_up_scale", torch.empty(n_exp, i2, 1, dtype=torch.float32, device=dev))
        self.register_buffer("down_q", torch.empty(n_exp, hidden, inter, dtype=torch.int8, device=dev))
        self.register_buffer("down_scale", torch.empty(n_exp, hidden, 1, dtype=torch.float32, device=dev))

    @classmethod
    def from_experts(cls, ex):
        m = cls(ex)
        for e in range(m.num_experts):  # per expert keeps the fp32 temp small
            q, s = quantize_int8(ex.gate_up_proj.data[e])
            m.gate_up_q[e], m.gate_up_scale[e] = q, s
            q, s = quantize_int8(ex.down_proj.data[e])
            m.down_q[e], m.down_scale[e] = q, s
        return m

    def expert_weights(self, e, device, dtype):
        def fetch(t):
            return t[e].to(device, non_blocking=True)
        return (dequantize(fetch(self.gate_up_q), fetch(self.gate_up_scale), dtype),
                dequantize(fetch(self.down_q), fetch(self.down_scale), dtype))

    def fast_decode(self, x, eidx, k):
        if not (HAVE_TRITON and self.gate_up_q.is_cuda):
            return None  # offloaded or no triton: fall back to the loop
        h = moe_gemv_i8(x, self.gate_up_q, self.gate_up_scale.squeeze(-1), eidx, k)
        g, u = h.chunk(2, dim=-1)
        return moe_gemv_i8((self.act_fn(g) * u).contiguous(),
                           self.down_q, self.down_scale.squeeze(-1), eidx)


# ---------------------------------------------------------------------------
# Which weights are targets
# ---------------------------------------------------------------------------

ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
SHARED = ["gate_proj", "up_proj", "down_proj"]
# Qwen3.5-35B-A3B is a hybrid stack: only every full_attention_interval-th layer
# (10 of 40) has a real self_attn with q/k/v/o_proj. The other 30 use a gated
# delta net — linear attention — whose weights are these projections instead.
# They are their own target ("linattn") so that attn,shared,experts means exactly
# what it meant on the pure-attention models. in_proj_a / in_proj_b are left out:
# together they are 0.2M of 33.8M params per layer and they drive the SSM decay
# gates, so there is nothing to win and precision to lose.
LINATTN = ["in_proj_qkv", "in_proj_z", "out_proj"]


def attn_module(layer):
    """(attribute name, module, linear names, target name) for the layer's
    attention block, or (None, None, [], None) when it has neither kind."""
    if hasattr(layer, "self_attn"):
        return "self_attn", layer.self_attn, ATTN, "attn"
    if hasattr(layer, "linear_attn"):
        return "linear_attn", layer.linear_attn, LINATTN, "linattn"
    return None, None, [], None
# Qwen1.5-MoE calls the always-on expert mlp.shared_expert, GLM-4.5 calls it
# mlp.shared_experts (Qwen3-MoE has neither). GLM also keeps its first
# first_k_dense_replace layers dense — layer 0 of GLM-4.5-Air is a plain MLP
# with no routed experts — so every walk over layers has to tolerate a layer
# that has no expert block at all.
SHARED_NAMES = ("shared_expert", "shared_experts")


def shared_expert(layer):
    """(attribute name, module) of the layer's shared expert, or (None, None)."""
    for name in SHARED_NAMES:
        if hasattr(layer.mlp, name):
            return name, getattr(layer.mlp, name)
    return None, None


def routed_experts(layer):
    """The layer's routed-expert block, or None when the layer is dense."""
    return getattr(layer.mlp, "experts", None)


def is_moe(layer):
    return routed_experts(layer) is not None


def n_routed_experts(cfg):
    """Qwen-MoE configs call it num_experts, GLM-4.5 n_routed_experts."""
    cfg = getattr(cfg, "text_config", cfg)
    for key in ("num_experts", "n_routed_experts", "num_local_experts"):
        v = getattr(cfg, key, None)
        if v:
            return v
    raise AttributeError(f"no routed-expert count on {type(cfg).__name__}")


def target_params(layer, targets):
    """(name, param) for every weight that the real quantizer would convert."""
    out = []
    a_name, a_mod, a_lins, a_target = attn_module(layer)
    if a_target in targets:
        out += [(f"{a_name}.{n}.weight", getattr(a_mod, n).weight)
                for n in a_lins if hasattr(a_mod, n)]
    sh_name, sh = shared_expert(layer)
    if "shared" in targets and sh is not None:
        out += [(f"mlp.{sh_name}.{n}.weight", getattr(sh, n).weight) for n in SHARED]
    ex = routed_experts(layer)
    if "experts" in targets and ex is not None:
        out += [("mlp.experts.gate_up_proj", ex.gate_up_proj),
                ("mlp.experts.down_proj", ex.down_proj)]
    return out


def quantize_model(model, layer_ids, targets, empty=False):
    """Swap target modules in the chosen layers for int8 modules.
    empty=True builds uninitialised int8 modules (used when loading from disk)."""
    layers = decoder_layers(model)
    for i in layer_ids:
        layer = layers[i]
        a_name, a_mod, a_lins, a_target = attn_module(layer)
        if a_target in targets:
            for n in a_lins:
                if not hasattr(a_mod, n):
                    continue
                lin = getattr(a_mod, n)
                new = (Int8Linear(lin.in_features, lin.out_features, lin.bias is not None, lin.weight.device)
                       if empty else Int8Linear.from_linear(lin))
                setattr(a_mod, n, new)
        sh_name, sh = shared_expert(layer)
        if "shared" in targets and sh is not None:
            for n in SHARED:
                lin = getattr(sh, n)
                new = (Int8Linear(lin.in_features, lin.out_features, lin.bias is not None, lin.weight.device)
                       if empty else Int8Linear.from_linear(lin))
                setattr(sh, n, new)
        ex = routed_experts(layer)
        if "experts" in targets and ex is not None:
            layer.mlp.experts = Int8Experts(ex) if empty else Int8Experts.from_experts(ex)
        if not empty:
            gc.collect()


@torch.no_grad()
def fake_quantize_layer(layer, targets):
    """Simulated int8 in place (identical numerics to Int8Linear/Int8Experts)."""
    for _, p in target_params(layer, targets):
        if p.ndim == 3:
            for e in range(p.shape[0]):
                q, s = quantize_int8(p.data[e])
                p.data[e].copy_(dequantize(q, s, p.dtype))
        else:
            q, s = quantize_int8(p.data)
            p.data.copy_(dequantize(q, s, p.dtype))


# ---------------------------------------------------------------------------
# Loading, saving, placement
# ---------------------------------------------------------------------------

def decoder(model):
    """The decoder stack itself. Text-only models keep it at model.model;
    multimodal wrappers (Qwen3.5-35B-A3B) nest it under model.model.language_model
    next to the vision tower."""
    inner = model.model
    return getattr(inner, "language_model", inner)


def decoder_layers(model):
    return decoder(model).layers


def auto_class(cfg):
    """The class that matches the checkpoint's key layout. This matters: a
    multimodal checkpoint stores the decoder as model.language_model.layers.*,
    so loading it with AutoModelForCausalLM (which expects model.layers.*)
    matches almost nothing and hands back a randomly initialised model with
    only a warning — 694 of 695 tensors on Qwen3.5-35B-A3B."""
    if hasattr(cfg, "text_config"):
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM


def load_bf16():
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(MODEL_DIR)
    model = auto_class(cfg).from_pretrained(MODEL_DIR, dtype=DTYPE, device_map="cpu")
    return model.eval()


def save_quantized(model, tokenizer, out_dir, quant_meta):
    from safetensors.torch import save_file
    from transformers import GenerationConfig
    os.makedirs(out_dir, exist_ok=True)
    state = {k: v.contiguous() for k, v in model.state_dict().items()}
    save_file(state, os.path.join(out_dir, "model.safetensors"))
    model.config.save_pretrained(out_dir)
    GenerationConfig.from_pretrained(MODEL_DIR).save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    with open(os.path.join(out_dir, "quant_config.json"), "w") as f:
        json.dump(quant_meta, f, indent=2)


def load_quantized(qdir):
    """Rebuild the model skeleton on the meta device, swap in int8 modules,
    then fill everything from the saved safetensors file."""
    from safetensors.torch import load_file
    from transformers import AutoConfig, GenerationConfig
    cfg = AutoConfig.from_pretrained(qdir)
    with open(os.path.join(qdir, "quant_config.json")) as f:
        meta = json.load(f)
    with torch.device("meta"):
        model = auto_class(cfg).from_config(cfg, dtype=DTYPE)
    quantize_model(model, meta["layers"], meta["targets"], empty=True)

    state = load_file(os.path.join(qdir, "model.safetensors"))
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")

    # Non-persistent buffers (rotary inv_freq) are not in the file — rebuild them
    dec = decoder(model)
    rcfg = getattr(cfg, "text_config", cfg)
    dec.rotary_emb = type(dec.rotary_emb)(config=rcfg)
    if hasattr(model.model, "visual") and hasattr(model.model.visual, "rotary_pos_emb"):
        # Qwen3.5's vision rope takes the whole vision_config (it reads
        # rope_parameters from it); the older Qwen2-VL one took a plain dim, and
        # its vision_config has no head_dim, so derive that from the head count.
        vis = model.model.visual.rotary_pos_emb
        vcfg = cfg.vision_config
        import inspect
        if "config" in inspect.signature(type(vis).__init__).parameters:
            model.model.visual.rotary_pos_emb = type(vis)(vcfg)
        else:
            head_dim = getattr(vcfg, "head_dim", None) or vcfg.hidden_size // vcfg.num_heads
            model.model.visual.rotary_pos_emb = type(vis)(head_dim // 2)
    left = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if left:
        raise RuntimeError(f"Tensors still on meta after load: {left[:5]}")
    model.generation_config = GenerationConfig.from_pretrained(qdir)
    return model.eval()


def ckpt_matches(qdir, layer_ids, targets):
    """True when qdir holds an int8 checkpoint quantized exactly this way."""
    cfg = os.path.join(qdir, "quant_config.json")
    if not (os.path.exists(cfg) and os.path.exists(os.path.join(qdir, "model.safetensors"))):
        return False
    try:
        with open(cfg) as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return False
    return sorted(meta.get("layers", [])) == sorted(layer_ids) and meta.get("targets") == targets


def module_bytes(m):
    return sum(t.numel() * t.element_size() for t in list(m.parameters()) + list(m.buffers()))


def pin_module(m):
    """Page-lock a module's CPU tensors so GPU copies run as fast async DMA."""
    try:
        for name, p in m._parameters.items():
            if p is not None:
                p.data = p.data.pin_memory()
        for name, b in m._buffers.items():
            if b is not None:
                m._buffers[name] = b.pin_memory()
        return True
    except RuntimeError:
        return False


def place(model, gpu_gb, n_gpu_experts=None):
    """Expert-aware offloading.
    1. Everything except the routed experts (embeddings, attention, router, shared
       expert, norms, lm_head) goes to the GPU — it is used by every token.
    2. Whole routed-expert blocks fill the rest of the GPU budget, layer by layer.
    3. Expert blocks that don't fit stay in pinned CPU RAM; per forward only the
       experts the router selected are copied over (see OffloadableExperts).
    n_gpu_experts pins the GPU share to an exact number of expert blocks instead
    of filling the byte budget — 24 of 48 is the half-GPU / half-CPU split, and
    it stays half whatever the weights are quantized to. It counts expert blocks,
    not layers, so a model with dense layers (GLM-4.5-Air layer 0) is unaffected.
    Returns (model, placement) with placement[layer] = where its experts live."""
    layers = decoder_layers(model)
    for layer in layers:
        ex = routed_experts(layer)
        if ex is not None and not isinstance(ex, OffloadableExperts) and hasattr(ex, "gate_up_proj"):
            layer.mlp.experts = BF16Experts(ex)

    # Dense layers have no expert block to place; they ride along with the
    # non-expert weights and never appear in the placement map.
    moe = [(i, layer) for i, layer in enumerate(layers) if is_moe(layer)]

    if gpu_gb <= 0 or not torch.cuda.is_available():
        return model.to("cpu"), {i: "cpu" for i, _ in moe}

    dev = torch.device("cuda:0")
    experts = [routed_experts(layer) for _, layer in moe]
    for _, layer in moe:
        layer.mlp._modules["experts"] = None  # .to() skips None children
    model.to(dev)
    budget = gpu_gb * 1024**3 - module_bytes(model)
    if budget < 0:
        raise RuntimeError(f"--gpu-gb {gpu_gb} is too small for the non-expert weights "
                           f"({module_bytes(model) / 1024**3:.2f} GB)")

    if n_gpu_experts is not None:
        n_gpu_experts = max(0, min(int(n_gpu_experts), len(moe)))
        want = sum(module_bytes(ex) for ex in experts[:n_gpu_experts])
        if want > budget:
            raise RuntimeError(
                f"--gpu-expert-layers {n_gpu_experts} needs {want / 1024**3:.2f} GB of expert "
                f"weights but only {budget / 1024**3:.2f} GB of the --gpu-gb {gpu_gb} budget is "
                f"left after the non-expert weights — raise --gpu-gb or lower the split")

    placement = {}
    for pos, ((i, layer), ex) in enumerate(zip(moe, experts)):
        size = module_bytes(ex)
        fits = pos < n_gpu_experts if n_gpu_experts is not None else size <= budget
        if fits:
            ex.to(dev)
            budget -= size
            placement[i] = "gpu"
        else:
            placement[i] = "cpu, expert streaming" + ("" if pin_module(ex) else " (unpinned)")
        layer.mlp._modules["experts"] = ex
    n_gpu = sum(v == "gpu" for v in placement.values())
    status(f"placement: non-expert weights + {n_gpu}/{len(moe)} expert blocks on GPU, "
           f"{len(moe) - n_gpu} streamed from CPU RAM")
    return model, placement


def promote_experts(model, placement, headroom_gb=5.0):
    """Move streamed expert blocks onto the GPU while there is room to spare.

    Called between prompts so a run that started on a busy card keeps claiming
    memory as the other tenant releases it, instead of streaming for hours
    against a GPU that went half idle. Only ever grows: demoting a block would
    have to wait out any in-flight copy, and the win is not worth that.

    headroom_gb is what it refuses to touch — the other tenant fluctuates, and
    activations plus the 151k-row logits still have to fit alongside the weights.

    Safe ONLY while FAST_MOE is off. With the fused kernels on, a resident block
    takes a different kernel than a streamed one (see fast_decode), so growing
    residency mid-run would move the numbers underneath a comparison that is
    supposed to isolate the weights. place()'s pinned count is the tool for that
    case, so this raises rather than quietly biasing a result.
    """
    if FAST_MOE:
        raise RuntimeError(
            "promote_experts needs FAST_MOE=0: with the fused decode kernels on, a "
            "resident expert runs a different kernel than a streamed one, so growing "
            "residency mid-run would change the measured numbers. Pin an exact count "
            "with place(n_gpu_experts=...) instead.")
    if not torch.cuda.is_available():
        return 0
    dev = torch.device("cuda:0")
    headroom = headroom_gb * 1024 ** 3
    moved = 0
    for i, layer in enumerate(decoder_layers(model)):
        if not str(placement.get(i, "")).startswith("cpu"):
            continue                      # already resident, or a dense layer
        ex = routed_experts(layer)
        if ex is None:
            continue
        size = module_bytes(ex)
        if torch.cuda.mem_get_info()[0] - size < headroom:
            break                         # stop at the first block that no longer fits
        try:
            ex.to(dev)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()      # another tenant raced us to it
            break
        placement[i] = "gpu"
        moved += 1
    return moved


def resident_counts(placement):
    """(resident, total) expert blocks, for status lines."""
    return sum(v == "gpu" for v in placement.values()), len(placement)


def free(*objs):
    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def weight_bytes_by_device(model):
    out = {}
    for t in list(model.parameters()) + list(model.buffers()):
        key = str(t.device)
        out[key] = out.get(key, 0) + t.numel() * t.element_size()
    return {k: round(v / 1024**3, 3) for k, v in out.items()}


def dir_size_gb(path):
    total = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)
    return round(total / 1024**3, 3)


def input_device(model):
    return decoder(model).embed_tokens.weight.device


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


START = time.time()


def mem_str():
    rss = psutil.Process().memory_info().rss / 1024**3
    gpu = torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0
    return f"RAM {rss:5.1f} GB | GPU {gpu:5.1f} GB"


_PHASE = "starting up"


def status(msg):
    """Timestamped activity line: elapsed time, process RAM, GPU memory.
    Also records the current phase for the per-second heartbeat below."""
    global _PHASE
    _PHASE = msg
    el = time.strftime("%H:%M:%S", time.gmtime(time.time() - START))
    # Leading \r clears any partial heartbeat line still on the terminal.
    print(f"\r  [{el} | {mem_str()}] {msg}", flush=True)


def start_heartbeat(interval=1.0):
    """Print an updating one-line heartbeat every `interval` seconds so the log
    never goes silent during long CPU compute (per-layer timing, evals,
    quantization). The line shows elapsed time, RAM/GPU, and the current phase.
    interval <= 0 disables it. Returns the threading.Event used to stop it."""
    if interval <= 0:
        return None
    stop = threading.Event()

    def _run():
        while not stop.wait(interval):
            el = time.strftime("%H:%M:%S", time.gmtime(time.time() - START))
            print(f"\r  [{el} | {mem_str()}] … {_PHASE}   ", end="", flush=True)

    threading.Thread(target=_run, daemon=True).start()
    return stop


# ---------------------------------------------------------------------------
# Step 1: inspect the general layers
# ---------------------------------------------------------------------------

def inspect_layers():
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(MODEL_DIR)
    with torch.device("meta"):
        model = auto_class(cfg).from_config(cfg, dtype=DTYPE)
    # A multimodal wrapper keeps num_hidden_layers / num_experts under
    # cfg.text_config; what from_config returns already carries the resolved
    # text config, so read the counts off that instead of special-casing.
    cfg = getattr(model.config, "text_config", model.config)

    groups = {
        "embed_tokens": 0, "attention (q/k/v/o)": 0, "linear attn": 0, "router (gate)": 0,
        "routed experts": 0, "shared expert": 0, "shared expert gate": 0,
        "dense mlp": 0, "norms": 0, "lm_head": 0,
    }
    for name, p in model.named_parameters():
        n = p.numel()
        if "embed_tokens" in name:
            groups["embed_tokens"] += n
        elif "lm_head" in name:
            groups["lm_head"] += n
        elif "self_attn" in name:
            groups["attention (q/k/v/o)"] += n
        elif "linear_attn" in name:
            groups["linear attn"] += n
        elif "mlp.experts" in name:
            groups["routed experts"] += n
        elif "shared_expert_gate" in name:
            groups["shared expert gate"] += n
        elif "shared_expert" in name:
            groups["shared expert"] += n
        elif "mlp.gate." in name:          # the router; mlp.gate_proj is a dense MLP
            groups["router (gate)"] += n
        elif ".mlp." in name:              # GLM keeps its first layers dense
            groups["dense mlp"] += n
        else:
            groups["norms"] += n

    total = sum(groups.values())
    moe_idx = next((i for i, l in enumerate(decoder_layers(model)) if is_moe(l)), 0)
    n_dense = sum(1 for l in decoder_layers(model) if not is_moe(l))
    sh_name, _ = shared_expert(decoder_layers(model)[moe_idx])
    shared = f"1 shared expert (mlp.{sh_name})" if sh_name else "no shared expert"
    dense = f", {n_dense} dense" if n_dense else ""
    print(f"\n  Model: {model_name()}  ({cfg.num_hidden_layers} decoder layers{dense}, "
          f"{n_routed_experts(cfg)} experts, top-{cfg.num_experts_per_tok}, {shared})")
    print(f"\n  {'Component':<22} {'Params':>10} {'%':>7} {'BF16 GB':>9} {'int8 GB':>9}")
    print(f"  {'-' * 61}")
    for k, n in groups.items():
        quantizable = k in ("attention (q/k/v/o)", "linear attn", "routed experts", "shared expert")
        int8 = f"{n / 1024**3:>9.2f}" if quantizable else f"{'(kept)':>9}"
        print(f"  {k:<22} {n / 1e9:>9.3f}B {n / total * 100:>6.1f}% {n * 2 / 1024**3:>9.2f} {int8}")
    print(f"  {'-' * 61}")
    print(f"  {'TOTAL':<22} {total / 1e9:>9.3f}B {'':>7} {total * 2 / 1024**3:>9.2f}")

    per_layer = sum(p.numel() for p in decoder_layers(model)[moe_idx].parameters())
    print(f"\n  Per MoE decoder layer (L{moe_idx}): {per_layer / 1e6:.0f}M params "
          f"= {per_layer * 2 / 1024**3:.2f} GB BF16")
    print(f"  Layer {moe_idx} structure:\n{decoder_layers(model)[moe_idx]}")

    info = {
        "num_layers": cfg.num_hidden_layers, "num_experts": n_routed_experts(cfg),
        "moe_layers": cfg.num_hidden_layers - n_dense, "dense_layers": n_dense,
        "experts_per_token": cfg.num_experts_per_tok, "total_params": total,
        "params_per_layer": per_layer, "components": groups,
    }
    del model
    return info


# ---------------------------------------------------------------------------
# Step 2-5: evaluation
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Paper benchmark suite — same protocol as "llm optimise 2":
#   universal_bench.py (= moe-safe-band-quantization/benchmark.py):
#     WikiText-2 PPL: full test set, 2048-token windows, stride 1024
#     ARC-Challenge / PIQA / WinoGrande: 500 items each (seed 42), 0-shot,
#     summed log-likelihood of each choice
#   olmoe_bench_v2.py:
#     MMLU: 10 subjects x first 100 test items, 5-shot (first 5 validation
#     items), prediction = argmax over the " A"/" B"/" C"/" D" logits
#     HellaSwag: 300 validation items (seed 42), summed log-likelihood
# ---------------------------------------------------------------------------

BENCHMARKS = ["wikitext", "arc", "piqa", "winogrande", "mmlu", "hellaswag"]
MMLU_SUBJECTS = [
    "abstract_algebra", "college_physics", "college_chemistry",
    "college_computer_science", "philosophy", "high_school_european_history",
    "high_school_geography", "college_biology", "clinical_knowledge", "sociology",
]
SUBJECT_TO_DOMAIN = {
    "abstract_algebra": "mathematics", "college_physics": "physics",
    "college_chemistry": "chemistry", "college_computer_science": "computer_science",
    "philosophy": "philosophy", "high_school_european_history": "history",
    "high_school_geography": "geography", "college_biology": "biology",
    "clinical_knowledge": "biology", "sociology": "philosophy",
}
DEFAULT_ITEMS = {"arc": 500, "piqa": 500, "winogrande": 500, "mmlu": 100, "hellaswag": 300}


def progress(prefix, i, n, t0, extra=""):
    el = time.time() - t0
    eta = el / i * (n - i) if i else 0
    print(f"\r      {prefix} {i}/{n} | {extra} | {mem_str()} | {el:.0f}s, ETA {eta:.0f}s   ",
          end="" if i < n else "\n", flush=True)


def load_wikitext_ids(tokenizer):
    from datasets import load_dataset
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(t for t in wt["text"] if t.strip())
    return tokenizer(text, return_tensors="pt").input_ids[0]


@torch.inference_mode()
def wikitext_ppl(model, ids, seq_len=2048, max_windows=None, ref_top1=None, label="WikiText2"):
    """Sliding-window PPL exactly as universal_bench.py: stride = seq_len/2, the
    overlapping first half of each later window is masked, PPL = exp(mean of
    window losses). Also records top-1 predictions for agreement with BF16."""
    dev = input_device(model)
    stride = seq_len // 2
    starts = list(range(0, ids.numel() - seq_len + 1, stride))
    if max_windows:
        starts = starts[:max_windows]
    nlls, preds = [], []
    t0 = time.time()
    for i, begin in enumerate(starts):
        chunk = ids[begin:begin + seq_len].unsqueeze(0).to(dev)
        target = chunk.clone()
        if begin > 0:
            target[:, :stride] = -100
        out = model(chunk, labels=target, use_cache=False)
        nlls.append(out.loss.item())
        scored = (target[0, 1:] != -100).to(out.logits.device)
        preds.append(out.logits[0, :-1][scored].argmax(-1).cpu())
        del out
        progress(label, i + 1, len(starts), t0, f"PPL={math.exp(sum(nlls) / len(nlls)):.4f}")
    avg = sum(nlls) / len(nlls)
    top1 = torch.cat(preds)
    res = {"perplexity": round(math.exp(avg), 4), "avg_nll": round(avg, 6), "windows": len(starts),
           "seq_len": seq_len, "stride": stride, "time_sec": round(time.time() - t0, 1),
           "tok_per_s": round(len(starts) * seq_len / (time.time() - t0), 1)}
    if ref_top1 is not None and ref_top1.numel() == top1.numel():
        res["top1_agreement"] = round((top1 == ref_top1).float().mean().item(), 4)
    return res, top1


def load_benchmarks(names, n_items=None, frac=1.0):
    """Same datasets, splits and seed-42 samples as the earlier scripts.
    `frac` scales every benchmark's item count (e.g. 0.5 = half the paper size)."""
    import numpy as np
    from datasets import load_dataset

    def sample(ds, n):
        idxs = np.random.RandomState(42).choice(len(ds), min(n, len(ds)), replace=False)
        return ds.select(idxs.tolist())

    base = lambda k: min(n_items, DEFAULT_ITEMS[k]) if n_items else DEFAULT_ITEMS[k]
    n = lambda k: max(1, int(round(base(k) * frac)))
    data = {}
    if "arc" in names:
        data["arc"] = sample(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test"), n("arc"))
    if "piqa" in names:
        # ybisk/piqa is a loading script, which datasets>=4 refuses; its parquet
        # conversion has the same 1838 rows in the same order
        data["piqa"] = sample(load_dataset("ybisk/piqa", split="validation",
                                           revision="refs/convert/parquet"), n("piqa"))
    if "winogrande" in names:
        data["winogrande"] = sample(load_dataset("allenai/winogrande", "winogrande_xl",
                                                 split="validation"), n("winogrande"))
    if "hellaswag" in names:
        data["hellaswag"] = sample(load_dataset("Rowan/hellaswag", split="validation"), n("hellaswag"))
    if "mmlu" in names:
        data["mmlu"] = {}
        for subject in MMLU_SUBJECTS:
            test = load_dataset("cais/mmlu", subject, split="test")
            dev = load_dataset("cais/mmlu", subject, split="validation")
            data["mmlu"][subject] = {"test": list(test.select(range(min(n("mmlu"), len(test))))),
                                     "few_shot": list(dev.select(range(min(5, len(dev)))))}
    for k, v in data.items():
        size = sum(len(s["test"]) for s in v.values()) if k == "mmlu" else len(v)
        print(f"    {k}: {size} items")
    return data


def format_mmlu_prompt(row, subject, few_shot_examples):
    """Copied from olmoe_bench_v2.py."""
    subject_str = subject.replace("_", " ")
    prompt = f"The following are multiple choice questions (with answers) about {subject_str}.\n\n"
    for ex in few_shot_examples:
        prompt += f"Question: {ex['question']}\n"
        for j, letter in enumerate(["A", "B", "C", "D"]):
            prompt += f"{letter}. {ex['choices'][j]}\n"
        prompt += f"Answer: {['A', 'B', 'C', 'D'][ex['answer']]}\n\n"
    prompt += f"Question: {row['question']}\n"
    for j, letter in enumerate(["A", "B", "C", "D"]):
        prompt += f"{letter}. {row['choices'][j]}\n"
    prompt += "Answer:"
    return prompt


def ll_request(tokenizer, ctx, completion, max_length):
    """(token ids, index of first scored token), matching log_likelihood_score():
    tokens after the encoded context are the ones scored."""
    ctx_len = len(tokenizer.encode(ctx, add_special_tokens=False)) if ctx else 0
    ids = tokenizer(ctx + completion).input_ids[:max_length]
    return ids, max(ctx_len, 1)


@torch.inference_mode()
def batched_forward(model, tokenizer, seqs, batch_size, label, on_row):
    """Run sequences in right-padded batches (padding sits after the real tokens,
    so with causal attention every row equals its unbatched result). Calls
    on_row(i, hidden_states_of_row, length). The lm_head is applied by the
    caller only to the positions it needs, which keeps memory small."""
    dev = input_device(model)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    t0 = time.time()
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        width = max(len(seqs[i]) for i in idx)
        ids = torch.full((len(idx), width), pad, dtype=torch.long)
        mask = torch.zeros((len(idx), width), dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, :len(seqs[i])] = torch.tensor(seqs[i])
            mask[r, :len(seqs[i])] = 1
        hidden = model.model(input_ids=ids.to(dev), attention_mask=mask.to(dev),
                             use_cache=False).last_hidden_state
        for r, i in enumerate(idx):
            on_row(i, hidden[r], len(seqs[i]))
        del hidden
        progress(label, min(b + batch_size, len(order)), len(order), t0)


def loglikelihoods(model, tokenizer, requests, batch_size, label):
    """Summed log-prob of the scored tokens of each (ids, start) request."""
    out = [0.0] * len(requests)
    head = model.lm_head

    def on_row(i, h, n):
        ids, start = requests[i]
        if start >= n:
            return
        logits = head(h[start - 1:n - 1].to(head.weight.device)).float()
        tgt = torch.tensor(ids[start:n], device=logits.device)
        out[i] = torch.log_softmax(logits, dim=-1).gather(1, tgt[:, None]).sum().item()

    batched_forward(model, tokenizer, [r[0] for r in requests], batch_size, label, on_row)
    return out


def build_choice_requests(tokenizer, name, rows):
    """(requests, spans, answers) for a multiple-choice benchmark. Factored out of
    run_choice_bench so the safe-band probe can score the same items cheaply."""
    requests, spans, answers = [], [], []
    for row in rows:
        if name == "arc":
            reqs = [ll_request(tokenizer, f"Question: {row['question']}\nAnswer:", f" {c}", 2048)
                    for c in row["choices"]["text"]]
            answers.append(row["choices"]["label"].index(row["answerKey"]))
        elif name == "piqa":
            reqs = [ll_request(tokenizer, f"Goal: {row['goal']}\nSolution:", f" {s}", 2048)
                    for s in (row["sol1"], row["sol2"])]
            answers.append(int(row["label"]))
        elif name == "winogrande":
            # whole sentence scored, option substituted for "_" (universal_bench.py)
            reqs = [ll_request(tokenizer, "", row["sentence"].replace("_", o), 512)
                    for o in (row["option1"], row["option2"])]
            answers.append(int(row["answer"]) - 1)
        else:  # hellaswag (olmoe_bench_v2.py)
            ctx = row.get("ctx", row.get("ctx_a", ""))
            reqs = [ll_request(tokenizer, ctx, " " + e, 1024) for e in row["endings"]]
            answers.append(int(row["label"]))
        spans.append((len(requests), len(requests) + len(reqs)))
        requests += reqs
    return requests, spans, answers


def argmax_choices(lls, spans):
    """Index of the highest-likelihood option within each span."""
    return [max(range(a, b), key=lambda j: lls[j]) - a for a, b in spans]


def run_choice_bench(model, tokenizer, name, rows, batch_size):
    """ARC-C, PIQA, WinoGrande, HellaSwag: pick the highest-likelihood choice."""
    requests, spans, answers = build_choice_requests(tokenizer, name, rows)
    t0 = time.time()
    lls = loglikelihoods(model, tokenizer, requests, batch_size, name)
    correct = sum(int(c == a) for c, a in zip(argmax_choices(lls, spans), answers))
    return {"accuracy_pct": round(correct / len(rows) * 100, 2), "correct": correct, "total": len(rows),
            "time_sec": round(time.time() - t0, 1)}


def abcd_token_ids(tokenizer):
    return [tokenizer.encode(f" {c}", add_special_tokens=False)[-1] for c in "ABCD"]


def build_mmlu_seqs(tokenizer, data):
    """(token sequences, [(subject, answer)]) for MMLU's 5-shot prompts."""
    seqs, meta = [], []
    for subject, d in data.items():
        for row in d["test"]:
            seqs.append(tokenizer(format_mmlu_prompt(row, subject, d["few_shot"])).input_ids[:2048])
            meta.append((subject, row["answer"]))
    return seqs, meta


def mmlu_predictions(model, tokenizer, seqs, abcd, batch_size, label="mmlu"):
    """Argmax over the A/B/C/D token logits at each prompt's last position."""
    preds = [0] * len(seqs)
    head = model.lm_head

    def on_row(i, h, n):
        logits = head(h[n - 1:n].to(head.weight.device))[0]
        preds[i] = int(logits[abcd].float().argmax().item())

    batched_forward(model, tokenizer, seqs, batch_size, label, on_row)
    return preds


def run_mmlu(model, tokenizer, data, batch_size):
    abcd = abcd_token_ids(tokenizer)
    seqs, meta = build_mmlu_seqs(tokenizer, data)
    t0 = time.time()
    preds = mmlu_predictions(model, tokenizer, seqs, abcd, batch_size)
    per_subject = {}
    for (subject, ans), p in zip(meta, preds):
        s = per_subject.setdefault(subject, {"correct": 0, "total": 0, "domain": SUBJECT_TO_DOMAIN[subject]})
        s["correct"] += int(p == ans)
        s["total"] += 1
    for s in per_subject.values():
        s["accuracy_pct"] = round(s["correct"] / s["total"] * 100, 2)
    correct = sum(s["correct"] for s in per_subject.values())
    return {"accuracy_pct": round(correct / len(seqs) * 100, 2), "correct": correct, "total": len(seqs),
            "per_subject": per_subject, "time_sec": round(time.time() - t0, 1)}


def run_benchmarks(model, tokenizer, bench_data, args, result, save):
    """Runs each benchmark and saves after every one, like save_checkpoint()."""
    result.setdefault("benchmarks", {})
    for name in ("arc", "piqa", "winogrande", "mmlu", "hellaswag"):
        if name not in bench_data:
            continue
        status(f"[{result['config']}] {name}")
        if name == "mmlu":
            r = run_mmlu(model, tokenizer, bench_data[name], args.bench_batch)
            for subj, s in r["per_subject"].items():
                print(f"        {subj:<32} {s['accuracy_pct']:>6.1f}%")
        else:
            r = run_choice_bench(model, tokenizer, name, bench_data[name], args.bench_batch)
        print(f"      {name}: {r['accuracy_pct']}% ({r['correct']}/{r['total']}) in {r['time_sec'] / 60:.1f} min")
        result["benchmarks"][name] = r
        save()


# ---------------------------------------------------------------------------
# Per-token inference profiling
# ---------------------------------------------------------------------------

class RouterRecorder:
    """Hooks every router (mlp.gate) and keeps the top-k experts it picked for
    the most recent token, so each generated token can be traced to its experts."""

    def __init__(self, model):
        self.layers = decoder_layers(model)
        self.last = {}
        self.handles = [layer.mlp.gate.register_forward_hook(self._hook(i))
                        for i, layer in enumerate(self.layers) if hasattr(layer.mlp, "gate")]

    def _hook(self, i):
        def fn(module, inputs, output):
            _, scores, idx = output
            self.last[i] = (idx[-1], scores[-1])  # last token; moved to CPU after timing
        return fn

    def take(self):
        out = {i: (idx.tolist(), [round(w, 4) for w in sc.float().tolist()])
               for i, (idx, sc) in sorted(self.last.items())}
        self.last = {}
        return out

    def remove(self):
        for h in self.handles:
            h.remove()


class LayerTimer:
    """Wall time of each decoder layer and its attention / MoE parts. Synchronises
    the GPU in every hook, so it runs on its own pass, not during the timed decode.
    Time for CPU-offloaded layers includes streaming their weights to the GPU."""

    def __init__(self, model):
        self.times = {}
        self.handles = []
        for i, layer in enumerate(decoder_layers(model)):
            # "attn" is whichever attention the layer has — a hybrid stack times
            # its gated-delta-net layers in the same column as its self_attn ones.
            _, a_mod, _, _ = attn_module(layer)
            parts = [("layer", layer), ("moe", layer.mlp)]
            if a_mod is not None:
                parts.append(("attn", a_mod))
            for part, mod in parts:
                key = (i, part)
                self.handles.append(mod.register_forward_pre_hook(self._pre(key)))
                self.handles.append(mod.register_forward_hook(self._post(key)))

    def _pre(self, key):
        def fn(module, inputs):
            sync()
            self.times.setdefault(key, []).append(-time.perf_counter())
        return fn

    def _post(self, key):
        def fn(module, inputs, output):
            sync()
            self.times[key][-1] += time.perf_counter()
        return fn

    def mean_ms(self, key):
        t = self.times.get(key, [])
        return sum(t) / len(t) * 1000 if t else 0.0

    def remove(self):
        for h in self.handles:
            h.remove()


def chat_ids(tokenizer, prompt, dev):
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                         tokenize=False, add_generation_prompt=True)
    return tokenizer(text, return_tensors="pt").input_ids.to(dev)


def latency_stats(ms):
    if not ms:
        return {}
    s = sorted(ms)
    mean = sum(s) / len(s)
    return {"mean_ms": round(mean, 2), "median_ms": round(s[len(s) // 2], 2),
            "p95_ms": round(s[min(len(s) - 1, int(len(s) * 0.95))], 2),
            "min_ms": round(s[0], 2), "max_ms": round(s[-1], 2),
            "tok_per_s": round(1000 / mean, 2)}


@torch.inference_mode()
def profile_generation(model, tokenizer, prompt, max_new_tokens, router, show_tokens=True):
    """Greedy decode one token at a time with the KV cache, timing every step."""
    dev = input_device(model)
    ids = chat_ids(tokenizer, prompt, dev)
    eos = set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, list)
              else [model.generation_config.eos_token_id])
    print(f"\n      Prompt: {prompt!r}  ({ids.shape[1]} tokens)")
    if show_tokens:
        print(f"      {'#':>4} {'ms':>9} {'prob':>6} {'GPU GB':>7}  {'experts L0 / L' + str(len(decoder_layers(model)) - 1):<26} token")

    router.take()
    sync()
    t0 = time.perf_counter()
    out = model(input_ids=ids, use_cache=True)
    sync()
    step_ms = (time.perf_counter() - t0) * 1000
    ttft_ms = step_ms

    tokens, generated = [], []
    for step in range(max_new_tokens):
        probs = torch.softmax(out.logits[0, -1].float(), dim=-1)
        prob, nxt = probs.max(-1)
        nxt_id = nxt.item()
        experts = router.take()
        gpu_gb = torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0
        text = tokenizer.decode([nxt_id])
        tokens.append({"step": step, "token_id": nxt_id, "text": text, "ms": round(step_ms, 2),
                       "prob": round(prob.item(), 4), "gpu_gb": round(gpu_gb, 3), "experts": experts})
        if show_tokens:
            first, last = experts.get(0, ([], []))[0], experts.get(max(experts) if experts else 0, ([], []))[0]
            ex = f"{first} / {last}"
            label = "(prefill)" if step == 0 else ""
            print(f"      {step:>4} {step_ms:>9.1f} {prob.item():>6.2f} {gpu_gb:>7.2f}  {ex:<26} {text!r} {label}")
        generated.append(nxt_id)
        if nxt_id in eos:
            break
        sync()
        t0 = time.perf_counter()
        out = model(input_ids=nxt.view(1, 1).to(dev), past_key_values=out.past_key_values, use_cache=True)
        sync()
        step_ms = (time.perf_counter() - t0) * 1000

    decode_ms = [t["ms"] for t in tokens[1:]]
    return {"prompt": prompt, "prompt_tokens": ids.shape[1],
            "response": tokenizer.decode(generated, skip_special_tokens=True),
            "new_tokens": len(tokens), "ttft_ms": round(ttft_ms, 2),
            "prefill_tok_per_s": round(ids.shape[1] / ttft_ms * 1000, 1),
            "decode_latency": latency_stats(decode_ms), "tokens": tokens}


def expert_usage(samples, n_layers, n_experts):
    """How often each expert was picked per layer across all generated tokens."""
    counts = torch.zeros(n_layers, n_experts)
    for s in samples:
        for t in s["tokens"]:
            for layer, (idx, _) in t["experts"].items():
                counts[int(layer), idx] += 1
    rows = []
    for layer in range(n_layers):
        c = counts[layer]
        total = c.sum().item()
        if total == 0:
            continue
        p = c / total
        nz = p[p > 0]
        entropy = -(nz * nz.log()).sum().item() / math.log(n_experts)
        top = torch.topk(c, 3)
        rows.append({"layer": layer, "distinct_experts": int((c > 0).sum().item()),
                     "balance_entropy": round(entropy, 3),
                     "top3": [(int(e), round(v / total, 3)) for v, e in zip(top.values.tolist(), top.indices.tolist())]})
    return rows


def profile_layers(model, tokenizer, placement, n_decode=8):
    """Time each layer over a prefill and a few decode steps."""
    dev = input_device(model)
    ids = chat_ids(tokenizer, GEN_PROMPTS[0], dev)
    timer = LayerTimer(model)
    with torch.inference_mode():
        out = model(input_ids=ids, use_cache=True)
        prefill = {k: v[:] for k, v in timer.times.items()}
        timer.times = {}
        nxt = out.logits[0, -1].argmax().view(1, 1)
        for _ in range(n_decode):
            out = model(input_ids=nxt.to(dev), past_key_values=out.past_key_values, use_cache=True)
            nxt = out.logits[0, -1].argmax().view(1, 1)
    timer.remove()

    rows = []
    for i in range(len(decoder_layers(model))):
        decode = {p: timer.mean_ms((i, p)) for p in ("layer", "attn", "moe")}
        pre = sum(prefill.get((i, "layer"), [0])) * 1000
        rows.append({"layer": i, "device": layer_device(placement, i),
                     "prefill_ms": round(pre, 2), "decode_ms": round(decode["layer"], 2),
                     "decode_attn_ms": round(decode["attn"], 2), "decode_moe_ms": round(decode["moe"], 2)})
    return rows


def layer_device(placement, i):
    return placement.get(i, "?")


def run_eval(name, model, tokenizer, wiki_ids, bench_data, args, placement, ref_top1=None):
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    status(f"[{name}] weights by device (GB): {weight_bytes_by_device(model)}")
    result = {"config": name, "weights_gb_by_device": weight_bytes_by_device(model),
              "expert_blocks_on_gpu": sum(v == "gpu" for v in placement.values()),
              "placement": placement}

    if not args.skip_layer_profile:
        status(f"[{name}] per-layer timing (prefill + 8 decode steps)")
        rows = profile_layers(model, tokenizer, placement)
        print(f"      {'Layer':<6} {'experts on':<22} {'prefill ms':>11} {'decode ms':>10} {'attn ms':>8} {'moe ms':>8}")
        for r in rows:
            print(f"      L{r['layer']:<5} {r['device']:<22} {r['prefill_ms']:>11.1f} {r['decode_ms']:>10.2f} "
                  f"{r['decode_attn_ms']:>8.2f} {r['decode_moe_ms']:>8.2f}")
        print(f"      {'TOTAL':<29} {sum(r['prefill_ms'] for r in rows):>11.1f} "
              f"{sum(r['decode_ms'] for r in rows):>10.2f}")
        result["layer_timing"] = rows

    def save():
        with open(os.path.join(OUT_DIR, f"{name}.json"), "w") as f:
            json.dump(result, f, indent=2)

    top1 = None
    if "wikitext" in args.benchmarks:
        status(f"[{name}] WikiText-2 perplexity (seq_len={args.seq_len}, stride={args.seq_len // 2})")
        ppl, top1 = wikitext_ppl(model, wiki_ids, args.seq_len, args.wiki_windows, ref_top1)
        msg = f"      WikiText2 PPL={ppl['perplexity']:.4f}  ({ppl['windows']} windows, {ppl['tok_per_s']} tok/s)"
        if "top1_agreement" in ppl:
            msg += f"  top-1 agreement with BF16={ppl['top1_agreement'] * 100:.2f}%"
        print(msg)
        result["wikitext2"] = ppl
        save()

    run_benchmarks(model, tokenizer, bench_data, args, result, save)

    if not args.skip_generation:
        status(f"[{name}] per-token generation profile")
        router = RouterRecorder(model)
        # Warm-up so one-time CUDA/kernel setup doesn't land in the first config's timings
        profile_generation(model, tokenizer, GEN_PROMPTS[0], 3, router, show_tokens=False)
        samples = [profile_generation(model, tokenizer, p, args.gen_tokens, router, not args.quiet_tokens)
                   for p in GEN_PROMPTS]
        router.remove()
        all_ms = [t["ms"] for s in samples for t in s["tokens"][1:]]
        decode = latency_stats(all_ms)
        print(f"\n      {'Prompt':<45} {'in tok':>6} {'TTFT ms':>9} {'out tok':>7} {'ms/tok':>8} {'p95':>8} {'tok/s':>7}")
        for s in samples:
            d = s["decode_latency"]
            print(f"      {s['prompt'][:45]:<45} {s['prompt_tokens']:>6} {s['ttft_ms']:>9.1f} {s['new_tokens']:>7} "
                  f"{d.get('mean_ms', 0):>8.1f} {d.get('p95_ms', 0):>8.1f} {d.get('tok_per_s', 0):>7.2f}")
        print(f"      Overall decode: {decode}")
        for s in samples:
            print(f"\n      Q: {s['prompt']}\n      A: {s['response'][:300]!r}")

        usage = expert_usage(samples, len(decoder_layers(model)), n_routed_experts(model.config))
        print(f"\n      Expert activity during generation (balance 1.0 = perfectly even)")
        print(f"      {'Layer':<6} {'distinct':>8} {'balance':>8}  top-3 experts (share)")
        for r in usage:
            top = ", ".join(f"E{e}:{v * 100:.0f}%" for e, v in r["top3"])
            print(f"      L{r['layer']:<5} {r['distinct_experts']:>8} {r['balance_entropy']:>8.3f}  {top}")
        result["generation"] = {"decode_tok_per_s": decode.get("tok_per_s"), "decode_latency": decode,
                                "mean_ttft_ms": round(sum(s["ttft_ms"] for s in samples) / len(samples), 2),
                                "samples": samples, "expert_usage": usage}
        # Store the raw prompt/response text in its own file for easy inspection.
        with open(os.path.join(OUT_DIR, f"{name}_outputs.json"), "w") as f:
            json.dump({"config": name, "model": MODEL_DIR,
                       "outputs": [{"prompt": s["prompt"], "response": s["response"]} for s in samples]},
                      f, indent=2)
        status(f"[{name}] generation outputs saved → {name}_outputs.json")

    if torch.cuda.is_available():
        result["gpu_peak_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 3)
    result["process_ram_gb"] = round(psutil.Process().memory_info().rss / 1024**3, 2)
    save()
    status(f"[{name}] done")
    return result, top1


# ---------------------------------------------------------------------------
# Step 3 — multi-signal safe-band search
# ---------------------------------------------------------------------------
#
# Why PPL alone does not work: WikiText-2 perplexity is a mean over ~2M tokens.
# Quantizing 1 of 48 layers moves it by ~0.0x%, which is at or below the
# sampling noise of a few-window estimate, so an absolute "delta < 0.3%" test
# marks nearly every layer safe. The signals below are measured against the
# BF16 reference on identical inputs, so they see per-token divergence instead
# of a population mean:
#
#   kl    mean KL(BF16 || quantized) over next-token distributions. Continuous
#         and the most discriminative; truncated to the reference's top-K
#         support, which holds almost all the mass of a sharp LM distribution.
#   top1  % of next-token argmax predictions that changed. Thousands of
#         Bernoulli trials, so it resolves far below PPL's noise floor.
#   flip  % of benchmark items whose predicted choice changed, regardless of
#         correctness. Counts every flip, where accuracy only counts the ones
#         that cross the correct/incorrect line.
#   ll    mean |delta log-likelihood| over benchmark options. Continuous
#         version of flip.
#   ppl   kept for reporting and backward compatibility.
#
# Selection is rank-based by default. Absolute thresholds on a quantity this
# small are what produced "every layer is safe"; ranking always yields a
# discriminating band.

SEARCH_SIGNALS = ["kl", "top1", "flip", "ll", "ppl"]
DEFAULT_SEARCH_WEIGHTS = {"kl": 1.0, "top1": 1.0, "flip": 1.0, "ll": 0.5, "ppl": 0.5}
SIGNAL_KEY = {"kl": "kl", "top1": "top1_disagree_pct", "flip": "choice_flip_pct",
              "ll": "ll_mad", "ppl": "abs_ppl_delta_pct"}


def build_probe(tokenizer, wiki_ids, bench_data, args):
    """The fixed probe set, reused for the reference pass and every ablation.
    Small on purpose: it runs 48+ times, so it trades absolute accuracy for
    sensitivity and speed. The full paper-protocol benchmarks still run in
    run_eval once per config."""
    stride = args.seq_len // 2
    starts = list(range(0, wiki_ids.numel() - args.seq_len + 1, stride))[:args.search_windows]
    bench, answers = {}, {}
    names = [b.strip() for b in args.search_bench.split(",") if b.strip()]
    for name in names:
        if name not in bench_data or name == "mmlu":
            continue
        rows = list(bench_data[name])[:args.search_bench_items]
        if rows:
            requests, spans, ans = build_choice_requests(tokenizer, name, rows)
            bench[name] = (requests, spans)
            answers[name] = ans
    # MMLU goes through its own 5-shot prompt path. Opt-in: the prompts are long,
    # and the probe runs once per layer, so it dominates the search cost.
    mmlu = None
    if "mmlu" in names and "mmlu" in bench_data:
        subjects = bench_data["mmlu"]
        per = max(1, args.search_bench_items // max(1, len(subjects)))
        subset = {s: {"test": list(d["test"])[:per], "few_shot": d["few_shot"]}
                  for s, d in subjects.items()}
        mmlu, meta = build_mmlu_seqs(tokenizer, subset)
        answers["mmlu"] = [a for _, a in meta]
    n_items = sum(len(v[1]) for v in bench.values()) + (len(mmlu) if mmlu else 0)
    shown = list(bench) + (["mmlu"] if mmlu else [])
    print(f"    Probe: {len(starts)} WikiText windows, "
          f"{n_items} items from {shown or 'no benchmarks'}, top-K={args.search_topk}")
    return {"starts": starts, "bench": bench, "mmlu": mmlu, "answers": answers}


@torch.inference_mode()
def probe_wikitext(model, ids, probe, args, ref=None, label="probe"):
    """PPL + top-1 predictions, and either capture the reference's top-K
    log-probs (ref=None) or score KL against them."""
    dev = input_device(model)
    stride, seq_len, topk = args.seq_len // 2, args.seq_len, args.search_topk
    nlls, preds, ref_ids, ref_logp = [], [], [], []
    kl_sum, kl_n, pos = 0.0, 0, 0
    t0 = time.time()
    for i, begin in enumerate(probe["starts"]):
        chunk = ids[begin:begin + seq_len].unsqueeze(0).to(dev)
        target = chunk.clone()
        if begin > 0:
            target[:, :stride] = -100
        out = model(chunk, labels=target, use_cache=False)
        nlls.append(out.loss.item())
        scored = (target[0, 1:] != -100).to(out.logits.device)
        lg = out.logits[0, :-1][scored]
        # chunk the softmax: [2047, 151936] in fp32 is ~1.2 GB in one go
        for s in range(0, lg.shape[0], 256):
            logp = torch.log_softmax(lg[s:s + 256].float(), dim=-1)
            preds.append(logp.argmax(-1).cpu())
            n = logp.shape[0]
            if ref is None:
                v, k = logp.topk(topk, dim=-1)
                ref_ids.append(k.cpu())
                ref_logp.append(v.cpu())
            else:
                k = ref["kl_ids"][pos:pos + n].to(logp.device)
                pb = ref["kl_logp"][pos:pos + n].to(logp.device).float()
                kl_sum += (pb.exp() * (pb - logp.gather(1, k))).sum().item()
                kl_n += n
            pos += n
            del logp
        del out, lg
        progress(label, i + 1, len(probe["starts"]), t0,
                 f"PPL={math.exp(sum(nlls) / len(nlls)):.4f}")
    res = {"ppl": math.exp(sum(nlls) / len(nlls)), "top1": torch.cat(preds)}
    if ref is None:
        res["kl_ids"], res["kl_logp"] = torch.cat(ref_ids), torch.cat(ref_logp)
    else:
        res["kl"] = kl_sum / max(kl_n, 1)
    return res


def probe_bench(model, tokenizer, probe, args, label):
    """Per-option log-likelihoods and the resulting choice for each probe item."""
    out = {}
    for name, (requests, spans) in probe["bench"].items():
        lls = loglikelihoods(model, tokenizer, requests, args.bench_batch, f"{label}:{name}")
        out[name] = {"ll": lls, "choices": argmax_choices(lls, spans)}
    if probe.get("mmlu"):
        preds = mmlu_predictions(model, tokenizer, probe["mmlu"], abcd_token_ids(tokenizer),
                                 args.bench_batch, f"{label}:mmlu")
        # no per-option likelihoods here, so mmlu contributes flips but not ll_mad
        out["mmlu"] = {"ll": [], "choices": preds}
    return out


def run_probe(model, tokenizer, wiki_ids, probe, args, ref=None, label="probe"):
    res = probe_wikitext(model, wiki_ids, probe, args, ref, label)
    res["bench"] = probe_bench(model, tokenizer, probe, args, label)
    return res


def probe_deltas(cur, ref, probe):
    """Raw divergence of one ablation from the BF16 reference."""
    m = {"ppl": round(cur["ppl"], 4),
         "ppl_delta_pct": (cur["ppl"] - ref["ppl"]) / ref["ppl"] * 100,
         "kl": cur.get("kl", 0.0),
         "top1_disagree_pct": (cur["top1"] != ref["top1"]).float().mean().item() * 100}
    m["abs_ppl_delta_pct"] = abs(m["ppl_delta_pct"])
    flips = tot = lln = 0
    drift = 0.0
    acc_cur = acc_ref = 0
    for name, c in cur["bench"].items():
        r, answers = ref["bench"][name], probe["answers"][name]
        flips += sum(int(a != b) for a, b in zip(c["choices"], r["choices"]))
        tot += len(c["choices"])
        drift += sum(abs(a - b) for a, b in zip(c["ll"], r["ll"]))
        lln += len(c["ll"])
        acc_cur += sum(int(a == b) for a, b in zip(c["choices"], answers))
        acc_ref += sum(int(a == b) for a, b in zip(r["choices"], answers))
    m["choice_flip_pct"] = flips / tot * 100 if tot else 0.0
    m["ll_mad"] = drift / lln if lln else 0.0
    m["probe_acc_delta_pp"] = (acc_cur - acc_ref) / tot * 100 if tot else 0.0
    m["probe_items"] = tot
    return m


def composite_scores(per_layer, signals, weights):
    """Scale-free sensitivity: each signal divided by its own median across
    layers, then weighted. Self-calibrating, so a signal whose units or
    dynamic range differ cannot dominate, and 1.0 means 'typical layer'."""
    used, scale = [], {}
    for s in signals:
        vals = [abs(r["metrics"].get(SIGNAL_KEY[s], 0.0)) for r in per_layer]
        med = statistics.median(vals) if vals else 0.0
        if med > 0:
            used.append(s)
            scale[s] = med
    for r in per_layer:
        total = wsum = 0.0
        parts = {}
        for s in used:
            w = weights.get(s, 0.0)
            if w <= 0:
                continue
            parts[s] = abs(r["metrics"].get(SIGNAL_KEY[s], 0.0)) / scale[s]
            total += w * parts[s]
            wsum += w
        r["normalized"] = {k: round(v, 4) for k, v in parts.items()}
        r["sensitivity"] = round(total / wsum, 5) if wsum else 0.0
    return used, scale


def select_band(per_layer, args):
    """Pick the safe layers. Rank-based modes cannot degenerate to 'all safe'."""
    mode = args.select
    order = sorted(per_layer, key=lambda r: r["sensitivity"])
    n = len(order)
    if mode.startswith("topk:"):
        k = max(0, min(n, int(mode.split(":", 1)[1])))
        chosen, how = order[:k], f"{k} least-sensitive layers"
    elif mode.startswith("pct:"):
        k = max(0, min(n, int(round(n * float(mode.split(":", 1)[1]) / 100))))
        chosen, how = order[:k], f"least-sensitive {mode.split(':', 1)[1]}% ({k} layers)"
    elif mode == "knee":
        # Largest multiplicative jump in sorted sensitivity. Ratios rather than
        # differences because sensitivity spans orders of magnitude, where
        # absolute gaps only ever find the break before the largest value.
        # Bounds are inclusive and keep the cut inside 15%..90% of the layers,
        # so a single outlier at either end cannot define the band.
        eps = 1e-12
        lo = max(1, int(n * 0.15))
        hi = min(max(2, int(round(n * 0.9))), n - 1)
        gaps = [(math.log((order[i]["sensitivity"] + eps) / (order[i - 1]["sensitivity"] + eps)), i)
                for i in range(lo, hi + 1)]
        cut = max(gaps)[1] if gaps else n
        chosen, how = order[:cut], f"knee cut at {cut}/{n}"
    elif mode == "threshold":
        chosen = [r for r in per_layer if r["metrics"]["abs_ppl_delta_pct"] < args.threshold]
        how = f"abs PPL delta < {args.threshold}% (legacy)"
    elif mode == "sens":
        chosen = [r for r in per_layer if r["sensitivity"] < args.sens_threshold]
        how = f"sensitivity < {args.sens_threshold}"
    else:
        raise ValueError(f"--select {mode!r} not understood")
    safe = sorted(r["layer"] for r in chosen)
    for r in per_layer:
        r["safe"] = r["layer"] in safe
    return safe, how


def safe_band_search(model, tokenizer, wiki_ids, args, probe, ref, targets):
    """Single-layer int8 ablation scored on every enabled signal."""
    layers = decoder_layers(model)
    signals = [s.strip() for s in args.search_signals.split(",") if s.strip()]
    for s in signals:
        if s not in SEARCH_SIGNALS:
            raise ValueError(f"--search-signals: unknown {s!r}, pick from {SEARCH_SIGNALS}")
    weights = dict(DEFAULT_SEARCH_WEIGHTS)
    if args.search_weights:
        for part in args.search_weights.split(","):
            k, v = part.split("=")
            weights[k.strip()] = float(v)

    per_layer = []
    n_probe = min(args.search_limit, len(layers)) if args.search_limit else len(layers)
    if n_probe < len(layers):
        print(f"    --search-limit {n_probe}: only ablating layers 0..{n_probe - 1} of {len(layers)}")
    for i, layer in enumerate(list(layers)[:n_probe]):
        backup = {n: p.data.to("cpu", copy=True) for n, p in target_params(layer, targets)}
        fake_quantize_layer(layer, targets)
        cur = run_probe(model, tokenizer, wiki_ids, probe, args, ref, label=f"L{i}")
        m = probe_deltas(cur, ref, probe)
        # Stored unrounded on purpose: KL can sit around 1e-6, and rounding to a
        # fixed number of decimals would flatten it to 0 and destroy the ranking.
        per_layer.append({"layer": i, "metrics": m})
        print(f"    L{i:<3} KL={m['kl']:.3e}  top1_diff={m['top1_disagree_pct']:.3f}%  "
              f"flip={m['choice_flip_pct']:.2f}%  ll_mad={m['ll_mad']:.4f}  "
              f"dPPL={m['ppl_delta_pct']:+.3f}%")
        with torch.no_grad():
            for n, p in target_params(layer, targets):
                p.data.copy_(backup[n])
        free(backup, cur)

    # The ablation mutates weights in place and restores from a CPU backup. If a
    # restore were ever incomplete, every later layer would be measured against a
    # silently damaged model, so confirm the model still reproduces the reference.
    after = probe_wikitext(model, wiki_ids, probe, args, ref, label="restore check")
    drift_pct = (after["ppl"] - ref["ppl"]) / ref["ppl"] * 100
    restore_ok = abs(drift_pct) < 1e-6 and after["kl"] < 1e-9
    print(f"\n    Restore check: PPL {after['ppl']:.6f} vs reference {ref['ppl']:.6f} "
          f"({drift_pct:+.2e}%), KL={after['kl']:.3e}  "
          f"[{'exact' if restore_ok else 'DRIFTED — results suspect'}]")
    free(after)

    used, scale = composite_scores(per_layer, signals, weights)
    safe, how = select_band(per_layer, args)
    ranked = sorted(per_layer, key=lambda r: r["sensitivity"])
    print(f"\n    Signals used: {used}  (requested {signals})")
    if len(used) < len(signals):
        print(f"    Dropped {[s for s in signals if s not in used]}: zero median, no discrimination")
    print(f"    Selection: {how}\n")
    print(f"    {'rank':>4}  {'layer':>5}  {'sens':>8}  {'KL':>10}  {'top1%':>7}  {'flip%':>6}  safe")
    for rank, r in enumerate(ranked):
        m = r["metrics"]
        print(f"    {rank:>4}  L{r['layer']:<4} {r['sensitivity']:>8.4f}  {m['kl']:>10.3e}  "
              f"{m['top1_disagree_pct']:>7.3f}  {m['choice_flip_pct']:>6.2f}  "
              f"{'SAFE' if r['safe'] else '-'}")
    spread = ranked[-1]["sensitivity"] / ranked[0]["sensitivity"] if ranked[0]["sensitivity"] > 0 else float("inf")
    print(f"\n    Sensitivity spread (most/least sensitive): {spread:.1f}x")
    return safe, per_layer, {"signals_used": used, "weights": weights,
                             "median_scale": scale, "selection": how,
                             "spread": round(spread, 3),
                             "restore_exact": bool(restore_ok),
                             "restore_drift_pct": drift_pct}


def write_summary(summary):
    with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    res = summary["results"]
    base = res["baseline"]
    names = [b for b in ("arc", "piqa", "winogrande", "mmlu", "hellaswag") if b in base.get("benchmarks", {})]
    labels = {"arc": "ARC-C", "piqa": "PIQA", "winogrande": "WinoGrande", "mmlu": "MMLU (5-shot)",
              "hellaswag": "HellaSwag"}

    search = summary.get("search", {})
    lines = [
        f"# {model_name()} — real int8 selective quantization", "",
        "Protocol: same as llm optimise 2 (universal_bench.py + olmoe_bench_v2.py)",
        f"Safe band: {summary.get('safe_band')}", "",
    ]
    if search:
        lines += [
            f"Selected by single-layer int8 ablation over {search.get('windows')} WikiText windows "
            f"and {search.get('probe_items', 0)} benchmark items.",
            f"Signals: `{search.get('signals')}` (used: {search.get('signals_used')}) · "
            f"selection: {search.get('selection')} · "
            f"sensitivity spread: {search.get('spread')}x", "",
            "### Per-layer sensitivity (sorted, least sensitive first)", "",
            "| Layer | Sensitivity | KL | top-1 diff % | choice flip % | ll MAD | ΔPPL % | Safe |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in sorted(search.get("per_layer", []), key=lambda r: r.get("sensitivity", 0)):
            m = r["metrics"]
            lines.append(
                f"| L{r['layer']} | {r.get('sensitivity', 0):.4f} | {m['kl']:.3e} | "
                f"{m['top1_disagree_pct']:.3f} | {m['choice_flip_pct']:.2f} | {m['ll_mad']:.4f} | "
                f"{m['ppl_delta_pct']:+.3f} | {'yes' if r.get('safe') else ''} |")
        lines.append("")
    lines += [
        "## Accuracy", "",
        "| Benchmark | " + " | ".join(res) + " | " + " | ".join(f"Δ {c}" for c in res if c != "baseline") + " |",
        "|---|" + "---|" * (2 * len(res) - 1),
    ]
    if "wikitext2" in base:
        b = base["wikitext2"]["perplexity"]
        vals = [f"{r['wikitext2']['perplexity']:.4f}" if "wikitext2" in r else "-" for r in res.values()]
        deltas = [f"{r['wikitext2']['perplexity'] - b:+.4f}" if "wikitext2" in r else "-"
                  for c, r in res.items() if c != "baseline"]
        lines.append("| WikiText-2 PPL | " + " | ".join(vals + deltas) + " |")
    for n in names:
        b = base["benchmarks"][n]["accuracy_pct"]
        vals = [f"{r['benchmarks'][n]['accuracy_pct']:.2f}%" if n in r.get("benchmarks", {}) else "-"
                for r in res.values()]
        deltas = [f"{r['benchmarks'][n]['accuracy_pct'] - b:+.2f}pp" if n in r.get("benchmarks", {}) else "-"
                  for c, r in res.items() if c != "baseline"]
        lines.append(f"| {labels[n]} | " + " | ".join(vals + deltas) + " |")

    lines += ["", "## Memory and speed", "",
              "| Config | Int8 layers | Disk GB | Weights GB | Expert blocks on GPU | Top-1 agree | TTFT ms | ms/token | Gen tok/s |",
              "|---|---|---|---|---|---|---|---|---|"]
    for c, r in res.items():
        g = r.get("generation", {})
        agree = r.get("wikitext2", {}).get("top1_agreement")
        lines.append(f"| {c} | {len(r.get('layers', []))} | {r.get('disk_gb', '-')} | "
                     f"{sum(r['weights_gb_by_device'].values()):.2f} | {r.get('expert_blocks_on_gpu', '-')} | "
                     f"{f'{agree * 100:.2f}%' if agree else '-'} | {g.get('mean_ttft_ms', '-')} | "
                     f"{g.get('decode_latency', {}).get('mean_ms', '-')} | {g.get('decode_tok_per_s', '-')} |")
    with open(os.path.join(OUT_DIR, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description="Real selective int8 quantization for Qwen MoE models")
    ap.add_argument("--model", default=MODEL_DIR,
                    help="Local model folder (Qwen1.5-MoE-A2.7B-Chat or Qwen3-30B-A3B-Instruct-2507)")
    ap.add_argument("--inspect-only", action="store_true", help="Only print the layer breakdown")
    ap.add_argument("--configs", default="safe_band,all", help="Comma list of: safe_band, all")
    ap.add_argument("--layers", default=None, help="Safe band layers, e.g. 4,5,6,7 (skips the search)")
    ap.add_argument("--targets", default="attn,shared,experts",
                    help="Parts to quantize in each layer, from: attn (q/k/v/o), linattn "
                         "(gated-delta-net projections on hybrid models like Qwen3.5), "
                         "shared (shared expert), experts (routed experts)")
    ap.add_argument("--threshold", type=float, default=0.3,
                    help="Max PPL delta %% for a safe layer (only used by --select threshold)")
    ap.add_argument("--seq-len", type=int, default=2048, help="WikiText window (paper: 2048, stride half)")
    ap.add_argument("--search-windows", type=int, default=8, help="WikiText windows per layer in the search")
    # --- Step 3 safe-band search: signals and selection ---
    ap.add_argument("--search-signals", default="kl,top1,flip,ll,ppl",
                    help="Sensitivity signals to combine, from: " + ", ".join(SEARCH_SIGNALS))
    ap.add_argument("--search-weights", default=None,
                    help="Override signal weights, e.g. kl=2,top1=1,flip=1,ll=0.5,ppl=0")
    ap.add_argument("--select", default="knee",
                    help="How to pick the band: knee | topk:N | pct:P | sens | threshold. "
                         "Rank-based modes cannot degenerate to 'all layers safe'")
    ap.add_argument("--sens-threshold", type=float, default=0.75,
                    help="Max composite sensitivity for --select sens (1.0 = median layer)")
    ap.add_argument("--search-bench", default="arc,piqa,winogrande,hellaswag",
                    help="Benchmarks scored in the per-layer probe. Add mmlu for 5-shot coverage, "
                         "but it is much slower: long prompts, re-run once per layer")
    ap.add_argument("--search-bench-items", type=int, default=64,
                    help="Items per benchmark in the probe (small: it runs once per layer)")
    ap.add_argument("--search-topk", type=int, default=64,
                    help="Top-K support for the truncated KL against the BF16 reference")
    ap.add_argument("--search-limit", type=int, default=None,
                    help="Only ablate the first N layers (debugging the search itself)")
    ap.add_argument("--search-only", action="store_true",
                    help="Stop after the safe-band search: no quantize, no save, no reload. "
                         "Use this to iterate on the selection criterion cheaply")
    ap.add_argument("--wiki-windows", type=int, default=None,
                    help="Limit WikiText windows in the final eval (default: full test set, as in the paper)")
    ap.add_argument("--benchmarks", default=",".join(BENCHMARKS), help="Comma list of: " + ", ".join(BENCHMARKS))
    ap.add_argument("--n-items", type=int, default=None,
                    help="Cap items per benchmark for quick tests (default: paper sizes 500/500/500/100 per subject/300)")
    ap.add_argument("--frac", type=float, default=1.0,
                    help="Scale every benchmark's item count AND WikiText windows (e.g. 0.5 = half the original count)")
    ap.add_argument("--bench-batch", type=int, default=8, help="Sequences per forward pass in the benchmarks")
    ap.add_argument("--gen-tokens", type=int, default=64)
    ap.add_argument("--skip-generation", action="store_true")
    ap.add_argument("--skip-layer-profile", action="store_true", help="Skip per-layer timing")
    ap.add_argument("--quiet-tokens", action="store_true", help="Don't print every generated token")
    ap.add_argument("--heartbeat", type=float, default=1.0,
                    help="Seconds between live heartbeat lines during long compute (0 disables; default 1)")
    ap.add_argument("--gpu-gb", type=float, default=None,
                    help="GPU memory budget for weights (default: free memory minus 4 GB; 0 = CPU only)")
    ap.add_argument("--gpu-expert-layers", type=int, default=None, metavar="N",
                    help="Keep exactly N expert blocks on the GPU and stream the rest from CPU RAM, "
                         "whatever their size (24 of 48 = half GPU / half CPU). Default: fill --gpu-gb")
    ap.add_argument("--out-dir", default=None,
                    help="Where results go (default: <model>_quant_output)")
    ap.add_argument("--reuse-ckpt", action="store_true",
                    help="Reuse an int8 checkpoint on disk when its layers/targets already match "
                         "instead of re-quantizing and rewriting it")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    set_model(args.model)
    if args.out_dir:
        global OUT_DIR
        OUT_DIR = args.out_dir.rstrip("/")
    start_heartbeat(args.heartbeat)
    os.makedirs(OUT_DIR, exist_ok=True)
    targets = [t.strip() for t in args.targets.split(",")]
    args.benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]

    print(f"\n{'=' * 64}\n  STEP 1 — Inspect general layers\n{'=' * 64}")
    layer_info = inspect_layers()
    with open(os.path.join(OUT_DIR, "layer_map.json"), "w") as f:
        json.dump(layer_info, f, indent=2)
    if args.inspect_only:
        return

    if args.gpu_gb is None:
        free_gb = torch.cuda.mem_get_info()[0] / 1024**3 if torch.cuda.is_available() else 0
        args.gpu_gb = max(0.0, round(free_gb - 4, 1))
    print(f"\n  GPU weight budget: {args.gpu_gb} GB (rest of the model goes to CPU RAM)")
    if args.gpu_expert_layers is not None:
        print(f"  Expert split: {args.gpu_expert_layers} expert blocks on GPU, "
              f"the rest streamed from pinned CPU RAM")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    status("loading WikiText-2 and benchmark datasets")
    wiki_ids = load_wikitext_ids(tokenizer)
    # Scale WikiText window count by --frac (only when not explicitly limited).
    if args.wiki_windows is None and args.frac < 1.0:
        full_windows = len(range(0, wiki_ids.numel() - args.seq_len + 1, args.seq_len // 2))
        args.wiki_windows = max(1, int(round(full_windows * args.frac)))
        print(f"  WikiText windows: {args.wiki_windows} ({args.frac:.0%} of {full_windows} full)")
    bench_data = load_benchmarks(args.benchmarks, args.n_items, args.frac)

    summary = {
        "model": MODEL_DIR, "targets": targets, "threshold_pct": args.threshold,
        "protocol": {"benchmarks": args.benchmarks, "seq_len": args.seq_len, "stride": args.seq_len // 2,
                     "wiki_windows": args.wiki_windows or "full", "n_items": args.n_items or DEFAULT_ITEMS},
        "gpu_budget_gb": args.gpu_gb, "gpu_expert_layers": args.gpu_expert_layers,
        "results": {},
    }

    # --- Step 2: baseline (and Step 3: search on the same loaded model) ---
    print(f"\n{'=' * 64}\n  STEP 2 — BF16 baseline\n{'=' * 64}")
    t0 = time.time()
    status("loading BF16 model")
    model, placement = place(load_bf16(), args.gpu_gb, args.gpu_expert_layers)
    print(f"    Loaded in {time.time() - t0:.0f}s")
    base, ref_top1 = run_eval("baseline", model, tokenizer, wiki_ids, bench_data, args, placement)
    base["disk_gb"] = dir_size_gb(MODEL_DIR)
    summary["results"]["baseline"] = base

    if args.layers:
        safe = [int(x) for x in args.layers.split(",")]
    elif "safe_band" in configs:
        print(f"\n{'=' * 64}\n  STEP 3 — Safe band search (single-layer int8 ablation)\n{'=' * 64}")
        probe = build_probe(tokenizer, wiki_ids, bench_data, args)
        status("search reference pass (BF16)")
        ref = run_probe(model, tokenizer, wiki_ids, probe, args, None, label="reference")
        print(f"    Reference PPL ({len(probe['starts'])} windows): {ref['ppl']:.4f}")
        safe, per_layer, meta = safe_band_search(model, tokenizer, wiki_ids, args, probe, ref, targets)
        summary["search"] = {"reference_ppl": round(ref["ppl"], 4), "windows": len(probe["starts"]),
                             "signals": args.search_signals, "select": args.select,
                             "probe_items": sum(len(v[1]) for v in probe["bench"].values()),
                             **meta, "per_layer": per_layer}
        with open(os.path.join(OUT_DIR, "safe_band_search.json"), "w") as f:
            json.dump(summary["search"], f, indent=2)
        free(ref)
    else:
        safe = None
    summary["safe_band"] = safe
    print(f"    Safe band: {safe}")
    free(model)
    model = None

    if args.search_only:
        write_summary(summary)
        print(f"\n  --search-only: stopping before quantization. Results in {OUT_DIR}")
        return

    # --- Step 4 + 5: real quantization, store, reload, compute ---
    n_layers = layer_info["num_layers"]
    for cfg in configs:
        layer_ids = safe if cfg == "safe_band" else list(range(n_layers))
        if not layer_ids:
            print(f"\n  Skipping {cfg}: no layers selected")
            continue
        if cfg == "all" and "safe_band" in summary["results"] and sorted(safe or []) == layer_ids:
            print(f"\n  Skipping 'all': the safe band already covers every layer (same model as safe_band)")
            continue
        print(f"\n{'=' * 64}\n  STEP 4/5 — {cfg}: int8 on {len(layer_ids)}/{n_layers} layers\n{'=' * 64}")
        qdir = os.path.join(CKPT_ROOT, f"{CKPT_PREFIX}-int8-{cfg.replace('_', '-')}")

        if args.reuse_ckpt and ckpt_matches(qdir, layer_ids, targets):
            print(f"    Reusing the int8 checkpoint already on disk at {qdir}")
        else:
            t0 = time.time()
            status(f"loading BF16 model to quantize {len(layer_ids)} layers")
            model = load_bf16()
            quantize_model(model, layer_ids, targets)
            print(f"    Quantized in {time.time() - t0:.0f}s, saving to {qdir} ...")
            save_quantized(model, tokenizer, qdir, {"bits": 8, "scheme": "per-channel symmetric absmax",
                                                    "layers": layer_ids, "targets": targets})
            free(model)
            model = None
        disk = dir_size_gb(qdir)
        print(f"    On disk: {disk} GB (BF16 original: {base['disk_gb']} GB)")

        t0 = time.time()
        status(f"reloading int8 model from {qdir}")
        model, placement = place(load_quantized(qdir), args.gpu_gb, args.gpu_expert_layers)
        print(f"    Reloaded int8 model from disk in {time.time() - t0:.0f}s")
        res, _ = run_eval(cfg, model, tokenizer, wiki_ids, bench_data, args, placement, ref_top1)
        res.update({"layers": layer_ids, "disk_gb": disk, "checkpoint": qdir})
        summary["results"][cfg] = res
        with open(os.path.join(OUT_DIR, f"{cfg}.json"), "w") as f:
            json.dump(res, f, indent=2)
        free(model)
        model = None

    write_summary(summary)
    print(f"\n  Saved results to {OUT_DIR}")


if __name__ == "__main__":
    main()
