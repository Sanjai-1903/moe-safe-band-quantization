# Sensitivity-guided (safe-band) quantization for MoE models with llm-compressor
# ==============================================================================
# llm-compressor already lets you keep chosen layers at full precision via the
# `ignore` list — but you have to decide *which* layers by hand. This example
# measures each decoder layer's sensitivity to int8, automatically, and quantizes
# ONLY the least-sensitive ("safe band") layers, keeping the rest (and the router
# gates) at full precision.
#
# This turns "mixed precision" from a manual choice into a measured one.
#
#   python sensitivity_guided_moe_example.py
#
# Drop-in: it produces a standard W8A8 compressed-tensors model, loadable by vLLM.

import re

import torch
from compressed_tensors.offload import dispatch_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.utils import load_context

# ------------------------------------------------------------------ settings
MODEL_ID = "Qwen/Qwen1.5-MoE-A2.7B-Chat"   # any decoder-only MoE works
SCHEME = "W8A8"                             # int8 weights + int8 activations
SAFE_FRACTION = 0.5                         # quantize this fraction of layers (the safest)
N_PROBE_BATCHES = 4                         # tiny probe; raise for a sharper ranking
PROBE_SEQ_LEN = 512
# gates stay full precision — they are tiny and routing is sensitive to them
ALWAYS_IGNORE = ["lm_head", "re:.*mlp.gate$", "re:.*mlp.shared_expert_gate$"]


# ------------------------------------------------- step 1: load the bf16 model
with load_context():   # load_context makes MoE modules calibratable
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model.eval()

layers = model.model.layers
n_layers = len(layers)
device = next(model.parameters()).device


# -------------------------------------- step 2: a small fixed calibration set
text = (
    "Large language models route each token through a mixture of experts. "
    "Quantization reduces memory by storing weights at lower precision. "
    "Not every layer tolerates this equally.\n\n"
) * 64
ids = tokenizer(text, return_tensors="pt").input_ids[0]
batches = [
    ids[i * PROBE_SEQ_LEN:(i + 1) * PROBE_SEQ_LEN].unsqueeze(0).to(device)
    for i in range(min(N_PROBE_BATCHES, ids.numel() // PROBE_SEQ_LEN))
]


def logprobs(batch):
    with torch.inference_mode():
        return torch.log_softmax(model(batch).logits.float(), dim=-1)


# record the bf16 "ground truth" distribution once
baseline = [logprobs(b) for b in batches]


def simulate_int8(layer):
    """Per-channel absmax int8 on every 2D weight in the layer (quantize ->
    dequantize), so we can measure the precision impact without saving anything.
    Returns the originals so we can restore them."""
    saved = {}
    for name, p in layer.named_parameters():
        if p.ndim < 2:
            continue
        saved[name] = p.data.clone()
        w = p.data.float()
        s = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
        p.data = ((w / s).round().clamp(-128, 127) * s).to(p.dtype)
    return saved


def restore(layer, saved):
    for name, p in layer.named_parameters():
        if name in saved:
            p.data = saved[name]


# ---------------------------- step 3: probe each layer's sensitivity (mean KL)
print(f"\nProbing {n_layers} layers for int8 sensitivity ...")
sensitivity = []
for i in range(n_layers):
    saved = simulate_int8(layers[i])
    kl = 0.0
    for b, base in zip(batches, baseline):
        q = logprobs(b)
        p = base.exp()
        kl += (p * (base - q)).sum(-1).mean().item()
    restore(layers[i], saved)
    kl /= max(len(batches), 1)
    sensitivity.append(kl)
    print(f"  layer {i:>2}: KL={kl:.5f}")

# the safe band = the least-sensitive layers
order = sorted(range(n_layers), key=lambda i: sensitivity[i])
n_safe = max(1, int(round(SAFE_FRACTION * n_layers)))
safe_band = sorted(order[:n_safe])
sensitive = sorted(order[n_safe:])
print(f"\nSafe band (quantized): {safe_band}")
print(f"Kept full precision:   {sensitive}")


# -------------------- step 4: build the ignore list and run llm-compressor
# keep gates + every sensitive layer at full precision; quantize the safe band
ignore = list(ALWAYS_IGNORE)
for i in sensitive:
    ignore.append(rf"re:model\.layers\.{i}\..*")

recipe = GPTQModifier(targets="Linear", scheme=SCHEME, ignore=ignore)

oneshot(
    model=model,
    dataset="perfectblend",
    splits="train[:512]",
    recipe=recipe,
    max_seq_length=2048,
    num_calibration_samples=512,
    save_compressed=True,
)

# ------------------------------------------------------- step 5: sanity-check
print("\n========== SAMPLE GENERATION ==============")
dispatch_model(model)
sample = tokenizer("Hello my name is", return_tensors="pt")
sample = {k: v.to(model.device) for k, v in sample.items()}
out = model.generate(**sample, max_new_tokens=60)
print(tokenizer.decode(out[0]))
print("==========================================")

SAVE_DIR = MODEL_ID.rstrip("/").split("/")[-1] + f"-safeband-{SCHEME}"
model.save_pretrained(SAVE_DIR, save_compressed=True)
tokenizer.save_pretrained(SAVE_DIR)
print(f"\nSaved sensitivity-guided model to: {SAVE_DIR}")
