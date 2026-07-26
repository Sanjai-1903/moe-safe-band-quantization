"""
safe_band_search.py — Single-layer ablation to find quantization-safe layers
=============================================================================
For each transformer layer, applies simulated int8 quantization and measures
perplexity delta. Layers with delta < threshold are "safe" for quantization.

Usage:
  python safe_band_search.py --model allenai/OLMoE-1B-7B-0924
  python safe_band_search.py --model jetmoe/jetmoe-8b --threshold 0.5
  python safe_band_search.py --model ./local_model_dir

Output: results/<model_short>_safe_band.json
"""

import argparse
import gc
import json
import math
import os
import sys
import time

import numpy as np


def quantize_layer_int8(layer):
    """Simulated per-channel int8: quantize -> dequantize -> store as fp16.
    Measures precision impact without requiring native int8 hardware support."""
    import torch
    count = 0
    for name, param in list(layer.named_parameters()):
        if param.ndim < 2:
            continue
        w = param.data.float()
        scale = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
        w_q = (w / scale).round().clamp(-128, 127)
        param.data = (w_q * scale).to(param.dtype)
        count += 1
    return count


def get_model_layers(model):
    """Get layer list from common architectures."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    elif hasattr(model, "model") and hasattr(model.model, "decoder"):
        if hasattr(model.model.decoder, "layers"):
            return model.model.decoder.layers
    raise ValueError(f"Cannot find layers in {type(model)}. Add accessor above.")


def compute_ppl(model, tokenizer, device, text, seq_len=2048):
    """Sliding-window perplexity on a text corpus."""
    import torch
    encodings = tokenizer(text, return_tensors="pt", truncation=False)
    input_ids = encodings["input_ids"][0]
    n_tokens = input_ids.shape[0]
    stride = seq_len // 2
    nlls = []

    for begin in range(0, n_tokens - seq_len + 1, stride):
        end = begin + seq_len
        chunk = input_ids[begin:end].unsqueeze(0).to(device)
        target = chunk.clone()
        if begin > 0:
            target[:, :stride] = -100
        with torch.inference_mode():
            loss = model(chunk, labels=target).loss
        nlls.append(loss.item())

    return math.exp(np.mean(nlls))


def main():
    ap = argparse.ArgumentParser(description="Find quantization-safe layers via single-layer ablation")
    ap.add_argument("--model", required=True, help="HuggingFace model ID or local path")
    ap.add_argument("--threshold", type=float, default=0.3,
                    help="Max PPL delta %% to consider a layer safe (default: 0.3)")
    ap.add_argument("--seq-len", type=int, default=2048, help="Sequence length for PPL eval")
    ap.add_argument("--output", default="results", help="Output directory")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset

    # Device selection
    if torch.backends.mps.is_available():
        device, dtype = "mps", torch.float16
    elif torch.cuda.is_available():
        device, dtype = "cuda", torch.float16
    else:
        device, dtype = "cpu", torch.float32

    model_short = args.model.split("/")[-1]
    print(f"\n{'='*60}")
    print(f"  Safe Band Search — Single-Layer Ablation")
    print(f"  Model: {args.model}")
    print(f"  Device: {device} | Threshold: {args.threshold}% PPL delta")
    print(f"{'='*60}")

    # Load tokenizer + model
    print("\n  Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, trust_remote_code=True
    ).to(device)
    model.eval()

    layers = get_model_layers(model)
    n_layers = len(layers)
    print(f"  Layers: {n_layers}")

    # Load WikiText2 for PPL evaluation
    print("  Loading WikiText2...")
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join([t for t in wt["text"] if t.strip()])
    print(f"  Corpus: {len(text)} chars")

    # Step 1: Baseline PPL
    print("\n  Computing baseline PPL...")
    baseline_ppl = compute_ppl(model, tokenizer, device, text, args.seq_len)
    print(f"  Baseline PPL: {baseline_ppl:.4f}")

    # Step 2: Per-layer ablation
    results_per_layer = []
    safe_layers = []

    for layer_idx in range(n_layers):
        print(f"\n  Layer {layer_idx}/{n_layers-1}:", end=" ", flush=True)

        # Save original weights
        original_state = {n: p.data.clone() for n, p in layers[layer_idx].named_parameters()}

        # Quantize this single layer
        n_quantized = quantize_layer_int8(layers[layer_idx])

        # Measure PPL
        quant_ppl = compute_ppl(model, tokenizer, device, text, args.seq_len)
        delta_pct = (quant_ppl - baseline_ppl) / baseline_ppl * 100

        is_safe = abs(delta_pct) < args.threshold
        status = "SAFE" if is_safe else "SKIP"
        print(f"PPL={quant_ppl:.4f} delta={delta_pct:+.3f}% [{status}]")

        if is_safe:
            safe_layers.append(layer_idx)

        results_per_layer.append({
            "layer": layer_idx,
            "ppl": round(quant_ppl, 4),
            "delta_pct": round(delta_pct, 4),
            "matrices_quantized": n_quantized,
            "safe": is_safe,
        })

        # Restore original weights
        for n, p in layers[layer_idx].named_parameters():
            p.data = original_state[n]

        # Memory cleanup
        del original_state
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        elif device == "cuda":
            torch.cuda.empty_cache()

    # Summary
    print(f"\n{'='*60}")
    print(f"  RESULTS")
    print(f"{'='*60}")
    print(f"  Baseline PPL:   {baseline_ppl:.4f}")
    print(f"  Total layers:   {n_layers}")
    print(f"  Safe layers:    {safe_layers} ({len(safe_layers)}/{n_layers} = {len(safe_layers)/n_layers*100:.1f}%)")
    print(f"  Threshold:      {args.threshold}% PPL delta")

    print(f"\n  {'Layer':<8} {'PPL':>10} {'Delta%':>10} {'Status':>8}")
    print(f"  {'-'*36}")
    for r in results_per_layer:
        status = "SAFE" if r["safe"] else "skip"
        print(f"  L{r['layer']:<6} {r['ppl']:>10.4f} {r['delta_pct']:>+10.3f} {status:>8}")

    # Save
    os.makedirs(args.output, exist_ok=True)
    output = {
        "model": args.model,
        "baseline_ppl": round(baseline_ppl, 4),
        "threshold_pct": args.threshold,
        "n_layers": n_layers,
        "safe_layers": safe_layers,
        "quantized_fraction": round(len(safe_layers) / n_layers, 4),
        "per_layer": results_per_layer,
    }
    out_path = os.path.join(args.output, f"{model_short}_safe_band.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Saved: {out_path}")


if __name__ == "__main__":
    main()
