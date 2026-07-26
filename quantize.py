"""
quantize.py — Apply selective int8 quantization to safe-band layers
====================================================================
Loads a model, applies simulated int8 quantization to specified layers,
and optionally runs a quick perplexity check to verify negligible degradation.

Usage:
  python quantize.py --model allenai/OLMoE-1B-7B-0924 --layers 4,5,6,7
  python quantize.py --model jetmoe/jetmoe-8b --layers 7,8,9,10,11,12 --verify
  python quantize.py --model ./local_model --layers 4,5,6,7 --save-path ./quantized_model
"""

import argparse
import gc
import json
import math
import os
import time

import numpy as np


def quantize_layer_int8(layer):
    """Per-channel symmetric absmax int8 quantization (simulated).

    Process: w -> scale = max(|w|)/127 -> w_q = round(w/scale) -> w' = w_q * scale
    The result is stored back as fp16. This measures precision impact without
    requiring native int8 matmul support (e.g., on Apple MPS).
    """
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


def main():
    ap = argparse.ArgumentParser(description="Apply selective int8 quantization")
    ap.add_argument("--model", required=True, help="HuggingFace model ID or local path")
    ap.add_argument("--layers", required=True, help="Comma-separated layer indices, e.g. 4,5,6,7")
    ap.add_argument("--verify", action="store_true", help="Run WikiText2 PPL check after quantization")
    ap.add_argument("--save-path", default=None, help="Save quantized model to this path")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    quant_layers = [int(x.strip()) for x in args.layers.split(",")]

    # Device
    if torch.backends.mps.is_available():
        device, dtype = "mps", torch.float16
    elif torch.cuda.is_available():
        device, dtype = "cuda", torch.float16
    else:
        device, dtype = "cpu", torch.float32

    print(f"\n{'='*60}")
    print(f"  Selective Int8 Quantization")
    print(f"  Model: {args.model}")
    print(f"  Layers: {quant_layers}")
    print(f"  Device: {device}")
    print(f"{'='*60}")

    # Load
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
    print(f"  Total layers: {n_layers}")

    # Quantize
    print(f"\n  Quantizing layers {quant_layers}...")
    total_matrices = 0
    t0 = time.time()
    for idx in quant_layers:
        if idx >= n_layers:
            print(f"  Warning: layer {idx} out of range ({n_layers} layers), skipping")
            continue
        count = quantize_layer_int8(layers[idx])
        total_matrices += count
        print(f"    L{idx}: {count} matrices quantized")

    qt = time.time() - t0
    fraction = len(quant_layers) / n_layers
    print(f"\n  Done: {total_matrices} matrices in {qt:.1f}s")
    print(f"  Quantized fraction: {len(quant_layers)}/{n_layers} = {fraction*100:.1f}%")

    # Verify
    if args.verify:
        from datasets import load_dataset
        print(f"\n  Verifying with WikiText2 PPL...")
        wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n\n".join([t for t in wt["text"] if t.strip()])
        encodings = tokenizer(text, return_tensors="pt", truncation=False)
        input_ids = encodings["input_ids"][0]
        seq_len, stride = 2048, 1024
        nlls = []

        for begin in range(0, input_ids.shape[0] - seq_len + 1, stride):
            end = begin + seq_len
            chunk = input_ids[begin:end].unsqueeze(0).to(device)
            target = chunk.clone()
            if begin > 0:
                target[:, :stride] = -100
            with torch.inference_mode():
                loss = model(chunk, labels=target).loss
            nlls.append(loss.item())

        ppl = math.exp(np.mean(nlls))
        print(f"  Quantized PPL: {ppl:.4f}")

    # Save
    if args.save_path:
        print(f"\n  Saving quantized model to {args.save_path}...")
        model.save_pretrained(args.save_path)
        tokenizer.save_pretrained(args.save_path)
        print(f"  Saved.")

    print(f"\n  Done.")


if __name__ == "__main__":
    main()
