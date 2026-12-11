"""
deepest_n_control.py - "layer choice, not depth" control for small MoE models
=============================================================================
Goal: show that the sensitivity-picked safe band beats a plain "deepest-N layers"
band at the SAME layer count. This is the one experiment the paper is missing.

It quantizes three bands, all with the SAME number of layers N, and measures how
faithfully each quantized model reproduces the bf16 model:

  safe     : the layers the ablation search picked      (e.g. OLMoE 4,5,6,7)
  deepest  : the last N layers                          (e.g. OLMoE 12,13,14,15)
  random   : N random layers, averaged over a few seeds (a sanity floor)

For each band we report, versus the bf16 baseline:
  eval PPL      - perplexity on the scored positions (lower = closer)
  mean KL       - KL over the baseline's top-64 tokens (lower = closer)
  top-1 agree % - how often the quantized top token == baseline top token

The claim this supports:
  - On OLMoE the safe band is EARLY-MID (4-7), so "deepest" picks the WRONG,
    most-critical layers. If the probe is real, safe should clearly beat deepest.
  - On a depth-aligned model, safe and deepest may tie, which is also fine:
    it shows depth is a shortcut, not the cause.

GPU: batched through MPS/CUDA. --batch-size is the main GPU-utilisation knob;
raise it as high as your memory allows (8 -> 16 -> 32 ...). All the heavy work
(forward, top-k, gather, KL) runs on the GPU; only small summaries hit the CPU.

Same simulated int8 as safe_band_search.py / quantize.py, so numbers line up
with your Phase-1 results.

USAGE (OLMoE, safe band 4,5,6,7 -> N=4):
  python deepest_n_control.py --model allenai/OLMoE-1B-7B-0924 --safe-layers 4,5,6,7 --batch-size 16

USAGE (JetMoE, safe band 7..12 -> N=6):
  python deepest_n_control.py --model jetmoe/jetmoe-8b --safe-layers 7,8,9,10,11,12 --batch-size 8

Output: results/<model>_deepest_n_control.json  + a table printed to screen.
"""

import argparse
import gc
import json
import math
import os
import random

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset


# ----------------------------------------------------------------------------
# helpers copied from your harness so numbers match (same simulated int8)
# ----------------------------------------------------------------------------
def quantize_layer_int8(layer):
    """Per-channel absmax int8, simulated: w -> round(w/scale)*scale, stored fp16.
    Quantizes every 2D weight in the layer (attention, experts, router gate) -
    exactly like safe_band_search.py, so this control is comparable to it."""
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
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    if hasattr(model, "model") and hasattr(model.model, "decoder") and hasattr(model.model.decoder, "layers"):
        return model.model.decoder.layers
    raise ValueError(f"Cannot find layers in {type(model)}")


def save_layer(layer):
    """Keep a copy of a layer's weights so we can undo the quantization."""
    return {n: p.data.clone() for n, p in layer.named_parameters()}


def restore_layer(layer, saved):
    for n, p in layer.named_parameters():
        p.data = saved[n]


def empty_cache(device):
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------
# fixed, deterministic evaluation windows from WikiText-2
# ----------------------------------------------------------------------------
def build_windows(input_ids, n_windows, win_len):
    max_windows = input_ids.shape[0] // win_len
    n_windows = min(n_windows, max_windows)
    return [input_ids[i * win_len:(i + 1) * win_len] for i in range(n_windows)]


# ----------------------------------------------------------------------------
# one BATCHED pass over the windows, all work on-device
#   base_ids is None  -> baseline pass: returns top1, nll, top_ids, top_lp
#   base_ids provided -> arm pass:      returns top1, nll, lp_at_base
#       (arm log-probs gathered at the baseline's top-k token ids, for KL)
# ----------------------------------------------------------------------------
def collect(model, windows, device, score_pos, topk, batch_size, base_ids=None):
    top1_all, nll_all = [], []
    topids_all, toplp_all, lpbase_all = [], [], []
    pos = 0  # running scored-position counter, to line arms up with the baseline

    for b in range(0, len(windows), batch_size):
        batch = windows[b:b + batch_size]
        ids = torch.stack(batch).to(device)                 # (B, L)
        L = ids.shape[1]
        start = L - 1 - score_pos                           # first scored position

        with torch.inference_mode():
            logits = model(ids).logits                      # (B, L, V)
        lp = torch.log_softmax(logits[:, start:L - 1, :].float(), dim=-1)  # (B, S, V)
        B, S, V = lp.shape

        targets = ids[:, start + 1:L]                       # (B, S) the true next tokens
        nll = -lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # (B, S)
        top1 = lp.argmax(dim=-1)                            # (B, S)

        top1_all.append(top1.reshape(-1).cpu())
        nll_all.append(nll.reshape(-1).float().cpu())

        if base_ids is None:
            topv, topi = lp.topk(topk, dim=-1)              # (B, S, topk)
            topids_all.append(topi.reshape(-1, topk).cpu())
            toplp_all.append(topv.reshape(-1, topk).cpu())
        else:
            n = B * S
            bid = base_ids[pos:pos + n].reshape(B, S, topk).to(device)
            lp_at_base = lp.gather(-1, bid)                 # (B, S, topk)
            lpbase_all.append(lp_at_base.reshape(-1, topk).cpu())
            pos += n

        del logits, lp
        empty_cache(device)

    out = {"top1": torch.cat(top1_all), "nll": torch.cat(nll_all)}
    if base_ids is None:
        out["top_ids"] = torch.cat(topids_all)
        out["top_lp"] = torch.cat(toplp_all)
    else:
        out["lp_at_base"] = torch.cat(lpbase_all)
    return out


def ppl_of(rec):
    return math.exp(rec["nll"].mean().item())


def fidelity(base, arm):
    """Compare an arm's pass to the baseline, position by position.
    KL is taken over the baseline's top-k support (same idea as the Phase-2 eval)."""
    agree = (base["top1"] == arm["top1"]).float().mean().item() * 100.0
    p = torch.softmax(base["top_lp"], dim=-1)      # baseline probs on its top-k
    q = torch.softmax(arm["lp_at_base"], dim=-1)   # arm probs at those same tokens
    kl = (p * (torch.log(p + 1e-12) - torch.log(q + 1e-12))).sum(-1).mean().item()
    return kl, agree


def eval_band(model, layers, band, windows, device, score_pos, topk, batch_size, baseline):
    saved = [save_layer(layers[i]) for i in band]
    for i in band:
        quantize_layer_int8(layers[i])
    rec = collect(model, windows, device, score_pos, topk, batch_size, base_ids=baseline["top_ids"])
    for i, s in zip(band, saved):
        restore_layer(layers[i], s)
    del saved
    gc.collect()
    empty_cache(device)
    kl, agree = fidelity(baseline, rec)
    return {"ppl": round(ppl_of(rec), 4), "mean_kl": round(kl, 6), "top1_agree": round(agree, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--safe-layers", required=True,
                    help="comma list of the sensitivity-picked safe band, e.g. 4,5,6,7")
    ap.add_argument("--seeds", default="0,1,2", help="random-band seeds (comma); empty to skip")
    ap.add_argument("--n-windows", type=int, default=40)
    ap.add_argument("--win-len", type=int, default=512)
    ap.add_argument("--score-pos", type=int, default=128)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=8,
                    help="windows per forward pass - raise to use more GPU (8,16,32...)")
    ap.add_argument("--output", default="results")
    args = ap.parse_args()

    safe = [int(x) for x in args.safe_layers.split(",") if x.strip() != ""]
    N = len(safe)

    if torch.backends.mps.is_available():
        device, dtype = "mps", torch.float16
    elif torch.cuda.is_available():
        device, dtype = "cuda", torch.float16
    else:
        device, dtype = "cpu", torch.float32

    print(f"\n  Deepest-N control | model={args.model} | device={device} | batch={args.batch_size}")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, trust_remote_code=True).to(device)
    model.eval()

    layers = get_model_layers(model)
    n_layers = len(layers)
    deepest = list(range(n_layers - N, n_layers))
    print(f"  layers={n_layers}  N={N}")
    print(f"  safe    = {safe}")
    print(f"  deepest = {deepest}")

    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(t for t in wt["text"] if t.strip())
    input_ids = tok(text, return_tensors="pt")["input_ids"][0]
    windows = build_windows(input_ids, args.n_windows, args.win_len)
    print(f"  windows={len(windows)} x {args.win_len} tok | score last {args.score_pos}")

    print("\n  baseline pass (bf16)...")
    baseline = collect(model, windows, device, args.score_pos, args.topk, args.batch_size)
    base_ppl = ppl_of(baseline)
    print(f"  baseline eval PPL = {base_ppl:.4f}")

    results = {"model": args.model, "n_layers": n_layers, "N": N,
               "safe_layers": safe, "deepest_layers": deepest,
               "baseline_ppl": round(base_ppl, 4),
               "config": {"n_windows": len(windows), "win_len": args.win_len,
                          "score_pos": args.score_pos, "topk": args.topk,
                          "batch_size": args.batch_size},
               "arms": {}}

    print("\n  arm        eval_PPL   mean_KL     top1_agree%")
    print("  " + "-" * 46)

    for name, band in [("safe", safe), ("deepest", deepest)]:
        r = eval_band(model, layers, band, windows, device, args.score_pos, args.topk, args.batch_size, baseline)
        results["arms"][name] = r
        print(f"  {name:<9}  {r['ppl']:>8.4f}  {r['mean_kl']:>9.5f}  {r['top1_agree']:>10.2f}")

    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]
    rand_runs = []
    for s in seeds:
        random.seed(s)
        band = sorted(random.sample(range(n_layers), N))
        r = eval_band(model, layers, band, windows, device, args.score_pos, args.topk, args.batch_size, baseline)
        r["layers"] = band
        rand_runs.append(r)
        print(f"  random s{s} {r['ppl']:>8.4f}  {r['mean_kl']:>9.5f}  {r['top1_agree']:>10.2f}   layers={band}")
    if rand_runs:
        results["arms"]["random_mean"] = {
            "ppl": round(float(np.mean([x["ppl"] for x in rand_runs])), 4),
            "mean_kl": round(float(np.mean([x["mean_kl"] for x in rand_runs])), 6),
            "top1_agree": round(float(np.mean([x["top1_agree"] for x in rand_runs])), 2),
            "seeds": rand_runs,
        }

    safe_kl = results["arms"]["safe"]["mean_kl"]
    deep_kl = results["arms"]["deepest"]["mean_kl"]
    print("\n  " + "-" * 46)
    if deep_kl > safe_kl * 1.10:
        print(f"  VERDICT: safe beats deepest (KL {safe_kl:.5f} < {deep_kl:.5f}).")
        print("           -> layer CHOICE matters; the probe is not just depth.")
    elif safe_kl > deep_kl * 1.10:
        print(f"  VERDICT: deepest beats safe (KL {deep_kl:.5f} < {safe_kl:.5f}).")
        print("           -> check the band / probe before publishing.")
    else:
        print(f"  VERDICT: safe ~ deepest (KL {safe_kl:.5f} vs {deep_kl:.5f}).")
        print("           -> depth is a good shortcut on this model (still fine).")

    os.makedirs(args.output, exist_ok=True)
    short = args.model.split("/")[-1]
    out = os.path.join(args.output, f"{short}_deepest_n_control.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  saved: {out}\n")


if __name__ == "__main__":
    main()
