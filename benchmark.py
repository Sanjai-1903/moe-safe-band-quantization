"""
universal_bench.py
==================
Universal benchmark script for MoE research paper.
Runs WikiText2-PPL, ARC-Challenge, PIQA, WinoGrande on ANY model.
Baseline vs int8 safe-band quantization.

USAGE:
  HF_HUB_OFFLINE=1 python universal_bench.py \
      --model allenai/OLMoE-1B-7B-0924 \
      --quant-layers 4,5,6,7 \
      --batch-size 4

  HF_HUB_OFFLINE=1 python universal_bench.py \
      --model jetmoe/jetmoe-8b \
      --quant-layers 7,8,9,10,11,12 \
      --batch-size 4

  HF_HUB_OFFLINE=1 python universal_bench.py \
      --model microsoft/Phi-mini-MoE-instruct \
      --quant-layers 10,11,12,13,14,15,16,17 \
      --batch-size 4

  HF_HUB_OFFLINE=1 python universal_bench.py \
      --model llama-moe/LLaMA-MoE-v1-3_5B-2_8 \
      --quant-layers 8,9,10,11 \
      --batch-size 4

FLAGS:
  --skip-wikitext   Skip WikiText2 perplexity
  --skip-arc        Skip ARC-Challenge
  --skip-piqa       Skip PIQA
  --skip-winogrande Skip WinoGrande
  --only-baseline   Only run baseline (no optimized)
  --only-optimized  Only run optimized (no baseline)
"""

import argparse, json, os, gc, time, sys, math
import numpy as np

# ═══════════════════════════════════════════════════════════════
# UTILS
# ═══════════════════════════════════════════════════════════════

def progress_bar(current, total, width=30, prefix="", suffix=""):
    pct = current / total if total > 0 else 0
    filled = int(width * pct)
    bar = "█" * filled + "░" * (width - filled)
    sys.stdout.write(f"\r  {prefix} |{bar}| {current}/{total} {pct*100:.0f}% {suffix}")
    sys.stdout.flush()
    if current >= total:
        sys.stdout.write("\n")
        sys.stdout.flush()


def quantize_layer_int8(layer):
    """Simulated per-channel int8 quantization (quantize → dequantize → store fp16)."""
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
    """Get layer list from any supported architecture."""
    if hasattr(model, 'model') and hasattr(model.model, 'layers'):
        return model.model.layers
    elif hasattr(model, 'transformer') and hasattr(model.transformer, 'h'):
        return model.transformer.h
    elif hasattr(model, 'model') and hasattr(model.model, 'decoder') and hasattr(model.model.decoder, 'layers'):
        return model.model.decoder.layers
    else:
        raise ValueError(f"Cannot find layers in model architecture: {type(model)}")


def get_model_short_name(model_id):
    """Extract short name for display."""
    return model_id.split("/")[-1]


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="Universal MoE benchmark")
    ap.add_argument("--model", required=True, help="HuggingFace model ID or local path")
    ap.add_argument("--quant-layers", required=True, help="Comma-separated layer indices to quantize, e.g. 4,5,6,7")
    ap.add_argument("--output", default=None, help="Output directory (default: auto)")
    ap.add_argument("--batch-size", type=int, default=4, help="Batch size for multi-choice benchmarks")
    ap.add_argument("--wikitext-seqlen", type=int, default=2048, help="WikiText2 sequence length")
    ap.add_argument("--skip-wikitext", action="store_true")
    ap.add_argument("--skip-arc", action="store_true")
    ap.add_argument("--skip-piqa", action="store_true")
    ap.add_argument("--skip-winogrande", action="store_true")
    ap.add_argument("--only-baseline", action="store_true")
    ap.add_argument("--only-optimized", action="store_true")
    args = ap.parse_args()

    QUANT_LAYERS = [int(x.strip()) for x in args.quant_layers.split(",")]
    MODEL_SHORT = get_model_short_name(args.model)
    BATCH_SIZE = args.batch_size

    if args.output is None:
        args.output = f"./{MODEL_SHORT}_extra_bench"
    os.makedirs(args.output, exist_ok=True)

    configs = []
    if not args.only_optimized:
        configs.append("baseline")
    if not args.only_baseline:
        configs.append(f"optimized_int8")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if torch.backends.mps.is_available():
        device, dtype = "mps", torch.float16
    elif torch.cuda.is_available():
        device, dtype = "cuda", torch.float16
    else:
        device, dtype = "cpu", torch.float32

    print(f"\n{'='*64}")
    print(f"  Universal MoE Benchmark")
    print(f"  Model: {args.model}")
    print(f"  Device: {device}  |  dtype: {dtype}")
    print(f"  Quant layers: {QUANT_LAYERS}")
    print(f"  Configs: {configs}")
    print(f"  Benchmarks: ", end="")
    benches = []
    if not args.skip_wikitext: benches.append("WikiText2")
    if not args.skip_arc: benches.append("ARC-C")
    if not args.skip_piqa: benches.append("PIQA")
    if not args.skip_winogrande: benches.append("WinoGrande")
    print(", ".join(benches))
    print(f"{'='*64}")

    # ─── TOKENIZER ────────────────────────────────────────────
    print(f"\n  Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # ─── LOAD MODEL HELPER ────────────────────────────────────
    def load_model(quantize=False):
        print(f"\n  Loading model to CPU...")
        t0 = time.time()
        m = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=dtype, device_map="cpu", trust_remote_code=True
        )
        print(f"  CPU load: {time.time()-t0:.1f}s")

        print(f"  Moving to {device}...")
        t0 = time.time()
        m = m.to(device)
        m.eval()
        print(f"  Move done: {time.time()-t0:.1f}s")

        if quantize:
            layers = get_model_layers(m)
            n_total = len(layers)
            print(f"\n  Quantizing {len(QUANT_LAYERS)} of {n_total} layers (L{QUANT_LAYERS[0]}-L{QUANT_LAYERS[-1]})...")
            for qi, l_idx in enumerate(QUANT_LAYERS):
                if l_idx >= n_total:
                    print(f"  ⚠ Layer {l_idx} out of range (model has {n_total} layers), skipping")
                    continue
                quantize_layer_int8(layers[l_idx])
                progress_bar(qi + 1, len(QUANT_LAYERS), prefix="Quantizing")

        # Warmup
        _ = m(tokenizer("warmup", return_tensors="pt")["input_ids"].to(device))
        if device == "mps":
            torch.mps.synchronize()
            print(f"  MPS memory: {torch.mps.current_allocated_memory()/1e9:.2f} GB")
        return m

    # ─── LOAD DATASETS ────────────────────────────────────────
    from datasets import load_dataset

    # WikiText2
    wikitext_data = None
    if not args.skip_wikitext:
        print(f"\n  Loading WikiText2...")
        try:
            wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
            wikitext_text = "\n\n".join([t for t in wt["text"] if t.strip()])
            wikitext_data = wikitext_text
            print(f"    WikiText2: {len(wikitext_text)} chars")
        except Exception as e:
            print(f"    WikiText2: SKIPPED ({e})")

    # ARC-Challenge
    arc_data = None
    if not args.skip_arc:
        print(f"\n  Loading ARC-Challenge...")
        try:
            arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
            rng = np.random.RandomState(42)
            idxs = rng.choice(len(arc), min(500, len(arc)), replace=False)
            arc_data = arc.select(idxs.tolist())
            print(f"    ARC-C: {len(arc_data)} items")
        except Exception as e:
            print(f"    ARC-C: SKIPPED ({e})")

    # PIQA
    piqa_data = None
    if not args.skip_piqa:
        print(f"\n  Loading PIQA...")
        try:
            piqa = load_dataset("ybisk/piqa", split="validation")
            rng = np.random.RandomState(42)
            idxs = rng.choice(len(piqa), min(500, len(piqa)), replace=False)
            piqa_data = piqa.select(idxs.tolist())
            print(f"    PIQA: {len(piqa_data)} items")
        except Exception as e:
            print(f"    PIQA: SKIPPED ({e})")

    # WinoGrande
    wino_data = None
    if not args.skip_winogrande:
        print(f"\n  Loading WinoGrande...")
        try:
            wino = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
            rng = np.random.RandomState(42)
            idxs = rng.choice(len(wino), min(500, len(wino)), replace=False)
            wino_data = wino.select(idxs.tolist())
            print(f"    WinoGrande: {len(wino_data)} items")
        except Exception as e:
            print(f"    WinoGrande: SKIPPED ({e})")

    # ─── BENCHMARK FUNCTIONS ──────────────────────────────────
    model = None  # set per config

    def compute_wikitext_ppl(text, seq_len=2048):
        """Sliding-window PPL on WikiText2 with OOM fallback."""
        encodings = tokenizer(text, return_tensors="pt", truncation=False)
        input_ids = encodings["input_ids"][0]
        n_tokens = input_ids.shape[0]
        stride = seq_len // 2
        nlls = []
        n_chunks = max(1, (n_tokens - seq_len) // stride + 1)

        for i, begin in enumerate(range(0, n_tokens - seq_len + 1, stride)):
            end = begin + seq_len
            chunk = input_ids[begin:end].unsqueeze(0).to(device)
            target = chunk.clone()
            # mask first half of stride to avoid double-counting
            if begin > 0:
                target[:, :stride] = -100
            try:
                with torch.inference_mode():
                    loss = model(chunk, labels=target).loss
                nlls.append(loss.item())
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"\n  ⚠ OOM on chunk {i} — skipping")
                    gc.collect()
                    if device == "mps":
                        torch.mps.empty_cache()
                    continue
                raise
            progress_bar(i + 1, n_chunks, prefix="WikiText2-PPL",
                         suffix=f"nll={np.mean(nlls):.4f}")
            if (i + 1) % 20 == 0:
                gc.collect()
                if device == "mps":
                    torch.mps.empty_cache()

        ppl = math.exp(np.mean(nlls))
        return ppl, np.mean(nlls)

    def log_likelihood_score(ctx, completion):
        """Compute log-likelihood of completion given context (vectorized, single)."""
        ctx_ids = tokenizer.encode(ctx, add_special_tokens=False)
        full = ctx + completion
        enc = tokenizer(full, return_tensors="pt", truncation=True, max_length=2048)
        input_ids = enc["input_ids"].to(device)

        with torch.inference_mode():
            logits = model(input_ids).logits[0].float()

        log_probs = torch.log_softmax(logits, dim=-1)
        ctx_len = len(ctx_ids)
        start = max(ctx_len - 1, 0)
        # Vectorized scoring
        target_ids = input_ids[0, start+1:]
        token_lps = log_probs[start:-1].gather(1, target_ids.unsqueeze(-1)).squeeze(-1)
        ll = token_lps.sum().item()
        del input_ids, logits, log_probs, token_lps
        return ll

    def log_likelihood_batched(ctx, completions):
        """Batched log-likelihood scoring with progressive batch reduction on OOM."""
        batch_sz = len(completions)

        while batch_sz >= 1:
            try:
                results = []
                for chunk_start in range(0, len(completions), batch_sz):
                    chunk = completions[chunk_start:chunk_start + batch_sz]
                    full_texts = [ctx + c for c in chunk]
                    ctx_len = len(tokenizer.encode(ctx, add_special_tokens=False))
                    enc = tokenizer(
                        full_texts, return_tensors="pt", truncation=True,
                        max_length=2048, padding=True
                    )
                    input_ids = enc["input_ids"].to(device)
                    attention_mask = enc["attention_mask"].to(device)

                    with torch.inference_mode():
                        logits = model(input_ids, attention_mask=attention_mask).logits.float()

                    log_probs = torch.log_softmax(logits, dim=-1)
                    target_ids = input_ids[:, 1:]
                    pred_logprobs = log_probs[:, :-1, :]
                    token_logprobs = torch.gather(
                        pred_logprobs, dim=2, index=target_ids.unsqueeze(-1)
                    ).squeeze(-1)

                    # Mask: only score completion tokens
                    comp_mask = attention_mask[:, 1:].clone()
                    for ci in range(len(chunk)):
                        n_pad = (attention_mask[ci] == 0).sum().item()
                        ctx_end = n_pad + ctx_len
                        if ctx_end - 1 > 0:
                            comp_mask[ci, :max(ctx_end - 1, 0)] = 0

                    lls = (token_logprobs * comp_mask).sum(dim=1)
                    results.extend(lls.cpu().tolist())
                    del input_ids, attention_mask, logits, log_probs, pred_logprobs, token_logprobs, lls
                return results

            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    gc.collect()
                    if device == "mps":
                        torch.mps.empty_cache()
                    new_sz = batch_sz - 1
                    if new_sz < 1:
                        print(f"\n  ⚠ OOM at batch=1 — single inference fallback")
                        return [log_likelihood_score(ctx, c) for c in completions]
                    print(f"\n  ⚠ OOM — reducing batch {batch_sz} → {new_sz}")
                    batch_sz = new_sz
                else:
                    raise
        return [log_likelihood_score(ctx, c) for c in completions]

    def run_arc(data):
        """ARC-Challenge: log-likelihood scoring over choices."""
        correct, total = 0, 0
        n = len(data)
        for i, row in enumerate(data):
            question = row["question"]
            choices = row["choices"]["text"]
            labels = row["choices"]["label"]
            answer_key = row["answerKey"]

            ctx = f"Question: {question}\nAnswer:"
            completions = [f" {c}" for c in choices]
            lls = log_likelihood_batched(ctx, completions)

            pred_idx = int(np.argmax(lls))
            pred_label = labels[pred_idx]
            if pred_label == answer_key:
                correct += 1
            total += 1
            progress_bar(i + 1, n, prefix="ARC-C",
                         suffix=f"acc={correct/total*100:.1f}%")
            if (i + 1) % 25 == 0:
                gc.collect()

        return {"accuracy_pct": round(correct / total * 100, 2),
                "correct": correct, "total": total}

    def run_piqa(data):
        """PIQA: log-likelihood scoring over 2 solutions."""
        correct, total = 0, 0
        n = len(data)
        for i, row in enumerate(data):
            goal = row["goal"]
            sol1 = row["sol1"]
            sol2 = row["sol2"]
            label = row["label"]  # 0 or 1

            ctx = f"Goal: {goal}\nSolution:"
            completions = [f" {sol1}", f" {sol2}"]
            lls = log_likelihood_batched(ctx, completions)

            pred = int(np.argmax(lls))
            if pred == label:
                correct += 1
            total += 1
            progress_bar(i + 1, n, prefix="PIQA",
                         suffix=f"acc={correct/total*100:.1f}%")
            if (i + 1) % 25 == 0:
                gc.collect()

        return {"accuracy_pct": round(correct / total * 100, 2),
                "correct": correct, "total": total}

    def score_sentence_ll(text):
        """Vectorized log-likelihood of a full sentence using torch.gather."""
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        input_ids = enc["input_ids"].to(device)
        with torch.inference_mode():
            logits = model(input_ids).logits[0].float()
        log_probs = torch.log_softmax(logits, dim=-1)
        # Vectorized: gather log-probs at target positions
        target_ids = input_ids[0, 1:]  # shifted targets
        token_lps = log_probs[:-1].gather(1, target_ids.unsqueeze(-1)).squeeze(-1)
        ll = token_lps.sum().item()
        del input_ids, logits, log_probs, token_lps
        return ll

    def run_winogrande(data):
        """WinoGrande: log-likelihood scoring over 2 options (vectorized)."""
        correct, total = 0, 0
        n = len(data)
        for i, row in enumerate(data):
            sentence = row["sentence"]
            option1 = row["option1"]
            option2 = row["option2"]
            answer = int(row["answer"]) - 1  # 1-indexed → 0-indexed

            sent1 = sentence.replace("_", option1)
            sent2 = sentence.replace("_", option2)

            try:
                ll1 = score_sentence_ll(sent1)
                ll2 = score_sentence_ll(sent2)
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"\n  ⚠ OOM on WinoGrande item {i} — skipping")
                    gc.collect()
                    if device == "mps":
                        torch.mps.empty_cache()
                    total += 1
                    continue
                raise

            pred = 0 if ll1 > ll2 else 1
            if pred == answer:
                correct += 1
            total += 1
            progress_bar(i + 1, n, prefix="WinoGrande",
                         suffix=f"acc={correct/total*100:.1f}%")
            if (i + 1) % 25 == 0:
                gc.collect()
                if device == "mps":
                    torch.mps.empty_cache()

        return {"accuracy_pct": round(correct / total * 100, 2),
                "correct": correct, "total": total}

    # ─── INCREMENTAL SAVE HELPER ─────────────────────────────
    def save_checkpoint(all_res, tag=""):
        """Save results after every benchmark so nothing is lost on crash."""
        ckpt = {
            "model": args.model,
            "model_short": MODEL_SHORT,
            "quantized_layers": QUANT_LAYERS,
            "results": all_res,
        }
        ckpt_path = os.path.join(args.output, "extra_benchmark_results.json")
        with open(ckpt_path, "w") as f:
            json.dump(ckpt, f, indent=2)
        print(f"  💾 Saved checkpoint ({tag}) → {ckpt_path}")

    # ─── RUN CONFIGS ──────────────────────────────────────────
    all_results = {}

    for config_name in configs:
        print(f"\n{'='*64}")
        print(f"  CONFIG: {config_name}")
        print(f"{'='*64}")
        t_config = time.time()

        is_quant = config_name.startswith("optimized")
        model = load_model(quantize=is_quant)

        config_result = {}

        # WikiText2 PPL
        if wikitext_data is not None:
            print(f"\n  --- WikiText2 Perplexity (seqlen={args.wikitext_seqlen}) ---")
            t0 = time.time()
            ppl, avg_nll = compute_wikitext_ppl(wikitext_data, args.wikitext_seqlen)
            wt_time = time.time() - t0
            config_result["wikitext2"] = {
                "perplexity": round(ppl, 4),
                "avg_nll": round(avg_nll, 6),
                "time_sec": round(wt_time, 1),
            }
            print(f"  WikiText2 PPL: {ppl:.4f} (nll={avg_nll:.6f}) in {wt_time/60:.1f} min")
            all_results[config_name] = config_result
            save_checkpoint(all_results, f"{config_name}/wikitext2")

        # Clear MPS cache between benchmarks
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()

        # ARC-Challenge
        if arc_data is not None:
            print(f"\n  --- ARC-Challenge ({len(arc_data)} items) ---")
            t0 = time.time()
            arc_result = run_arc(arc_data)
            arc_time = time.time() - t0
            arc_result["time_sec"] = round(arc_time, 1)
            config_result["arc_challenge"] = arc_result
            print(f"  ARC-C: {arc_result['accuracy_pct']}% ({arc_result['correct']}/{arc_result['total']}) in {arc_time/60:.1f} min")
            all_results[config_name] = config_result
            save_checkpoint(all_results, f"{config_name}/arc_challenge")

        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()

        # PIQA
        if piqa_data is not None:
            print(f"\n  --- PIQA ({len(piqa_data)} items) ---")
            t0 = time.time()
            piqa_result = run_piqa(piqa_data)
            piqa_time = time.time() - t0
            piqa_result["time_sec"] = round(piqa_time, 1)
            config_result["piqa"] = piqa_result
            print(f"  PIQA: {piqa_result['accuracy_pct']}% ({piqa_result['correct']}/{piqa_result['total']}) in {piqa_time/60:.1f} min")
            all_results[config_name] = config_result
            save_checkpoint(all_results, f"{config_name}/piqa")

        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()

        # WinoGrande
        if wino_data is not None:
            print(f"\n  --- WinoGrande ({len(wino_data)} items) ---")
            t0 = time.time()
            wino_result = run_winogrande(wino_data)
            wino_time = time.time() - t0
            wino_result["time_sec"] = round(wino_time, 1)
            config_result["winogrande"] = wino_result
            print(f"  WinoGrande: {wino_result['accuracy_pct']}% ({wino_result['correct']}/{wino_result['total']}) in {wino_time/60:.1f} min")
            all_results[config_name] = config_result
            save_checkpoint(all_results, f"{config_name}/winogrande")

        config_result["total_time_sec"] = round(time.time() - t_config, 1)
        all_results[config_name] = config_result

        # Free model
        del model
        model = None
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()

    # ─── COMPARISON ───────────────────────────────────────────
    if "baseline" in all_results and "optimized_int8" in all_results:
        b = all_results["baseline"]
        o = all_results["optimized_int8"]

        print(f"\n{'='*64}")
        print(f"  COMPARISON: Baseline vs Optimized")
        print(f"{'='*64}")
        print(f"  {'Benchmark':<20s} {'Base':>10s} {'Opt':>10s} {'Delta':>10s}")
        print(f"  {'-'*50}")

        for bench_key, bench_name, fmt, higher_better in [
            ("wikitext2", "WikiText2-PPL", ".4f", False),
            ("arc_challenge", "ARC-C", ".2f", True),
            ("piqa", "PIQA", ".2f", True),
            ("winogrande", "WinoGrande", ".2f", True),
        ]:
            if bench_key in b and bench_key in o:
                if bench_key == "wikitext2":
                    bv = b[bench_key]["perplexity"]
                    ov = o[bench_key]["perplexity"]
                else:
                    bv = b[bench_key]["accuracy_pct"]
                    ov = o[bench_key]["accuracy_pct"]
                delta = ov - bv
                sign = "+" if delta >= 0 else ""
                if bench_key == "wikitext2":
                    pct_delta = (ov - bv) / bv * 100
                    print(f"  {bench_name:<20s} {bv:>10{fmt}} {ov:>10{fmt}} {sign}{delta:>{fmt}} ({sign}{pct_delta:.2f}%)")
                else:
                    print(f"  {bench_name:<20s} {bv:>10{fmt}}% {ov:>10{fmt}}% {sign}{delta:>+.2f}pp")

    # ─── SAVE ─────────────────────────────────────────────────
    final = {
        "model": args.model,
        "model_short": MODEL_SHORT,
        "experiment": "extra_benchmarks_baseline_vs_int8",
        "quantized_layers": QUANT_LAYERS,
        "benchmarks_run": benches,
        "method": "WikiText2: sliding-window PPL. ARC-C/PIQA: log-likelihood. WinoGrande: full-sentence log-likelihood.",
        "results": all_results,
    }

    # Add comparison deltas
    if "baseline" in all_results and "optimized_int8" in all_results:
        b = all_results["baseline"]
        o = all_results["optimized_int8"]
        comparison = {}
        if "wikitext2" in b and "wikitext2" in o:
            comparison["wikitext2_ppl_delta"] = round(o["wikitext2"]["perplexity"] - b["wikitext2"]["perplexity"], 4)
            comparison["wikitext2_ppl_delta_pct"] = round(
                (o["wikitext2"]["perplexity"] - b["wikitext2"]["perplexity"]) / b["wikitext2"]["perplexity"] * 100, 4)
        for key in ["arc_challenge", "piqa", "winogrande"]:
            if key in b and key in o:
                comparison[f"{key}_delta_pp"] = round(o[key]["accuracy_pct"] - b[key]["accuracy_pct"], 2)
        final["comparison"] = comparison

    out_path = os.path.join(args.output, "extra_benchmark_results.json")
    with open(out_path, "w") as f:
        json.dump(final, f, indent=2)
    print(f"\n  Saved: {out_path}")

    print(f"\n{'='*64}")
    print(f"  DONE — {MODEL_SHORT}")
    print(f"{'='*64}\n")


if __name__ == "__main__":
    main()
