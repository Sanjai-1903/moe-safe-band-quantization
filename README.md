# MoE Safe-Band Quantization

**Routing-guided selective int8 quantization for Mixture-of-Experts LLMs — and a study of what actually determines a quantized model's behavior.**

When you int8-quantize a Mixture-of-Experts (MoE) model, *which* layers you quantize — not how many — governs how faithfully the compressed model reproduces the original. Standard accuracy benchmarks are blind to this; a fidelity evaluation reveals it.

---

## TL;DR — key findings

- **Accuracy benchmarks can't separate quantization policies.** On Qwen3-30B, quantizing a sensitivity-selected "safe band" of layers vs. quantizing *all* layers tie on MMLU, ARC, PIQA, WinoGrande and GSM8K — they look identical.
- **A behavioral-fidelity evaluation reveals the difference.** Measured against the bf16 model (KL divergence, expert-routing agreement, generation divergence), the safe band wins **all 12 metrics on both large models**.
- **Layer *choice*, not layer *count*, is the lever.** In a fixed-count control where every arm quantizes exactly 21 of 48 layers, a sensitivity-ranked band beats a count-matched random band on **12/12 metrics** and **150/150 prompts** (paired bootstrap).
- **Depth is a strong, cheap proxy.** Layer sensitivity correlates with depth (Spearman −0.85 / −0.95), so "quantize the deeper layers" is a good one-line heuristic, consistent with the deeper-layers-are-redundant literature.

---

## Two phases

| | Phase 1 | Phase 2 |
|---|---|---|
| Models | OLMoE-1B-7B, JetMoE-8B, Phi-mini-MoE, LLaMA-MoE | Qwen3-30B-A3B, Qwen3.5-35B-A3B, Qwen1.5-MoE |
| Hardware | Apple-silicon (MPS) | NVIDIA H100 80 GB |
| int8 | Simulated (quantize→dequantize→fp16) | **Real** (int8 on disk, reloaded) |
| Focus | Does selective int8 preserve accuracy? | Does it preserve *behavior*, and what drives it? |

---

## Phase 1 — small models (simulated int8)

Safe band chosen by single-layer ablation (perplexity delta < 0.3%). Maximum accuracy degradation across the whole phase: **−0.66 pp**.

### OLMoE-1B-7B (64 experts, top-8) — safe band L4–L7 (4/16 = 25%)

| Benchmark | Baseline | Quantized | Delta |
|---|---|---|---|
| WikiText-2 PPL | 6.67 | 6.67 | +0.00 |
| HellaSwag (10-shot) | 59.33% | 58.67% | −0.66 pp |
| ARC-Challenge (0-shot) | 46.93% | 47.18% | +0.25 pp |
| PIQA (0-shot) | 80.20% | 80.09% | −0.11 pp |
| WinoGrande (5-shot) | 71.51% | 72.06% | +0.55 pp |
| MMLU (5-shot) | 48.80% | 49.20% | +0.40 pp |

JetMoE-8B behaves the same way (safe band L7–L12). Full per-model results in [`results/`](results/).

---

## Phase 2 — large Qwen MoE (real int8, H100)

Real int8 (per-channel absmax, written to disk and reloaded). The **router and norms stay in bf16**, so routing is never degraded by quantizing the gate. Placement uses expert-aware offloading, and a fused Triton int8 GEMV kernel handles the decode path.

### 1. Accuracy benchmarks are blind — Qwen3-30B

| Config | Weights | PPL | MMLU | ARC | PIQA | WinoG | GSM8K |
|---|---|---|---|---|---|---|---|
| bf16 baseline | 56.9 GB | 6.60 | 76.1 | 61.8 | 80.8 | 66.8 | — |
| safe-band (21/48) | 44.7 GB | 6.60 | 76.2 | 61.4 | 81.0 | 65.8 | 91.5 |
| all-layer (48/48) | 29.1 GB | 6.60 | 76.1 | 61.6 | 80.6 | 66.4 | 91.5 |

All within noise. Note all-layer int8 is *smaller* at equal accuracy — so on the compression-vs-accuracy axis selective quantization is not an improvement. Its value is elsewhere ↓

### 2. Fidelity vs bf16 — safe band wins every metric

| Metric vs bf16 | 30B safe | 30B all | 35B safe | 35B all |
|---|---|---|---|---|
| mean KL ↓ | **1.75e-3** | 3.56e-3 | **1.35e-3** | 4.63e-3 |
| worst-1% KL ↓ | **0.028** | 0.112 | **0.020** | 0.131 |
| top-1 agreement % ↑ | **97.7** | 97.1 | **97.8** | 96.8 |
| exact routing match % ↑ | **94.6** | 86.7 | **94.5** | 73.3 |
| tokens to first divergence ↑ | **65.9** | 37.5 | **56.5** | 28.8 |

(19,200 teacher-forced positions per config; greedy generation.)

### 3. Fixed-count control — *choice*, not count — Qwen3-30B

Every arm quantizes exactly **21 of 48** layers; only *which* layers differ.

| Metric vs bf16 | safe-21 | random-21 | worst-21 |
|---|---|---|---|
| mean KL ↓ | **1.75e-3** | 2.82e-3 | 3.19e-3 |
| exact routing match % ↑ | **94.6** | 88.1 | 87.1 |
| expert-slot overlap % ↑ | **97.8** | 95.0 | 94.5 |

safe-21 beats a count-matched random band on **12/12 fidelity metrics**; paired per-prompt bootstrap: exact routing match **+6.52 pts** (95% CI [+6.31, +6.73]), **150/150 prompts** favor safe.

### 4. Depth predicts tolerance

Sensitivity correlates with depth (Spearman **−0.85** / **−0.95** on 30B / 35B); a plain "deepest-N" rule recovers ~90% of the safe band's advantage. A dedicated `deepest_n_control.py` confirms this on OLMoE.

---

## Method

1. **Sensitivity probe** (`phase2/qwen_moe_quant.py`) — quantize one layer at a time, score five signals (KL, top-1 flip, benchmark flip, log-likelihood drift, PPL), cut at the knee. Perplexity alone can't separate layers at scale.
2. **Real int8** — per-channel absmax int8 saved to disk and reloaded; router + norms kept bf16.
3. **Fidelity evaluation** (`phase2/fidelity_eval.py`) — treat bf16 as ground truth; measure distribution KL, routing overlap, and greedy-generation divergence.
4. **Fixed-count control** (`phase2/control_experiment.py`) — isolate layer choice from layer count.

---

## Repository layout

```
quantize.py, safe_band_search.py, benchmark.py   # Phase 1 (small models, simulated int8)
results/                                          # Phase 1 per-model results
phase2/
  qwen_moe_quant.py        # real int8 pipeline + sensitivity search
  fidelity_eval.py         # behavioral-fidelity evaluation vs bf16
  control_experiment.py    # fixed-layer-count control (safe / random / worst)
  deepest_n_control.py     # depth vs sensitivity control
  story_quality_bench.py   # generation-quality harness (base vs safe vs all)
  results/qwen3-30b/        # fidelity, control and sensitivity-search outputs
  results/qwen3.5-35b/
```

## Quick start

```bash
pip install -r requirements.txt

# Phase 1 — find the safe band of a small MoE and benchmark it
python safe_band_search.py --model allenai/OLMoE-1B-7B-0924
python benchmark.py --model allenai/OLMoE-1B-7B-0924 --quant-layers 4,5,6,7

# Phase 2 — depth-vs-sensitivity control on a GPU/MPS box
python phase2/deepest_n_control.py --model allenai/OLMoE-1B-7B-0924 --safe-layers 4,5,6,7
```

## Status & limitations

- Phase 1 int8 is *simulated* (precision effect only); real-int8 results and all routing-fidelity claims come from Phase 2, where the router is kept in bf16.
- Generation-quality evaluation (`phase2/story_quality_bench.py`) is built; a full run on Qwen-30B is in progress.
- Throughput numbers from the shared H100 are indicative only (contended GPU) pending a clean re-measure.

## Author

**M. Sanjai** (Reg. 24BCE5543), Vellore Institute of Technology, Chennai.
A paper write-up is in preparation.
