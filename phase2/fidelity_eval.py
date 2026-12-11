"""
fidelity_eval.py — output-QUALITY evaluation for selective int8 MoE quantization
===============================================================================
The multiple-choice benchmarks in qwen_moe_quant.py (ARC-C, PIQA, WinoGrande,
MMLU, HellaSwag) score a single token per item, so they cannot separate
safe-band int8 from all-layer int8: both land inside the noise band. This script
asks a different question — not "is the quantized model still accurate?" but
"how faithfully does it reproduce the bf16 model it came from?"

The bf16 baseline is treated as ground truth. Every metric is a distance from it,
so lower KL / higher agreement / higher routing overlap = better quality.

What it measures, per quantized model:

  A. Distribution fidelity (teacher-forced, next-token)
       mean KL, worst-1% tail KL, top-1 agreement %, top-5 overlap %,
       Jensen-Shannon distance
  B. Greedy generation fidelity (free-running, 128 tokens)
       tokens until first divergence, % of tokens identical to baseline,
       % of prompts that ever diverge
  C. MoE routing fidelity
       % of (token, layer) router decisions that pick the same expert set
  D. GSM8K exact match (optional, --gsm8k N) — generation/reasoning, where a
       single flipped token compounds into a wrong final answer

Why A and C are measured teacher-forced: all three models see byte-identical
token inputs, so a difference can only come from the weights. During free
generation the inputs diverge after the first flipped token, which confounds any
per-token comparison — that is exactly what B is for, and why B is reported as
"how long until it diverges" rather than as a per-token distance.

Model loading, placement and tokenization are imported from qwen_moe_quant.py,
so they are identical to the main pipeline (including the multimodal load path
Qwen3.5-35B-A3B needs, and expert-aware offloading).

Usage (one command):

  ./venv/bin/python -u fidelity_eval.py \
      --baseline  models/Qwen3-30B-A3B-Instruct-2507 \
      --safe_band models/qwen3-30b-a3b-instruct-2507-int8-safe-band \
      --all       models/qwen3-30b-a3b-instruct-2507-int8-all \
      --n_prompts 300 --gpu_gb 70 --wait_gb 62

  # Qwen3.5-35B-A3B (no all-layer checkpoint saved yet — omit --all)
  ./venv/bin/python -u fidelity_eval.py \
      --baseline  models/Qwen3.5-35B-A3B \
      --safe_band models/qwen3.5-35b-a3b-int8-safe-band \
      --n_prompts 300 --gpu_gb 70 --wait_gb 68

Output: fidelity_output/<model>/summary.json, per_prompt.csv, table.txt
"""

import argparse
import csv
import json
import math
import os
import re
import subprocess
import time

import torch

import qwen_moe_quant as Q


OUT_ROOT = "./fidelity_output"

# Below this, a KL is indistinguishable from float32 log_softmax error and must
# not be read as a difference between two models. A negative mean KL is the
# giveaway that a measurement has landed here.
NOISE_FLOOR = 1e-7


# ---------------------------------------------------------------------------
# Prompt set
# ---------------------------------------------------------------------------

def build_windows(ids, n_prompts, ctx):
    """Fixed prompt set: non-overlapping windows of `ctx` tokens taken from the
    WikiText-2 test stream, the same stream qwen_moe_quant.py scores PPL on.
    Deterministic, so every model sees byte-identical inputs."""
    total = ids.numel()
    max_windows = total // ctx
    if n_prompts > max_windows:
        print(f"  only {max_windows} windows of {ctx} tokens fit in WikiText-2 test "
              f"({total} tokens) — using {max_windows} instead of {n_prompts}")
        n_prompts = max_windows
    return [ids[i * ctx:(i + 1) * ctx] for i in range(n_prompts)]


# ---------------------------------------------------------------------------
# Router capture (metric C)
# ---------------------------------------------------------------------------

class RoutingCapture:
    """Records which experts every router picked, for every token of a forward
    pass. All three model families (Qwen2Moe / Qwen3Moe / Qwen3_5Moe) return
    (router_logits, router_scores, router_indices) from mlp.gate, so indices are
    always output[2] with shape (n_tokens, top_k)."""

    def __init__(self, model):
        self.picks = {}
        self.handles = []
        for i, layer in enumerate(Q.decoder_layers(model)):
            if hasattr(layer.mlp, "gate") and hasattr(layer.mlp.gate, "top_k"):
                self.handles.append(layer.mlp.gate.register_forward_hook(self._hook(i)))

    def _hook(self, i):
        def fn(module, inputs, output):
            self.picks[i] = output[2].detach()
        return fn

    def take(self, last_n):
        """The expert picks for the tokens whose next-token prediction we score,
        as one (n_layers, last_n, k) int16 CPU tensor. The prediction at logits
        position i is made from token i, so this slice is shifted one left of the
        logits slice in score_window. Sorted per token, so a reordered top-k
        still counts as the same expert set."""
        if not self.picks:
            return None
        rows = [self.picks[i][-(last_n + 1):-1].sort(dim=-1).values.to(torch.int16).cpu()
                for i in sorted(self.picks)]
        self.picks = {}
        return torch.stack(rows)

    def remove(self):
        for h in self.handles:
            h.remove()


def routing_overlap(ref, cur):
    """Fraction of (token, layer) router decisions that chose the same expert
    set as the baseline, averaged. Both tensors are (n_layers, n_tokens, k) and
    already sorted, so an exact match is an elementwise comparison."""
    if ref is None or cur is None or ref.shape != cur.shape:
        return float("nan"), float("nan")
    same_expert = (ref == cur).float().mean().item()          # per-expert-slot
    same_set = (ref == cur).all(dim=-1).float().mean().item()  # whole top-k set
    return same_expert * 100.0, same_set * 100.0


# ---------------------------------------------------------------------------
# A. Distribution fidelity (teacher-forced)
# ---------------------------------------------------------------------------

def probs_with_other(logp_at_ids):
    """Takes log-probs already selected at the baseline's top-K token ids and
    returns probabilities over those K tokens plus one "everything else" bin.
    Scoring both models on the same K+1 bins makes KL and JS proper distances
    over a shared support, without storing 150k-wide distributions."""
    p = logp_at_ids.exp()
    other = (1.0 - p.sum(dim=1, keepdim=True)).clamp(min=1e-9)
    return torch.cat([p, other], dim=1)


def kl_and_js(p, q):
    """Per-position KL(baseline || quantized) in nats, and Jensen-Shannon
    distance in [0, 1] (sqrt of the base-2 JS divergence).

    Done in float64. KL is mathematically >= 0, but the log-probabilities it is
    built from come out of a float32 log_softmax carrying ~1e-7 of error, so a
    true KL near or below that floor can come out negative. float64 arithmetic
    removes the error this function would otherwise add on top; NOISE_FLOOR
    below is where the incoming numbers themselves stop being meaningful.
    """
    eps = 1e-12
    p = p.double().clamp(min=eps)
    q = q.double().clamp(min=eps)
    kl = (p * (p.log() - q.log())).sum(dim=1)

    m = 0.5 * (p + q)
    jsd_bits = 0.5 * (p * (p.log2() - m.log2())).sum(dim=1) \
             + 0.5 * (q * (q.log2() - m.log2())).sum(dim=1)
    js_dist = jsd_bits.clamp(min=0).sqrt()
    return kl, js_dist


@torch.inference_mode()
def score_window(model, window, args, router, ref=None):
    """One teacher-forced forward pass over a fixed window.

    With ref=None (the baseline) it RECORDS the reference: top-K token ids and
    log-probs, the top-1 token, and the routing picks.
    With a ref dict it COMPARES against those, returning per-position KL, JS,
    top-1 agreement, top-5 overlap and routing overlap.
    """
    dev = Q.input_device(model)
    chunk = window.unsqueeze(0).to(dev)
    out = model(chunk, use_cache=False)

    # The last `score_pos` next-token predictions in this window — the positions
    # with the most context behind them.
    lg = out.logits[0, -(args.score_pos + 1):-1]
    routes = router.take(args.score_pos) if router is not None else None

    kl_parts, js_parts = [], []
    top1_hits, top5_hits, n = 0, 0, 0
    ref_ids, ref_logp, ref_top1 = [], [], []

    # Chunk the softmax: (score_pos, 150k) in fp32 is large in one go.
    for s in range(0, lg.shape[0], 128):
        logp = torch.log_softmax(lg[s:s + 128].float(), dim=-1)
        if ref is None:
            v, k = logp.topk(args.topk, dim=-1)
            ref_ids.append(k.to(torch.int32).cpu())
            # fp32, not fp16: the reference probabilities are one side of the KL,
            # so rounding them perturbs KL by ~1e-8 — enough to turn a small
            # true value negative, and the differences being resolved here are
            # themselves small. 300 prompts of fp32 top-64 is only ~10 MB.
            ref_logp.append(v.to(torch.float32).cpu())
            ref_top1.append(k[:, 0].to(torch.int32).cpu())
        else:
            ids = ref["ids"][s:s + 128].to(logp.device).long()
            # The reference's log-probs were stored already selected at `ids`;
            # the current model's have to be gathered at those same ids.
            p = probs_with_other(ref["logp"][s:s + 128].to(logp.device).float())
            q = probs_with_other(logp.gather(1, ids))
            kl, js = kl_and_js(p, q)
            kl_parts.append(kl.cpu())
            js_parts.append(js.cpu())

            cur5 = logp.topk(5, dim=-1).indices
            top1_hits += (cur5[:, 0] == ids[:, 0]).sum().item()
            # top-5 overlap: how many of the baseline's top 5 are still top 5
            top5_hits += (cur5.unsqueeze(2) == ids[:, :5].unsqueeze(1)).any(dim=2).sum().item()
            n += logp.shape[0]
        del logp
    del out, lg

    if ref is None:
        return {"ids": torch.cat(ref_ids), "logp": torch.cat(ref_logp),
                "top1": torch.cat(ref_top1), "routes": routes}

    kl = torch.cat(kl_parts)
    js = torch.cat(js_parts)
    same_expert, same_set = routing_overlap(ref["routes"], routes)
    return {"kl": kl, "js": js,
            "top1_pct": 100.0 * top1_hits / max(n, 1),
            "top5_pct": 100.0 * top5_hits / max(5 * n, 1),
            "route_expert_pct": same_expert, "route_set_pct": same_set}


# ---------------------------------------------------------------------------
# B. Greedy generation fidelity
# ---------------------------------------------------------------------------

@torch.inference_mode()
def greedy_generate(model, prompt_ids, n_tokens, stop_at_eos=False):
    """Plain greedy decode, batch of one, feeding the model its own output.
    Returns the generated token ids as a list.

    stop_at_eos stays False for the fidelity comparison: all three models must
    produce the same number of tokens for the same prompt, or "tokens until
    divergence" would depend on where each one happened to stop.
    """
    dev = Q.input_device(model)
    ids = prompt_ids.unsqueeze(0).to(dev)
    out = model(input_ids=ids, use_cache=True)

    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])

    generated = []
    for _ in range(n_tokens):
        nxt = out.logits[0, -1].argmax(-1)
        nxt_id = nxt.item()
        generated.append(nxt_id)
        if stop_at_eos and nxt_id in eos:
            break
        out = model(input_ids=nxt.view(1, 1).to(dev),
                    past_key_values=out.past_key_values, use_cache=True)
    return generated


def generation_fidelity(ref_tokens, cur_tokens):
    """Compare two greedy continuations of the same prompt."""
    n = min(len(ref_tokens), len(cur_tokens))
    first_div = n
    for i in range(n):
        if ref_tokens[i] != cur_tokens[i]:
            first_div = i
            break
    identical = sum(1 for i in range(n) if ref_tokens[i] == cur_tokens[i])
    return {"first_div": first_div,
            "identical_pct": 100.0 * identical / max(n, 1),
            "diverged": first_div < n}


# ---------------------------------------------------------------------------
# D. GSM8K (optional)
# ---------------------------------------------------------------------------

# A short fixed 4-shot prefix, so base and instruct checkpoints both answer in a
# parseable format without depending on a chat template.
GSM8K_SHOTS = [
    ("Natalia sold clips to 48 friends in April, and then she sold half as many "
     "clips in May. How many clips did Natalia sell altogether in April and May?",
     "In May she sold 48 / 2 = 24 clips. Altogether she sold 48 + 24 = 72 clips. "
     "The answer is 72."),
    ("Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes "
     "of babysitting. How much did she earn?",
     "Per minute she earns 12 / 60 = $0.2. For 50 minutes she earned 0.2 x 50 = $10. "
     "The answer is 10."),
    ("Betty has $25. Her parents give her $15 and her grandparents give her twice "
     "as much as her parents. How much money does Betty have now?",
     "Her grandparents give 15 x 2 = $30. In total she has 25 + 15 + 30 = $70. "
     "The answer is 70."),
    ("James writes a 3-page letter to 2 different friends twice a week. How many "
     "pages does he write a year?",
     "Each time he writes 3 x 2 = 6 pages. Twice a week that is 6 x 2 = 12 pages. "
     "In a year that is 12 x 52 = 624 pages. The answer is 624."),
]


def gsm8k_prompt(question):
    parts = [f"Question: {q}\nAnswer: {a}" for q, a in GSM8K_SHOTS]
    parts.append(f"Question: {question}\nAnswer:")
    return "\n\n".join(parts)


def last_number(text):
    """The final number in a string, commas and trailing dot removed."""
    found = re.findall(r"-?\d[\d,]*\.?\d*", text.replace("$", ""))
    if not found:
        return None
    s = found[-1].replace(",", "").rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def run_gsm8k(model, tokenizer, rows, max_new):
    """Greedy-generate an answer per question, stop at the next "Question:",
    compare the last number to the gold answer. Returns (accuracy %, n)."""
    dev = Q.input_device(model)
    correct = 0
    t0 = time.time()
    for i, row in enumerate(rows):
        maybe_grow()
        ids = tokenizer(gsm8k_prompt(row["question"]), return_tensors="pt").input_ids[0]
        gen = greedy_generate(model, ids.to(dev), max_new, stop_at_eos=True)
        text = tokenizer.decode(gen, skip_special_tokens=True).split("Question:")[0]
        gold = last_number(row["answer"].split("####")[-1])
        pred = last_number(text)
        if pred is not None and gold is not None and abs(pred - gold) < 1e-4:
            correct += 1
        Q.progress("    gsm8k", i + 1, len(rows), t0,
                   f"acc={100.0 * correct / (i + 1):.1f}%")
    return 100.0 * correct / max(len(rows), 1), len(rows)


def load_gsm8k(n):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    return [ds[i] for i in range(min(n, len(ds)))]


# ---------------------------------------------------------------------------
# Model loading (reuses the main pipeline)
# ---------------------------------------------------------------------------

# Set once in main(); the growth hook and load_model read the run's settings from
# here so run_gsm8k and the scoring loops do not each need an args parameter.
ARGS = None

# The model currently loaded and where its expert blocks live. promote_experts
# mutates the placement dict in place, so this stays correct as the run grows.
PLACED = {"model": None, "placement": None, "checked": 0.0}


def maybe_grow():
    """Claim VRAM the other tenant has released, between prompts.

    Cheap to call in a hot loop: it does nothing until gpu_grow_every seconds
    have passed. Placement does not affect the numbers while FAST_MOE=0 (the
    same dequantize + F.linear runs whether a block was already resident or was
    just copied), so this only ever buys speed -- and a checkpoint written at one
    residency stays valid when the run continues at another.
    """
    if ARGS is None or not ARGS.gpu_auto or PLACED["placement"] is None:
        return
    if time.time() - PLACED["checked"] < ARGS.gpu_grow_every:
        return
    PLACED["checked"] = time.time()
    n = Q.promote_experts(PLACED["model"], PLACED["placement"], ARGS.gpu_headroom_gb)
    if n:
        res, tot = Q.resident_counts(PLACED["placement"])
        free_gb = torch.cuda.mem_get_info()[0] / 1024 ** 3
        Q.status(f"grew placement: +{n} expert blocks now on GPU "
                 f"({res}/{tot} resident, {free_gb:.1f} GB still free)")


def load_model(path, gpu_gb, gpu_expert_layers=None):
    """bf16 folder -> Q.load_bf16(); int8 checkpoint -> Q.load_quantized().
    Then the same expert-aware placement the benchmarks use.

    gpu_expert_layers pins the GPU share to an exact number of expert blocks
    instead of filling the byte budget. Use it whenever the GPU cannot hold the
    whole model: int8 expert blocks are half the size of bf16 ones, so the same
    --gpu_gb would leave more of the quantized model resident, and a resident
    expert takes a different kernel than a streamed one. Pinning the count keeps
    the compute path identical across configs, so a measured difference can only
    come from the weights.
    """
    is_quant = os.path.exists(os.path.join(path, "quant_config.json"))
    if is_quant:
        Q.status(f"loading int8 checkpoint {os.path.basename(path)}")
        model = Q.load_quantized(path)
    else:
        Q.status(f"loading bf16 baseline {os.path.basename(path)}")
        Q.set_model(path)
        model = Q.load_bf16()
    model, placement = Q.place(model, gpu_gb, gpu_expert_layers)
    if ARGS is not None and ARGS.gpu_auto:
        n = Q.promote_experts(model, placement, ARGS.gpu_headroom_gb)
        if n:
            res, tot = Q.resident_counts(placement)
            Q.status(f"auto-placement: +{n} expert blocks claimed at load "
                     f"({res}/{tot} resident)")
    PLACED.update(model=model, placement=placement, checked=time.time())
    return model


def quant_layers(path):
    """Which layers a checkpoint has in int8, for the table header."""
    cfg = os.path.join(path, "quant_config.json")
    if not os.path.exists(cfg):
        return None
    with open(cfg) as f:
        return json.load(f).get("layers", [])


def wait_for_vram(need_gb):
    """The GPU is shared, so optionally wait for room before loading."""
    if need_gb <= 0 or not torch.cuda.is_available():
        return
    while True:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True)
        free_gb = int(out.stdout.split("\n")[0]) // 1024
        if free_gb >= need_gb:
            Q.status(f"{free_gb} GB free on the GPU — starting")
            return
        print(f"\r  {time.strftime('%H:%M:%S')}  only {free_gb} GB free, "
              f"waiting for {need_gb} GB…", end="", flush=True)
        time.sleep(60)


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------
# A container restart replaces PID 1 and kills the run outright — setsid, nohup
# and tmux are all powerless against it, and it ended a 9-hour run on Oct 14.
# Every stage therefore saves its partial results and a restart continues from
# where it stopped. The baseline pass is the expensive thing to lose: once it is
# complete the bf16 model is never loaded again at all.

def ckpt_sig(args, extra=None):
    """What a checkpoint must match before its numbers can be reused.

    Only settings that change the MEANING of a stored per-prompt measurement
    belong here. --n_prompts and --n_gen deliberately do not: prompt i is
    ids[i*ctx:(i+1)*ctx] whatever the total is, so raising either one extends an
    existing checkpoint instead of discarding it.
    """
    sig = {"baseline": os.path.abspath(args.baseline), "ctx": args.ctx,
           "score_pos": args.score_pos, "topk": args.topk}
    if extra:
        sig.update(extra)
    return sig


def gen_key(args):
    """Generation settings, checked separately from `sig`: changing them
    invalidates the greedy continuations but not the distribution work."""
    return {"gen_ctx": args.gen_ctx, "gen_tokens": args.gen_tokens}


def save_ckpt(path, obj):
    """Write to a temp file, then rename. A restart in the middle of a write
    must not leave a half-written checkpoint — that would defeat the purpose."""
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_ckpt(path, sig, resume=True):
    """A usable checkpoint, or None. A signature mismatch means the stored
    numbers were measured differently, so they are dropped rather than quietly
    mixed with new ones."""
    if not resume or not os.path.exists(path):
        return None
    try:
        state = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:
        print(f"    {os.path.basename(path)} unreadable ({type(e).__name__}) — recomputing")
        return None
    if state.get("sig") != sig:
        print(f"    {os.path.basename(path)} was written with different settings — recomputing")
        return None
    return state


def due(done, total, every):
    """True when it is time to save: every `every` items, and at the end."""
    return done >= total or (every > 0 and done % every == 0)


def progress_resumed(label, done, total, t0, start_at, extra=""):
    """Q.progress, but the rate and ETA come only from work done since the
    resume — otherwise continuing at prompt 140/150 reports a nonsense ETA."""
    did = done - start_at
    el = time.time() - t0
    eta = el / did * (total - done) if did else 0
    print(f"\r      {label} {done}/{total} | {extra} | {Q.mem_str()} | "
          f"{el:.0f}s, ETA {eta:.0f}s   ",
          end="" if done < total else "\n", flush=True)


# ---------------------------------------------------------------------------
# One pass over the prompt set
# ---------------------------------------------------------------------------

def run_baseline(windows, args, gsm_rows, tokenizer, ckpt_file, sig, open_model):
    """Record everything the quantized models will be compared against.

    Resumes from ckpt_file, and if that is already complete the bf16 model is
    never loaded — open_model() is a callable, not a model, for exactly that
    reason (loading 57 GB off disk takes several minutes).
    """
    state = load_ckpt(ckpt_file, sig, args.resume) or {"sig": sig}
    state.setdefault("refs", [])
    state.setdefault("gens", [])
    state.setdefault("gsm", None)
    if state.get("gen_key") != gen_key(args):
        state["gen_key"] = gen_key(args)   # generation settings changed
        state["gens"] = []
    refs, gens = state["refs"], state["gens"]

    n_gen = min(args.n_gen, len(windows))
    need_gsm = bool(gsm_rows) and (state["gsm"] is None
                                   or state.get("gsm_n") != len(gsm_rows))

    if len(refs) >= len(windows) and len(gens) >= n_gen and not need_gsm:
        print(f"    baseline: complete in checkpoint ({len(refs)} prompts, "
              f"{len(gens)} generations) — not loading the bf16 model")
        return refs, gens[:n_gen], state["gsm"]

    model = open_model()

    if len(refs) < len(windows):
        router = RoutingCapture(model)
        # Set the phase before each stage: the heartbeat reprints the last
        # status() message, so without this it keeps showing "placement ..." for
        # hours and the run looks hung between progress updates.
        Q.status("baseline: scoring next-token distributions")
        start_at, t0 = len(refs), time.time()
        if start_at:
            print(f"    resuming distributions at prompt {start_at}/{len(windows)}")
        while len(refs) < len(windows):
            maybe_grow()
            refs.append(score_window(model, windows[len(refs)], args, router))
            if due(len(refs), len(windows), args.ckpt_every):
                save_ckpt(ckpt_file, state)
            progress_resumed("baseline distributions", len(refs), len(windows), t0, start_at)
        router.remove()

    if len(gens) < n_gen:
        Q.status("baseline: greedy generations")
        start_at, t0 = len(gens), time.time()
        if start_at:
            print(f"    resuming generations at prompt {start_at}/{n_gen}")
        while len(gens) < n_gen:
            prompt = windows[len(gens)][:args.gen_ctx]
            maybe_grow()
            gens.append(greedy_generate(model, prompt, args.gen_tokens))
            if due(len(gens), n_gen, args.ckpt_every):
                save_ckpt(ckpt_file, state)
            progress_resumed("baseline generations", len(gens), n_gen, t0, start_at)

    if need_gsm:
        state["gsm"] = run_gsm8k(model, tokenizer, gsm_rows, args.gsm8k_tokens)
        state["gsm_n"] = len(gsm_rows)
        save_ckpt(ckpt_file, state)

    del model      # this function owns the model, so it frees it before the
    PLACED.update(model=None, placement=None)
    Q.free()       # next one has to fit in the same memory
    return refs, gens[:n_gen], state["gsm"]


def run_quantized(name, windows, refs, base_gens, args, gsm_rows, tokenizer,
                  ckpt_file, sig, open_model):
    """Compare one quantized model against the recorded baseline. Resumes from
    ckpt_file the same way run_baseline does, so losing the `all` config does
    not cost the safe_band config as well."""
    state = load_ckpt(ckpt_file, sig, args.resume) or {"sig": sig}
    state.setdefault("rows", [])
    state.setdefault("kl", [])
    state.setdefault("gen_stats", [])
    state.setdefault("gsm", None)
    rows, all_kl, gen_stats = state["rows"], state["kl"], state["gen_stats"]

    if state.get("gen_key") != gen_key(args):
        state["gen_key"] = gen_key(args)
        gen_stats.clear()
        for r in rows:      # drop generation columns measured the old way
            r["gen_first_div"] = r["gen_identical_pct"] = r["gen_diverged"] = ""

    n_gen = len(base_gens)
    need_gsm = bool(gsm_rows) and (state["gsm"] is None
                                   or state.get("gsm_n") != len(gsm_rows))

    if len(rows) >= len(windows) and len(gen_stats) >= n_gen and not need_gsm:
        print(f"    {name}: complete in checkpoint ({len(rows)} prompts) — "
              f"not loading the model")
    else:
        model = open_model()

        if len(rows) < len(windows):
            router = RoutingCapture(model)
            Q.status(f"{name}: scoring next-token distributions")
            start_at, t0 = len(rows), time.time()
            if start_at:
                print(f"    resuming {name} distributions at prompt {start_at}/{len(windows)}")
            while len(rows) < len(windows):
                maybe_grow()
                i = len(rows)
                m = score_window(model, windows[i], args, router, ref=refs[i])
                kl = m["kl"]
                all_kl.append(kl)
                rows.append({
                    "config": name, "prompt": i,
                    "kl_mean": kl.mean().item(),
                    "kl_max": kl.max().item(),
                    "js_distance": m["js"].mean().item(),
                    "top1_agree_pct": m["top1_pct"],
                    "top5_overlap_pct": m["top5_pct"],
                    "route_expert_overlap_pct": m["route_expert_pct"],
                    "route_set_match_pct": m["route_set_pct"],
                    "gen_first_div": "", "gen_identical_pct": "", "gen_diverged": "",
                })
                if due(len(rows), len(windows), args.ckpt_every):
                    save_ckpt(ckpt_file, state)
                progress_resumed(f"{name} distributions", len(rows), len(windows),
                                 t0, start_at, f"KL={kl.mean().item():.3e}")
            router.remove()

        if len(gen_stats) < n_gen:
            Q.status(f"{name}: greedy generations")
            start_at, t0 = len(gen_stats), time.time()
            if start_at:
                print(f"    resuming {name} generations at prompt {start_at}/{n_gen}")
            while len(gen_stats) < n_gen:
                maybe_grow()
                i = len(gen_stats)
                cur = greedy_generate(model, windows[i][:args.gen_ctx], args.gen_tokens)
                g = generation_fidelity(base_gens[i], cur)
                gen_stats.append(g)
                rows[i]["gen_first_div"] = g["first_div"]
                rows[i]["gen_identical_pct"] = g["identical_pct"]
                rows[i]["gen_diverged"] = int(g["diverged"])
                if due(len(gen_stats), n_gen, args.ckpt_every):
                    save_ckpt(ckpt_file, state)
                progress_resumed(f"{name} generations", len(gen_stats), n_gen,
                                 t0, start_at, f"first_div={g['first_div']}")

        if need_gsm:
            state["gsm"] = run_gsm8k(model, tokenizer, gsm_rows, args.gsm8k_tokens)
            state["gsm_n"] = len(gsm_rows)
            save_ckpt(ckpt_file, state)

        del model
        PLACED.update(model=None, placement=None)
        Q.free()

    gsm = state["gsm"]

    # Pool every per-position KL to get the tail: the worst 1% of positions is
    # where a quantized model actually breaks, and a mean hides it.
    kl_all = torch.cat(all_kl).double().sort().values
    tail_start = int(0.99 * kl_all.numel())
    summary = {
        "config": name,
        "n_prompts": len(windows),
        "n_positions": kl_all.numel(),
        "kl_mean": kl_all.mean().item(),
        "kl_p99": kl_all[min(tail_start, kl_all.numel() - 1)].item(),
        "kl_worst1pct_mean": kl_all[tail_start:].mean().item(),
        "kl_max": kl_all[-1].item(),
        "js_distance": mean([r["js_distance"] for r in rows]),
        "top1_agree_pct": mean([r["top1_agree_pct"] for r in rows]),
        "top5_overlap_pct": mean([r["top5_overlap_pct"] for r in rows]),
        "route_expert_overlap_pct": mean([r["route_expert_overlap_pct"] for r in rows]),
        "route_set_match_pct": mean([r["route_set_match_pct"] for r in rows]),
        "n_gen": n_gen,
        "gen_first_div_mean": mean([g["first_div"] for g in gen_stats]),
        "gen_identical_pct": mean([g["identical_pct"] for g in gen_stats]),
        "gen_divergence_rate_pct": 100.0 * sum(g["diverged"] for g in gen_stats) / max(n_gen, 1),
        "gen_tokens": args.gen_tokens,
    }
    if gsm:
        summary["gsm8k_acc_pct"], summary["gsm8k_n"] = gsm
    return rows, summary


def mean(values):
    vals = [v for v in values if v == v]   # drop NaN
    return sum(vals) / len(vals) if vals else float("nan")


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

# (label, summary key, number format, which direction is better)
METRICS = [
    ("A. distribution fidelity (teacher-forced, identical inputs)", None, None, None),
    ("mean KL(baseline || quant), nats", "kl_mean", "{:.3e}", "low"),
    ("worst-1% KL (mean of tail)", "kl_worst1pct_mean", "{:.3e}", "low"),
    ("p99 KL", "kl_p99", "{:.3e}", "low"),
    ("max KL", "kl_max", "{:.3e}", "low"),
    ("top-1 agreement %", "top1_agree_pct", "{:.2f}", "high"),
    ("top-5 overlap %", "top5_overlap_pct", "{:.2f}", "high"),
    ("Jensen-Shannon distance", "js_distance", "{:.5f}", "low"),
    ("B. greedy generation fidelity (free-running)", None, None, None),
    ("tokens until first divergence (mean)", "gen_first_div_mean", "{:.2f}", "high"),
    ("greedy fidelity % (tokens identical)", "gen_identical_pct", "{:.2f}", "high"),
    ("divergence rate % (prompts that diverge)", "gen_divergence_rate_pct", "{:.2f}", "low"),
    ("C. MoE routing fidelity", None, None, None),
    ("expert-slot overlap %", "route_expert_overlap_pct", "{:.3f}", "high"),
    ("exact top-k set match %", "route_set_match_pct", "{:.3f}", "high"),
    ("D. GSM8K (generation / reasoning)", None, None, None),
    ("exact match %", "gsm8k_acc_pct", "{:.2f}", "high"),
]


def build_table(summaries, baseline_gsm, layer_note):
    """Side-by-side table: one column per quantized config, winner marked."""
    names = [s["config"] for s in summaries]
    w = 22
    lines = []
    lines.append("=" * (46 + w * len(names)))
    lines.append("  OUTPUT FIDELITY vs BF16 BASELINE  (baseline = ground truth)")
    lines.append("=" * (46 + w * len(names)))
    for note in layer_note:
        lines.append("  " + note)
    lines.append("")
    header = "  " + "metric".ljust(44) + "".join(n.ljust(w) for n in names) + "better"
    lines.append(header)
    lines.append("  " + "-" * (44 + w * len(names) + 6))

    for label, key, fmt, better in METRICS:
        if key is None:
            lines.append("")
            lines.append("  " + label)
            continue
        vals = [s.get(key) for s in summaries]
        if all(v is None for v in vals):
            continue
        cells = []
        best = None
        numeric = [v for v in vals if isinstance(v, (int, float)) and v == v]
        # A tie has no winner, so only mark one when the values actually differ.
        if len(numeric) > 1 and len(set(numeric)) > 1:
            best = min(numeric) if better == "low" else max(numeric)
        for v in vals:
            if v is None:
                cells.append("-".ljust(w))
                continue
            txt = fmt.format(v)
            if best is not None and v == best:
                txt += "  <--"
            cells.append(txt.ljust(w))
        lines.append("    " + label.ljust(42) + "".join(cells) + better)

    if baseline_gsm:
        lines.append("")
        lines.append(f"    (baseline GSM8K exact match: {baseline_gsm[0]:.2f}% "
                     f"of {baseline_gsm[1]} questions)")
    lines.append("")
    # A KL at or below the float32 noise floor cannot separate two models, and
    # saying so is the whole point: an absolute threshold on an unresolvable
    # quantity is what made every layer look "safe" in the first place.
    floored = [s["config"] for s in summaries if abs(s.get("kl_mean", 1.0)) < NOISE_FLOOR]
    if floored:
        lines.append(f"  !! mean KL for {', '.join(floored)} is below the float32 noise floor "
                     f"({NOISE_FLOOR:.0e}).")
        lines.append("     These distributions are identical to the precision available here, so")
        lines.append("     the KL rows cannot rank them — read the agreement, routing and")
        lines.append("     generation rows instead. (A negative mean KL means exactly this.)")
        lines.append("")
    lines.append("  Reading it: every row is a distance from the bf16 model. The thesis holds")
    lines.append("  if safe_band wins the KL / agreement / routing / divergence rows against all.")
    lines.append("=" * (46 + w * len(names)))
    return "\n".join(lines)


def save_csv(path, rows):
    cols = ["config", "prompt", "kl_mean", "kl_max", "js_distance", "top1_agree_pct",
            "top5_overlap_pct", "route_expert_overlap_pct", "route_set_match_pct",
            "gen_first_div", "gen_identical_pct", "gen_diverged"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline", required=True, help="bf16 model folder (ground truth)")
    p.add_argument("--safe_band", help="int8 checkpoint, safe-band layers only")
    p.add_argument("--all", dest="all_cfg", help="int8 checkpoint, every layer")
    p.add_argument("--n_prompts", type=int, default=300,
                   help="prompts (WikiText-2 windows) for metrics A and C")
    p.add_argument("--ctx", type=int, default=512, help="tokens per prompt window")
    p.add_argument("--score_pos", type=int, default=128,
                   help="next-token positions scored per window (the last ones)")
    p.add_argument("--topk", type=int, default=64,
                   help="baseline top-K support kept for KL / JS")
    p.add_argument("--n_gen", type=int, default=100, help="prompts used for metric B")
    p.add_argument("--gen_ctx", type=int, default=128, help="prompt tokens before generating")
    p.add_argument("--gen_tokens", type=int, default=128, help="tokens generated per prompt")
    p.add_argument("--gsm8k", type=int, default=0, help="GSM8K test questions (0 = skip)")
    p.add_argument("--gsm8k_tokens", type=int, default=256, help="max tokens per GSM8K answer")
    p.add_argument("--gpu_gb", type=float, default=70.0, help="weight budget on the GPU")
    p.add_argument("--gpu_expert_layers", type=int, default=None,
                   help="pin this many expert blocks to the GPU in every config "
                        "(rest streamed from CPU RAM). Required for a fair "
                        "comparison when the GPU cannot hold the whole model.")
    p.add_argument("--gpu_auto", action="store_true",
                   help="claim free VRAM as it appears: fill the card at load and keep "
                        "promoting streamed expert blocks between prompts. Needs "
                        "FAST_MOE=0, where residency does not change the numbers")
    p.add_argument("--gpu_headroom_gb", type=float, default=5.0,
                   help="VRAM --gpu_auto refuses to touch, for activations, the logits "
                        "and the other tenant's fluctuation (default 5)")
    p.add_argument("--gpu_grow_every", type=float, default=60.0,
                   help="seconds between --gpu_auto top-up checks (default 60)")
    p.add_argument("--wait_gb", type=float, default=0.0,
                   help="wait until this many GB are free on the shared GPU")
    p.add_argument("--ckpt_every", type=int, default=25,
                   help="save partial results every N prompts (0 = stage end only)")
    p.add_argument("--no_resume", dest="resume", action="store_false",
                   help="ignore existing checkpoints and measure everything again")
    p.add_argument("--heartbeat", type=float, default=10.0)
    args = p.parse_args()

    # The growth hook and load_model read the run's settings from module scope,
    # so run_gsm8k and the scoring loops do not each need an args parameter.
    global ARGS
    ARGS = args

    # Fail now, not three hours in. Growing residency only leaves the comparison
    # intact because FAST_MOE=0 makes a resident block and a streamed one run the
    # same dequantize + F.linear; with the fused kernels on it would not.
    if args.gpu_auto and Q.FAST_MOE:
        p.error("--gpu_auto requires FAST_MOE=0 in the environment: with the fused "
                "decode kernels on, a resident expert runs a different kernel than a "
                "streamed one, so growing residency mid-run would change the measured "
                "numbers. Export FAST_MOE=0, or drop --gpu_auto and pin "
                "--gpu_expert_layers instead.")

    configs = []
    if args.safe_band:
        configs.append(("safe_band", args.safe_band))
    if args.all_cfg:
        configs.append(("all", args.all_cfg))
    if not configs:
        p.error("pass --safe_band and/or --all")

    Q.start_heartbeat(args.heartbeat)
    out_dir = os.path.join(OUT_ROOT, os.path.basename(args.baseline.rstrip("/")))
    os.makedirs(out_dir, exist_ok=True)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.baseline)

    Q.status("loading WikiText-2 and building the fixed prompt set")
    ids = Q.load_wikitext_ids(tokenizer)
    windows = build_windows(ids, args.n_prompts, args.ctx)
    if args.score_pos >= args.ctx:
        args.score_pos = args.ctx - 1
    print(f"    {len(windows)} prompts x {args.ctx} tokens, "
          f"{args.score_pos} scored positions each "
          f"(= {len(windows) * args.score_pos} next-token comparisons)")

    gsm_rows = load_gsm8k(args.gsm8k) if args.gsm8k else None
    if gsm_rows:
        print(f"    GSM8K: {len(gsm_rows)} questions, 4-shot, greedy")

    layer_note = []
    for name, path in configs:
        layers = quant_layers(path)
        layer_note.append(f"{name:<10} int8 on {len(layers)} layers: {layers}")

    # --- baseline pass ---
    # Each stage gets a loader rather than a model, so a stage already finished
    # in a checkpoint skips the multi-minute load from disk entirely.
    def open_baseline():
        wait_for_vram(args.wait_gb)
        Q.status("=== BASELINE (bf16) — recording ground truth ===")
        return load_model(args.baseline, args.gpu_gb, args.gpu_expert_layers)

    refs, base_gens, baseline_gsm = run_baseline(
        windows, args, gsm_rows, tokenizer,
        os.path.join(out_dir, "ckpt_baseline.pt"), ckpt_sig(args), open_baseline)
    if baseline_gsm:
        print(f"    baseline GSM8K: {baseline_gsm[0]:.2f}%")

    # --- quantized passes, one model at a time (they do not fit together) ---
    all_rows, summaries = [], []
    for name, path in configs:
        # The checkpoint path and its quantized layers go in the signature: a
        # re-quantized checkpoint at the same path must not reuse old numbers.
        sig = ckpt_sig(args, {"config": name, "ckpt": os.path.abspath(path),
                              "layers": quant_layers(path)})

        def open_quant(path=path, name=name):
            wait_for_vram(args.wait_gb)
            Q.status(f"=== {name.upper()} — comparing against the baseline ===")
            return load_model(path, args.gpu_gb, args.gpu_expert_layers)

        rows, summary = run_quantized(name, windows, refs, base_gens, args,
                                      gsm_rows, tokenizer,
                                      os.path.join(out_dir, f"ckpt_{name}.pt"),
                                      sig, open_quant)
        all_rows += rows
        summaries.append(summary)
        print(f"    {name}: KL={summary['kl_mean']:.3e}  "
              f"top1={summary['top1_agree_pct']:.2f}%  "
              f"routing={summary['route_expert_overlap_pct']:.3f}%  "
              f"first_div={summary['gen_first_div_mean']:.1f}")

    # --- report ---
    table = build_table(summaries, baseline_gsm, layer_note)
    print()
    print(table)

    csv_path = os.path.join(out_dir, "per_prompt.csv")
    save_csv(csv_path, all_rows)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({"model": args.baseline, "args": vars(args),
                   "baseline_gsm8k": baseline_gsm, "configs": summaries}, f, indent=2)
    with open(os.path.join(out_dir, "table.txt"), "w") as f:
        f.write(table + "\n")
    Q.status(f"wrote {csv_path}, summary.json and table.txt to {out_dir}")


if __name__ == "__main__":
    main()
