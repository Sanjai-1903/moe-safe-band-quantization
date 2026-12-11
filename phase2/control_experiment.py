"""
control_experiment.py — does the SELECTION matter, or just the layer COUNT?
==========================================================================
fidelity_eval.py shows that the safe-band int8 checkpoint (21 of 48 layers)
stays closer to the bf16 baseline than the all-layer one (48 of 48). A reviewer
can dismiss that for free: of course 21 quantized layers drift less than 48.

This script removes the layer count from the argument. Every config here
quantizes EXACTLY the same number of layers; only WHICH layers changes:

  safe-21     the n least-sensitive layers  (the existing safe_band checkpoint)
  random-21   n layers drawn at random, repeated for 3 fixed seeds
  worst-21    the n MOST-sensitive layers   (opposite end of the same ranking)

Hypothesis: safe-21 >> random-21 >> worst-21 on every fidelity metric. If that
ordering holds, the per-layer sensitivity ranking is selecting the right layers,
not merely fewer of them. The random bands are the honest middle: a single
random draw could get lucky, so three seeds are measured and the mean is what
goes in the table (min/max are printed underneath).

Everything that touches a model is imported, not copied:
  * layer picking, quantizing, saving, loading, placement -> qwen_moe_quant (Q)
  * the metrics, the baseline recording, checkpointing   -> fidelity_eval (F)
so this script cannot drift from the numbers the main pipeline produces.

Reuse, so nothing expensive is recomputed:
  * the bf16 baseline recording is read from the SAME ckpt_baseline.pt the
    fidelity run wrote (--ckpt_dir), so the bf16 model is never loaded
  * the safe-band int8 checkpoint on disk is reused, never rebuilt
  * a config already measured in that ckpt_dir is reused as-is

Sizing note: a 21-of-48 int8 checkpoint is LARGER than the all-48 one (44.7 GB
vs 29.1 GB) because the 27 unquantized layers stay bf16. So the GPU budget here
has to be bigger than the one the all-layer fidelity run used, not smaller.
Pin the same --gpu_expert_layers for every config, as always: residency must not
be what differs between the bands.

Usage (one command):

  ./venv/bin/python -u control_experiment.py \
      --model models/Qwen3-30B-A3B-Instruct-2507 \
      --gpu_gb 50 --gpu_expert_layers 48

Any MoE model works the same way — point --model at the folder and it finds
that model's sensitivity search, band size and checkpoint names by itself:

  ./venv/bin/python -u control_experiment.py \
      --model models/Qwen3.5-35B-A3B --gpu_gb 62 --gpu_expert_layers 40

Output: control_output/<model>/summary.json, per_prompt.csv, table.txt
"""

import argparse
import json
import os
import random
import time

import qwen_moe_quant as Q
import fidelity_eval as F


OUT_ROOT = "./control_output"

# The safe band keeps the config name fidelity_eval.py used, so its existing
# ckpt_safe_band.pt matches this run's signature and is reused instead of
# re-measured. The other bands are new names and get their own ckpt files.
SAFE = "safe_band"


# ---------------------------------------------------------------------------
# The sensitivity ranking
# ---------------------------------------------------------------------------

def find_search_json(model_dir, override):
    """Where the Oct 16 safe-band search wrote its per-layer scores.

    Q.set_model() already knows each model's output folder (Qwen1.5-MoE keeps
    its original name), so ask it rather than rebuilding the path here.
    """
    if override:
        return override
    Q.set_model(model_dir)
    return os.path.join(Q.OUT_DIR, "safe_band_search.json")


def read_sensitivity(path):
    """[(layer, sensitivity)] sorted least-sensitive first, plus the band the
    search itself picked. One composite score per layer, already normalized by
    the search — this script only ranks, it never re-runs the probe."""
    with open(path) as f:
        search = json.load(f)
    rows = search["per_layer"]
    ranked = sorted((r["layer"], r["sensitivity"]) for r in rows)
    ranked = sorted(ranked, key=lambda pair: pair[1])
    search_band = sorted(r["layer"] for r in rows if r.get("safe"))
    return ranked, search_band, len(rows)


def pick_bands(ranked, n_layers, n_band, seeds):
    """The three kinds of band, all exactly n_band layers wide.

    Returns [(internal_name, display_label, sorted layer list)]. The internal
    name doubles as the checkpoint-state filename, so safe_band keeps the name
    fidelity_eval.py used and its existing measurement is reused.
    """
    least = [layer for layer, _ in ranked]
    bands = []
    bands.append((SAFE, f"safe-{n_band}", sorted(least[:n_band])))
    for seed in seeds:
        picked = random.Random(seed).sample(range(n_layers), n_band)
        bands.append((f"random_{n_band}_s{seed}", f"random-{n_band} s{seed}",
                      sorted(picked)))
    bands.append((f"worst_{n_band}", f"worst-{n_band}", sorted(least[-n_band:])))
    return bands


# ---------------------------------------------------------------------------
# Building the int8 checkpoints the control needs
# ---------------------------------------------------------------------------

def checkpoint_dir(name, safe_dir):
    """Where a band's int8 checkpoint lives. safe_band is the one already on
    disk; the others follow the same naming the main pipeline uses."""
    if name == SAFE:
        return safe_dir
    suffix = name.replace("_", "-")
    return os.path.join(Q.CKPT_ROOT, f"{Q.CKPT_PREFIX}-int8-{suffix}")


def build_checkpoint(model_dir, tokenizer, layers, targets, qdir):
    """Quantize `layers` to int8 and save, unless that exact checkpoint is
    already on disk. Each build loads the bf16 model once, so this is the
    expensive part of the run — reuse matters."""
    if Q.ckpt_matches(qdir, layers, targets):
        print(f"    reusing {os.path.basename(qdir)} ({len(layers)} layers)")
        return
    Q.status(f"building {os.path.basename(qdir)}: int8 on {len(layers)} layers")
    t0 = time.time()
    Q.set_model(model_dir)
    model = Q.load_bf16()
    Q.quantize_model(model, layers, targets)
    Q.save_quantized(model, tokenizer, qdir,
                     {"bits": 8, "scheme": "per-channel symmetric absmax",
                      "layers": layers, "targets": targets})
    Q.free(model)
    print(f"    built in {time.time() - t0:.0f}s -> {qdir} "
          f"({Q.dir_size_gb(qdir)} GB)")


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def is_better(a, b, direction):
    """True when a is strictly better than b for this metric's direction.
    NaN never wins, so a missing measurement cannot fake a passing ordering."""
    if a is None or b is None or a != a or b != b:
        return False
    if direction == "low":
        return a < b
    return a > b


def column_values(summaries, names, key):
    """The metric values for one column. A random column has several configs,
    so return the list and let the caller average it."""
    by_name = {s["config"]: s for s in summaries}
    out = []
    for n in names:
        if n in by_name:
            out.append(by_name[n].get(key))
    return [v for v in out if isinstance(v, (int, float))]


def build_control_table(summaries, safe_name, random_names, worst_name,
                        bands, n_band, baseline_gsm):
    """safe | random (mean of seeds) | worst, with the ordering verdict per row.

    Metric labels, formats and directions come straight from F.METRICS so this
    table can never disagree with the fidelity table about what "better" means.
    """
    lines = []
    width = 110          # wide enough that the longest metric label still has a gap
    lines.append("=" * width)
    lines.append("  CONTROL: SAME LAYER COUNT, DIFFERENT LAYERS")
    lines.append("=" * width)
    lines.append(f"  every config is int8 on exactly {n_band} layers — only WHICH layers differs")
    lines.append("")
    for _, label, layers in bands:
        lines.append(f"  {label:<16} {layers}")
    lines.append("")
    lines.append("  " + "metric".ljust(46) + "safe".ljust(13) + "random(mean)".ljust(15)
                 + "worst".ljust(13) + "s>r".ljust(6) + "r>w".ljust(6) + "ordering")
    lines.append("  " + "-" * (width - 4))

    held, total = 0, 0
    verdicts = []
    for label, key, fmt, direction in F.METRICS:
        if key is None:
            lines.append("")
            lines.append("  " + label)
            continue
        safe_vals = column_values(summaries, [safe_name], key)
        rand_vals = column_values(summaries, random_names, key)
        worst_vals = column_values(summaries, [worst_name], key)
        if not (safe_vals and rand_vals and worst_vals):
            continue
        safe = safe_vals[0]
        rmean = F.mean(rand_vals)
        worst = worst_vals[0]

        sr = is_better(safe, rmean, direction)
        rw = is_better(rmean, worst, direction)
        ok = sr and rw
        held += 1 if ok else 0
        total += 1
        verdicts.append({"metric": label, "key": key, "direction": direction,
                         "safe": safe, "random_mean": rmean,
                         "random_min": min(rand_vals), "random_max": max(rand_vals),
                         "worst": worst, "safe_beats_random": sr,
                         "random_beats_worst": rw, "ordering_held": ok})

        lines.append("    " + label.ljust(44)
                     + fmt.format(safe).ljust(13)
                     + fmt.format(rmean).ljust(15)
                     + fmt.format(worst).ljust(13)
                     + ("yes" if sr else "NO").ljust(6)
                     + ("yes" if rw else "NO").ljust(6)
                     + ("HELD" if ok else "broken"))

    lines.append("")
    lines.append(f"  ordering held on {held}/{total} metrics")
    lines.append("")
    lines.append("  random-" + str(n_band) + " spread across seeds (mean is the column above)")
    lines.append("  " + "metric".ljust(46) + "min".ljust(15) + "mean".ljust(15) + "max")
    lines.append("  " + "-" * (width - 4))
    for v in verdicts:
        fmt = dict((m[1], m[2]) for m in F.METRICS if m[1])[v["key"]]
        lines.append("    " + v["metric"].ljust(44)
                     + fmt.format(v["random_min"]).ljust(15)
                     + fmt.format(v["random_mean"]).ljust(15)
                     + fmt.format(v["random_max"]))
    if baseline_gsm:
        lines.append("")
        lines.append(f"    (baseline GSM8K exact match: {baseline_gsm[0]:.2f}% "
                     f"of {baseline_gsm[1]} questions)")
    lines.append("")
    lines.append("  Reading it: 'ordering' is safe better-than random better-than worst for that")
    lines.append("  metric. HELD on the KL / agreement / routing / divergence rows means the")
    lines.append("  sensitivity ranking picks the right layers, not just fewer layers.")
    lines.append("=" * width)
    return "\n".join(lines), verdicts, (held, total)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="models/Qwen3-30B-A3B-Instruct-2507",
                   help="bf16 model folder (the ground truth, and the model the "
                        "int8 bands are built from)")
    p.add_argument("--safe_band", default=None,
                   help="existing safe-band int8 checkpoint "
                        "(default: models/<prefix>-int8-safe-band)")
    p.add_argument("--search_json", default=None,
                   help="safe_band_search.json holding the per-layer sensitivity "
                        "(default: <model>_quant_output/safe_band_search.json)")
    p.add_argument("--n_band", type=int, default=None,
                   help="layers per band (default: however many the safe-band "
                        "checkpoint already has)")
    p.add_argument("--seeds", default="0,1,2",
                   help="comma list of random-band seeds (default 0,1,2)")
    p.add_argument("--ckpt_dir", default=None,
                   help="where ckpt_*.pt live, so the bf16 baseline recording and "
                        "any config already measured are reused "
                        "(default: fidelity_output/<model>)")
    p.add_argument("--build_only", action="store_true",
                   help="build the int8 bands and stop, measuring nothing")

    # The measurement settings below must match the ones the baseline recording
    # was made with, or ckpt_baseline.pt is rejected and the bf16 model is
    # loaded and re-scored. The defaults are what the Oct 29 fidelity run used.
    p.add_argument("--n_prompts", type=int, default=150)
    p.add_argument("--ctx", type=int, default=512)
    p.add_argument("--score_pos", type=int, default=128)
    p.add_argument("--topk", type=int, default=64)
    p.add_argument("--n_gen", type=int, default=40)
    p.add_argument("--gen_ctx", type=int, default=128)
    p.add_argument("--gen_tokens", type=int, default=128)
    p.add_argument("--gsm8k", type=int, default=0,
                   help="GSM8K questions per config (0 = skip; it is ~4 h each "
                        "and the control is about fidelity, not accuracy)")
    p.add_argument("--gsm8k_tokens", type=int, default=256)
    p.add_argument("--gpu_gb", type=float, default=50.0,
                   help="weight budget on the GPU. A 21-of-48 int8 checkpoint is "
                        "44.7 GB (the 27 bf16 layers dominate), so this needs to be "
                        "larger than the all-layer run's budget, not smaller")
    p.add_argument("--gpu_expert_layers", type=int, default=None)
    p.add_argument("--gpu_auto", action="store_true")
    p.add_argument("--gpu_headroom_gb", type=float, default=5.0)
    p.add_argument("--gpu_grow_every", type=float, default=60.0)
    p.add_argument("--wait_gb", type=float, default=0.0)
    p.add_argument("--ckpt_every", type=int, default=25)
    p.add_argument("--no_resume", dest="resume", action="store_false")
    p.add_argument("--heartbeat", type=float, default=10.0)
    args = p.parse_args()

    if args.gpu_auto and Q.FAST_MOE:
        p.error("--gpu_auto requires FAST_MOE=0 in the environment (same rule as "
                "fidelity_eval.py: a resident expert would run a different kernel "
                "than a streamed one).")

    # fidelity_eval reads the run's settings from its own module global, so the
    # placement hook and load_model see them. Set it before anything loads.
    args.baseline = args.model
    F.ARGS = args

    Q.set_model(args.model)
    safe_dir = args.safe_band or os.path.join(Q.CKPT_ROOT,
                                              f"{Q.CKPT_PREFIX}-int8-safe-band")
    if not os.path.isdir(safe_dir):
        p.error(f"no safe-band checkpoint at {safe_dir} — build it with "
                f"qwen_moe_quant.py first, or pass --safe_band")

    # Every band must quantize the same PARTS of a layer as the safe band did,
    # or the comparison measures the target set instead of the layer choice.
    with open(os.path.join(safe_dir, "quant_config.json")) as f:
        targets = json.load(f)["targets"]
    safe_layers = sorted(F.quant_layers(safe_dir))
    n_band = args.n_band or len(safe_layers)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    search_path = find_search_json(args.model, args.search_json)
    if not os.path.exists(search_path):
        p.error(f"no sensitivity search at {search_path} — run the safe-band "
                f"search for this model first, or pass --search_json")
    ranked, search_band, n_layers = read_sensitivity(search_path)

    Q.start_heartbeat(args.heartbeat)
    out_dir = os.path.join(OUT_ROOT, os.path.basename(args.model.rstrip("/")))
    os.makedirs(out_dir, exist_ok=True)
    ckpt_dir = args.ckpt_dir or os.path.join(F.OUT_ROOT,
                                             os.path.basename(args.model.rstrip("/")))
    os.makedirs(ckpt_dir, exist_ok=True)

    bands = pick_bands(ranked, n_layers, n_band, seeds)

    print()
    print(f"  model:        {args.model}  ({n_layers} layers)")
    print(f"  sensitivity:  {search_path}")
    print(f"  targets:      {targets}")
    print(f"  band width:   {n_band} layers per config, {len(bands)} configs")
    print(f"  ckpt reuse:   {ckpt_dir}")
    print(f"  results ->    {out_dir}")
    print()
    for name, label, layers in bands:
        overlap = len(set(layers) & set(safe_layers))
        print(f"    {label:<16} {layers}  (shares {overlap}/{n_band} with safe)")
    print()

    # The safe band this script derives from the ranking must be the band the
    # checkpoint on disk was actually built from, or safe-21 is not the config
    # the fidelity run measured and the comparison is meaningless.
    derived_safe = dict((n, l) for n, _, l in bands)[SAFE]
    if derived_safe != safe_layers:
        print(f"  !! the {n_band} least-sensitive layers in {os.path.basename(search_path)}")
        print(f"     are {derived_safe}")
        print(f"     but {os.path.basename(safe_dir)} holds {safe_layers}")
        print(f"     Measuring the checkpoint on disk. They should match — check "
              f"--n_band and the search output.")
        print()
    if search_band and sorted(search_band) != safe_layers:
        print(f"  note: the search's own band was {search_band}")
        print()

    # --- build every band that is not on disk yet ---
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    dirs = {}
    for name, label, layers in bands:
        qdir = checkpoint_dir(name, safe_dir)
        dirs[name] = qdir
        if name == SAFE:
            print(f"    reusing {os.path.basename(qdir)} (safe band, never rebuilt)")
            continue
        build_checkpoint(args.model, tokenizer, layers, targets, qdir)
    print()
    if args.build_only:
        Q.status("--build_only: checkpoints are on disk, measuring nothing")
        return

    # --- the shared bf16 baseline recording, read once ---
    Q.status("=== BASELINE (bf16) — reused if already recorded ===")
    windows = F.build_windows(Q.load_wikitext_ids(tokenizer), args.n_prompts, args.ctx)
    if args.score_pos >= args.ctx:
        args.score_pos = args.ctx - 1
    print(f"    {len(windows)} prompts x {args.ctx} tokens, "
          f"{args.score_pos} scored positions each")
    gsm_rows = F.load_gsm8k(args.gsm8k) if args.gsm8k else None

    def open_baseline():
        F.wait_for_vram(args.wait_gb)
        Q.status("=== BASELINE (bf16) — recording ground truth ===")
        return F.load_model(args.baseline, args.gpu_gb, args.gpu_expert_layers)

    refs, base_gens, baseline_gsm = F.run_baseline(
        windows, args, gsm_rows, tokenizer,
        os.path.join(ckpt_dir, "ckpt_baseline.pt"), F.ckpt_sig(args), open_baseline)
    if baseline_gsm:
        print(f"    baseline GSM8K: {baseline_gsm[0]:.2f}%")

    # --- measure each band, one model at a time ---
    all_rows, summaries = [], []
    for name, label, layers in bands:
        path = dirs[name]
        sig = F.ckpt_sig(args, {"config": name, "ckpt": os.path.abspath(path),
                                "layers": F.quant_layers(path)})

        def open_quant(path=path, label=label):
            F.wait_for_vram(args.wait_gb)
            Q.status(f"=== {label.upper()} — comparing against the baseline ===")
            return F.load_model(path, args.gpu_gb, args.gpu_expert_layers)

        rows, summary = F.run_quantized(name, windows, refs, base_gens, args,
                                        gsm_rows, tokenizer,
                                        os.path.join(ckpt_dir, f"ckpt_{name}.pt"),
                                        sig, open_quant)
        summary["label"] = label
        summary["layers"] = layers
        all_rows += rows
        summaries.append(summary)
        print(f"    {label}: KL={summary['kl_mean']:.3e}  "
              f"top1={summary['top1_agree_pct']:.2f}%  "
              f"routing={summary['route_expert_overlap_pct']:.3f}%  "
              f"first_div={summary['gen_first_div_mean']:.1f}")

    # --- report ---
    random_names = [n for n, _, _ in bands if n.startswith("random_")]
    worst_name = [n for n, _, _ in bands if n.startswith("worst_")][0]
    table, verdicts, (held, total) = build_control_table(
        summaries, SAFE, random_names, worst_name, bands, n_band, baseline_gsm)
    print()
    print(table)

    csv_path = os.path.join(out_dir, "per_prompt.csv")
    F.save_csv(csv_path, all_rows)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({"model": args.model,
                   "args": vars(args),
                   "n_layers": n_layers,
                   "n_band": n_band,
                   "targets": targets,
                   "seeds": seeds,
                   "search_json": search_path,
                   "bands": [{"config": n, "label": l, "layers": ly}
                             for n, l, ly in bands],
                   "checkpoints": dirs,
                   "baseline_gsm8k": baseline_gsm,
                   "configs": summaries,
                   "ordering": verdicts,
                   "ordering_held": held,
                   "ordering_total": total}, f, indent=2)
    with open(os.path.join(out_dir, "table.txt"), "w") as f:
        f.write(table + "\n")
    Q.status(f"wrote {csv_path}, summary.json and table.txt to {out_dir}")
    print(f"  ordering held on {held}/{total} metrics")


if __name__ == "__main__":
    main()
