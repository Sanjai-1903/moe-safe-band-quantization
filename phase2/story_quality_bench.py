"""
story_quality_bench.py - generation-QUALITY benchmark for safe-band vs all-layer int8
=====================================================================================
Question: does safe-band int8 keep generation quality closer to the bf16 base than
all-layer int8? Accuracy benchmarks tie; this probes long-form story quality, where
divergence can compound.

MEMORY-SAFE DESIGN: run ONE config per process (MPS does not release a 14 GB model
when you reload inside one process, so base+safe+all in one run OOMs on 24 GB).
Each gen step saves to a shared stories file; the judge step reads it back.

STEP 1 - generate (run three times, each a fresh process):
  python story_quality_bench.py --config base --model allenai/OLMoE-1B-7B-0924 --safe-layers 4,5,6,7
  python story_quality_bench.py --config safe --model allenai/OLMoE-1B-7B-0924 --safe-layers 4,5,6,7
  python story_quality_bench.py --config all  --model allenai/OLMoE-1B-7B-0924 --safe-layers 4,5,6,7

STEP 2 - judge (needs Ollama running, e.g. gpt-oss):
  python story_quality_bench.py --config judge --model allenai/OLMoE-1B-7B-0924 --safe-layers 4,5,6,7 --judge-model gpt-oss

Server (Qwen-30B) is the real test - same commands, point --model at the 30B and pass its safe band.
On OLMoE this is only a smoke test (near-lossless, base model) - expect a tie.

Honest reading (decide before running):
  safe closer to base -> "safe-band preserves generation quality"
  all three tie       -> "int8 preserves story quality either way; the divergence is behavioural, not qualitative"

Output: results/<model>_stories.json (every story) and <model>_story_quality.json (scores).
"""

import argparse, gc, json, os, random, re, time

PROMPTS = [
    "Write a short story: a lighthouse keeper on a remote island receives a letter, 20 years late, from someone who has since died. The letter asks her to do one final thing. Include a twist at the end.",
    "Write a short story about two rival chefs forced to run one kitchen during a city-wide blackout. They must cook a wedding banquet with no power and a secret between them.",
    "Write a short story: a child finds a door in their grandmother's house that opens onto the same room, but ten years in the past. They can only pass messages, not objects.",
    "Write a short story about a retired detective who gets a case from his younger self, left in a time capsule he buried as a rookie. The case was never solved.",
    "Write a short story set on a generation ship where the crew discovers the destination planet was reached by another ship 200 years ago, and no one told them.",
    "Write a short story about a translator at a tense peace negotiation who realizes both sides are secretly saying the same thing, but neither will admit it.",
    "Write a short story: a street musician's melody is stolen by a famous composer. Years later the musician is asked to perform it at the composer's funeral.",
    "Write a short story about a town where it has rained for exactly 100 days, and on the 100th night the rain stops for one hour. Three strangers meet in that hour.",
    "Write a short story about a cartographer hired to map an island that keeps changing shape, and who slowly realizes the island is mapping her back.",
    "Write a short story: an AI tasked with preserving human art must choose which of two paintings to save from a failing archive, and each tells a different version of the same event.",
    "Write a short story about a night-shift hospital cleaner who can hear what comatose patients are dreaming, and one dream is a warning about someone still awake.",
    "Write a short story set during a long train journey where a grandfather teaches his grandchild a card game whose real rules are a coded family history.",
]

ASPECTS = ["coherence", "consistency", "creativity", "detail", "instruction_adherence", "fluency", "overall"]

JUDGE_TMPL = """You are a strict literary judge. Rate the STORY below on a 1-10 scale for each aspect.
Judge the story on its own merits only. Do not assume anything about who or what wrote it.

- coherence: plot holds together and progresses logically
- consistency: characters, facts and details stay consistent (no contradictions)
- creativity: originality of idea and execution
- detail: vividness and concrete specifics
- instruction_adherence: follows the situation it was asked to write
- fluency: grammar and readability
- overall: overall quality

SITUATION:
{prompt}

STORY:
{story}

Reply with ONLY a JSON object of integer scores 1-10, keys exactly:
coherence, consistency, creativity, detail, instruction_adherence, fluency, overall"""

PAIR_TMPL = """Two stories, A and B, were written for the SAME situation. Which is higher quality overall?
Judge each on its own merits. If truly equal, say tie.

SITUATION:
{prompt}

STORY A:
{a}

STORY B:
{b}

Reply with ONLY one word: A, B, or tie."""


def stories_path(output, model):
    short = model.rstrip("/").split("/")[-1]
    return os.path.join(output, f"{short}_stories.json")


# ---------- generation ----------
def quantize_layer_int8(layer):
    for _, p in list(layer.named_parameters()):
        if p.ndim < 2:
            continue
        import torch
        w = p.data.float()
        s = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
        p.data = ((w / s).round().clamp(-128, 127) * s).to(p.dtype)


def get_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise ValueError("cannot find layers")


def run_generate(args, config):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    safe = [int(x) for x in args.safe_layers.split(",") if x.strip()]
    if torch.backends.mps.is_available():
        device, dtype = "mps", torch.float16
    elif torch.cuda.is_available():
        device, dtype = "cuda", torch.float16
    else:
        device, dtype = "cpu", torch.float32

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # Load on CPU and quantize there, THEN move to the GPU. Quantizing on the
    # GPU makes a float32 temporary per weight and, for the "all" band (every
    # layer), that memory spike OOMs MPS. On CPU it uses system RAM instead, so
    # the GPU only ever holds the finished model.
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, trust_remote_code=True)
    layers = get_layers(model)
    n_layers = len(layers)
    band = {"base": [], "safe": safe, "all": list(range(n_layers))}[config]
    for i in band:
        quantize_layer_int8(layers[i])
    model = model.to(device)
    model.eval()
    if device == "mps":
        torch.mps.empty_cache()
    print(f"  [{config}] layers={n_layers} band={len(band)} device={device}")

    prompts = PROMPTS[:args.n_prompts]
    out = []
    for i, p in enumerate(prompts):
        if tok.chat_template:
            text = tok.apply_chat_template([{"role": "user", "content": p}],
                                           tokenize=False, add_generation_prompt=True)
        else:
            text = p + "\n\n"
        ids = tok(text, return_tensors="pt").to(device)
        t0 = time.time()
        with torch.inference_mode():
            g = model.generate(**ids, max_new_tokens=args.max_new_tokens,
                               do_sample=False, pad_token_id=tok.pad_token_id)
        out.append(tok.decode(g[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip())
        print(f"    {config} {i+1}/{len(prompts)} ({time.time()-t0:.0f}s)")
        if device == "mps":
            torch.mps.empty_cache()

    os.makedirs(args.output, exist_ok=True)
    path = stories_path(args.output, args.model)
    data = json.load(open(path)) if os.path.exists(path) else {"prompts": prompts, "stories": {}}
    data["prompts"] = prompts
    data["stories"][config] = out
    json.dump(data, open(path, "w"), indent=2)
    print(f"  saved {config} stories -> {path}")


# ---------- judging ----------
def ask_ollama(url, model, prompt):
    import requests
    r = requests.post(f"{url}/api/generate",
                      json={"model": model, "prompt": prompt, "stream": False,
                            "options": {"temperature": 0}}, timeout=900)
    r.raise_for_status()
    return r.json().get("response", "")


def parse_scores(text):
    out = {}
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            raw = json.loads(m.group(0))
            for a in ASPECTS:
                if a in raw:
                    out[a] = float(raw[a])
        except Exception:
            pass
    for a in ASPECTS:
        if a not in out:
            mm = re.search(rf'"?{a}"?\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)', text)
            if mm:
                out[a] = float(mm.group(1))
    return out


def run_judge(args):
    path = stories_path(args.output, args.model)
    if not os.path.exists(path):
        print(f"  no stories file at {path} - run the gen steps first"); return
    data = json.load(open(path))
    prompts = data["prompts"]
    stories = data["stories"]
    present = [c for c in ("base", "safe", "all") if c in stories]
    print(f"  judging configs: {present} | judge={args.judge_model}")

    # preflight: is Ollama up and does the judge model exist?
    import requests
    try:
        test = requests.post(f"{args.ollama_url}/api/generate",
                             json={"model": args.judge_model, "prompt": "ping", "stream": False},
                             timeout=120)
    except Exception as e:
        print(f"  cannot reach Ollama at {args.ollama_url}: {e}")
        print("  -> start Ollama (open the app, or run `ollama serve`) and retry.")
        return
    if test.status_code != 200:
        print(f"  Ollama returned {test.status_code}: {test.text[:200]}")
        print(f"  -> run `ollama list` for exact model names; the tag matters (e.g. gpt-oss:20b).")
        print(f"     If it's missing: `ollama pull {args.judge_model}`. Then re-run this judge step.")
        return

    scores = {c: {a: [] for a in ASPECTS} for c in present}
    for c in present:
        for i, p in enumerate(prompts):
            txt = ask_ollama(args.ollama_url, args.judge_model, JUDGE_TMPL.format(prompt=p, story=stories[c][i]))
            sc = parse_scores(txt)
            for a in ASPECTS:
                if a in sc:
                    scores[c][a].append(sc[a])
            print(f"    judged {c} {i+1}/{len(prompts)}")

    def mean(xs):
        return round(sum(xs) / len(xs), 2) if xs else float("nan")
    summary = {c: {a: mean(scores[c][a]) for a in ASPECTS} for c in present}

    wins = {"safe": 0, "all": 0, "tie": 0}
    if "safe" in stories and "all" in stories:
        for i, p in enumerate(prompts):
            flip = random.random() < 0.5
            a_txt, b_txt = (stories["safe"][i], stories["all"][i]) if not flip else (stories["all"][i], stories["safe"][i])
            v = ask_ollama(args.ollama_url, args.judge_model, PAIR_TMPL.format(prompt=p, a=a_txt, b=b_txt)).strip().lower()
            if v.startswith("a"):
                wins["safe" if not flip else "all"] += 1
            elif v.startswith("b"):
                wins["all" if not flip else "safe"] += 1
            else:
                wins["tie"] += 1

    print("\n  aspect (1-10)              " + "".join(f"{c:>8}" for c in present) +
          ("   safe_gap  all_gap" if "base" in present else ""))
    print("  " + "-" * 70)
    for a in ASPECTS:
        row = f"  {a:<24}" + "".join(f"{summary[c][a]:>8.2f}" for c in present)
        if "base" in present:
            b = summary["base"][a]
            sg = (summary["safe"][a] - b) if "safe" in present else float("nan")
            ag = (summary["all"][a] - b) if "all" in present else float("nan")
            row += f"   {sg:>+7.2f} {ag:>+7.2f}"
        print(row)
    if wins["safe"] + wins["all"] + wins["tie"]:
        print(f"\n  pairwise safe vs all: safe={wins['safe']} all={wins['all']} tie={wins['tie']}")

    if {"base", "safe", "all"} <= set(present):
        sg = summary["safe"]["overall"] - summary["base"]["overall"]
        ag = summary["all"]["overall"] - summary["base"]["overall"]
        print("\n  " + "-" * 70)
        if sg > ag + 0.1:
            print(f"  VERDICT: safe-band stays closer to base quality (overall gap {sg:+.2f} vs {ag:+.2f}).")
        elif ag > sg + 0.1:
            print(f"  VERDICT: all-layer is closer to base (gap {ag:+.2f} vs {sg:+.2f}).")
        else:
            print(f"  VERDICT: tie - int8 preserves story quality either way (gaps {sg:+.2f} / {ag:+.2f}).")

    short = args.model.rstrip("/").split("/")[-1]
    out = os.path.join(args.output, f"{short}_story_quality.json")
    json.dump({"summary": summary, "pairwise": wins}, open(out, "w"), indent=2)
    print(f"\n  saved scores -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=["base", "safe", "all", "judge"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--safe-layers", required=True)
    ap.add_argument("--judge-model", default="gpt-oss")
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--max-new-tokens", type=int, default=600)
    ap.add_argument("--n-prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--output", default="results")
    args = ap.parse_args()
    if args.config == "judge":
        run_judge(args)
    else:
        run_generate(args, args.config)


if __name__ == "__main__":
    main()
