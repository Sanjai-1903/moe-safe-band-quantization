# Upstream contribution — llm-compressor

Draft of a contribution to [`vllm-project/llm-compressor`](https://github.com/vllm-project/llm-compressor),
applying the safe-band / sensitivity idea from this repo on top of their API.

## The gap it fills

llm-compressor supports mixed precision — you can keep any layer at full
precision via a recipe's `ignore` list. But **you choose those layers by hand.**
Their own MoE example keeps the router gate full-precision because it is
"sensitive to quantization," yet nothing in the library *measures* sensitivity
and selects the layers for you.

`sensitivity_guided_moe_example.py` closes that gap: it probes each decoder
layer's int8 sensitivity (mean KL vs the bf16 model), picks the least-sensitive
"safe band," and builds the `ignore` list automatically, then runs their standard
`oneshot` + `GPTQModifier` to produce a W8A8 compressed-tensors model.

## How to submit it

1. Fork `vllm-project/llm-compressor`, read `CONTRIBUTING`, `pip install -e .`.
2. Open a short issue first describing the feature (auto sensitivity-guided
   mixed precision), noting it complements the existing manual `ignore` and the
   REAP expert-pruning modifier rather than duplicating them.
3. Place this file under `examples/quantizing_moe/` and follow the PR template.
4. Iterate with reviewers in `#sig-quantization` on the vLLM Slack.

## A second, lower-bar gap

**JetMoE has no support anywhere in the repo**, and OLMoE appears only in an
expert-pruning example (no quantization example). Adding MoE calibration support
or a quantization example for either — using the
[MoE support guide](https://github.com/vllm-project/llm-compressor/blob/main/docs/developer-tutorials/add-moe-support.md)
— is a concrete, well-scoped contribution for models studied in this repo.
