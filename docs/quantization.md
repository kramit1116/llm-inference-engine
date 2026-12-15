# S7: int8 and int4 weight quantization

Decoding reads every weight once per generated token, so on a GPU it is limited by memory bandwidth, and
smaller weights mean faster decoding and larger batches. Weight-only quantization stores the projection
matrices as small integers plus scales and keeps activations in floating point.

Code: `src/llmengine/quant.py`.

- **int8:** symmetric, one scale per output channel (`scale = max|w| / 127`).
- **int4:** symmetric, one scale per group of 128 input columns (`scale = max|w| / 7`, values -8..7), two
  values packed per byte (low nibble = even column, high nibble = odd column, stored with offset 8). The input
  dimension is zero-padded to a multiple of the group size.
- Only the attention and MLP projections are quantized. The embedding table (also the tied LM head), norms
  and biases stay fp32. The embedding is large for a small model: it is 189 MB of the 360M-shape model's
  1,447 MB in fp32, which is why the int8 and int4 totals below do not shrink by 4x and 8x.
- **How it runs:** `QuantLinear.forward` expands the weight to the activation dtype and calls a normal
  matmul. There is no fused int8/int4 kernel here (the brief allows PyTorch for tensors only), so every call
  pays for the expansion. Whether PyTorch's own integer matmul would help on this CPU was not tried.

## Tests

`tests/test_quant.py`: rounding error never exceeds half a quantization step, for every element, for both
formats; packing and unpacking is exact for in-features that are not a multiple of the group size; zero weights
do not divide by zero; the projection weights shrink by at least 3x (int8) and 4.5x (int4) in bytes; logits of a
quantized random model stay within 5% relative error; perplexity of int8 is within 5% of fp32 on a random model.
These tests show the code is right. They say nothing about quality on a real model.

## Results: speed and memory

Command: `python benchmarks/s7_quant_speed.py` -> `results/s7_quant_speed.json`. 360M shapes with **random
weights**, 4 CPU threads, 64-token prompt, 24 new tokens, median of 3 runs.

| variant | weights | decode tok/s | prefill tok/s |
|---|---|---|---|
| fp32 | 1,447 MB | 16.9 | 295 |
| int8 | 505 MB | 8.9 | 240 |
| int4, group 128 | 364 MB | 3.9 | 131 |

Memory falls as expected, but **on this CPU quantization makes decoding slower**: 1.9x slower for int8 and
4.3x slower for int4. This is the risk named in the design. Without a fused kernel, each layer's weights are
converted back to fp32 on every token. That is an extra full pass over a larger fp32 tensor, and for int4 it
also includes unpacking and scale multiplication. The speed gain from quantization comes from reading fewer
bytes inside the kernel, which this implementation does not do. So the honest summary is: this code
demonstrates the formats and the memory saving, and it is not a fast quantized engine.

## Results: quality

Real SmolLM2-360M-Instruct weights, Kaggle CPU kernel, 2026-12-15; `results/s7_quant_quality_real.json`
(`benchmarks/s7_quant_quality.py`; perplexity over 4,096 tokens of text in windows of 512; greedy agreement over 16 prompts
against the fp32 model, teacher-forced).

| variant | weights | perplexity | greedy agreement with fp32 |
|---|---|---|---|
| fp32 | 1,447 MB | 17.837 | 100% |
| int8 (per-channel) | 505 MB | 17.836 | 98.4% |
| int4 (group 128) | 364 MB | 23.149 | 69.5% |

int8 is free in perplexity terms and costs about 1.6% of greedy tokens; int4 at group size 128 costs 30% more perplexity and
changes 30% of greedy choices. One text slice and one model: the ranking is the finding, not the exact percentages.
