# Masked attention in CUDA for small head dims

A CUDA kernel for masked multi-head attention, with a hand-written backward pass and a PyTorch interface. It is built for the decoder of a MaskFormer-style model on particle-detector data, where standard attention backends fit badly:

- **The head dim is tiny** (64 / 16 heads = 4).
- **The shapes are lopsided**: about 1.5k queries against 65k points, and the reverse.
- **The mask is arbitrary** and changes at every layer, so it can't be compiled in or cheaply turned into blocks.

## Results

Forward + backward over the 12 attention calls of a 4-layer decoder, fp16, on an RTX 4090 Laptop. Inputs were captured from a real training step. Memory is the peak above the inputs for the largest call.

| Batch x points | | SDPA efficient | FlexAttention | Flex, mask prebuilt | This kernel |
|---|---|---|---|---|---|
| 1 x 65,536 | time | 401.4 ms | 233.6 ms | **114.6 ms** | 145.9 ms |
| | memory | 489 MiB | 2497 MiB | 139 MiB | **57 MiB** |
| 4 x 32,768 | time | 475.9 ms | 229.5 ms | 147.3 ms | **141.8 ms** |
| | memory | 722 MiB | 1664 MiB | 276 MiB | **113 MiB** |
| 6 x 32,768 | time | 539.6 ms | 142.9 ms | 103.1 ms | **94.8 ms** |
| | memory | 937 MiB | 624 MiB | 410 MiB | **168 MiB** |

"FlexAttention" includes building the `BlockMask`, which is needed whenever the mask changes. "Mask prebuilt" leaves that out and is Flex's best case.

**Over a whole training step the gain is much smaller:** 1.16-1.22x faster than SDPA and 1.03-1.05x faster than Flex, because attention is only part of the step.

> These numbers were measured on 2026-12-04, before multiple lanes per query were added and before the code was cleaned up for this repo. They have not been re-measured on the current version.

## How it works

**Forward.** Each query streams over the keys in tiles staged in shared memory and keeps a running softmax (max, denominator, weighted sum), as in FlashAttention. The N x M score matrix is never stored. The log-sum-exp per query is saved for the backward pass.

**Lanes per query.** With few queries, one thread per query leaves most of the GPU idle. Forward and dQ can instead split a query's keys over 2-32 threads of a warp and combine the partial softmaxes with warp shuffles. The launcher picks the number from the grid size and key count.

**Backward.** Two kernels, so no atomics are needed:

1. `dQ` runs one query per thread (or group of lanes). It also computes `D = sum(P * dP)` for each query. Since `dQ = sum(P * dP * k) - D * sum(P * k)`, one pass over the keys is enough.
2. `dK/dV` runs one key per thread and reads `D`.

Attention probabilities are recomputed from the saved log-sum-exp, and the forward output does not need to be saved.

**Masks and layouts.** The bool mask is read directly through its strides, so transposed and expanded masks need no copy. Q, K and V can be non-contiguous too. Accumulation is always fp32, with fp32, fp16 or bf16 inputs.

## Usage

Needs PyTorch with CUDA (2.3+ for the benchmark), `nvcc` and `ninja`. The extension compiles on first use.

```python
from masked_attention import masked_attention

# q: (B, H, Q, Dh)   k, v: (B, H, K, Dh)   mask: bool (B, Q, K), True = may attend
out = masked_attention(q, k, v, mask=mask)
out.sum().backward()
```

```shell
pip install pytest ninja
pytest                        # output and gradients against a pure-torch reference
python benchmarks/bench.py    # synthetic data, against SDPA efficient
```

## Limitations

- Head dims 4, 8, 16 and 32 only; anything else falls back to plain PyTorch.
- One mask for all heads, no dropout, no double backward.
- Masked pairs are skipped one by one, so a mostly empty mask still costs a full scan. Flex can skip whole blocks.
- The lane heuristic was only developed on one GPU.

## Layout

| Path | Contents |
|---|---|
| `masked_attention/csrc/kernels.cuh` | The three kernels |
| `masked_attention/csrc/launcher.cu` | Lane selection, template dispatch, launches |
| `masked_attention/attention.py` | Autograd function, build, PyTorch reference |
| `tests/` | Lanes, head dims, dtypes, mask layouts, padding, empty rows |
| `benchmarks/bench.py` | Synthetic benchmark |
