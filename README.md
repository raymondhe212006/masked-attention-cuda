# Masked attention in CUDA for small head dims

A CUDA kernel for masked multi-head attention, with a hand-written backward pass and a PyTorch interface. It is built for the decoder of a MaskFormer-style model on particle-detector data, where standard attention backends fit badly:

- **The head dim is tiny:** 8, with 16 heads.
- **The shapes are lopsided**: 512-1,536 queries against 32k-65k points, and the reverse.
- **The mask is arbitrary** and changes at every layer, so it can't be compiled in or cheaply turned into blocks.

## Results

Forward + backward on 16 attention calls captured from real training (4 decoder layers, both directions, two datasets). Speedups are geometric means, with the range over single calls in brackets.

| GPU | Precision | Speed vs SDPA efficient | Speed vs FlexAttention | Memory vs SDPA | Memory vs Flex |
|---|---|---|---|---|---|
| RTX 4090 Laptop | fp32 | **8.8x** (5.6-13.4x) | **3.2x** (2.9-3.7x) | 6.2x less | 21x less |
| RTX 4090 Laptop | fp16 | **3.2x** (1.6-6.7x) | **1.7x** (1.5-1.9x) | 7.5x less | 40x less |
| A100 (quarter share) | fp32 | **4.4x** (2.5-8.4x) | **2.3x** (1.7-3.0x) | 6.2x less | 21x less |
| A100 (quarter share) | fp16 | **2.2x** (0.9-4.8x) | **1.3x** (1.0-1.7x) | 7.5x less | 40x less |

Memory is the peak above the inputs. Flex includes building its `BlockMask`, because the mask changes on every call. That build is almost all of its memory. With a prebuilt mask Flex is much closer: in fp16 it ran level with an earlier single-lane version of this kernel, and faster on the largest inputs.

Time per call on the RTX 4090 Laptop, averaged over the 4 layers:

| Call (batch x queries x keys) | fp32: this kernel / SDPA / Flex | fp16: this kernel / SDPA / Flex |
|---|---|---|
| 4 x 512 x 32,768 | **15.7** / 207.2 / 57.2 ms | **14.8** / 96.8 / 28.0 ms |
| 4 x 32,768 x 512 | **16.3** / 92.5 / 54.6 ms | **15.5** / 24.7 / 23.9 ms |
| 1 x 1,536 x 65,536 | **16.6** / 141.8 / 50.6 ms | **15.6** / 66.6 / 27.0 ms |
| 1 x 65,536 x 1,536 | **15.8** / 150.3 / 47.0 ms | **15.2** / 37.0 / 24.8 ms |

**Whole training step (bf16-mixed):** 1.18-1.21x faster than SDPA and 1.10-1.11x faster than Flex, since attention is only part of the step.

**Accuracy:** the worst relative error against a float64 reference is 8.1e-5 in fp32 (SDPA 5.0e-5, Flex 1.7e-2).

These were measured inside the training codebase. This repo has the same kernels with a simplified launcher.

### Why real masks matter

The kernel only does work for visible pairs, and neighboring queries in the real data agree on 97-99% of their keys, so the threads of a warp rarely diverge. Random masks lose that advantage. On the 4 x 32,768 x 512 call:

| Mask | Visible pairs | fp32: this kernel / SDPA / Flex | fp16: this kernel / SDPA / Flex |
|---|---|---|---|
| Real | 39% | **15.9** / 92.5 / 54.5 ms | **15.1** / 24.7 / 23.9 ms |
| Random | 70% | **51.7** / 92.1 / 91.3 ms | 51.2 / **24.3** / 34.9 ms |

## How it works

**Forward.** Each query streams over the keys in tiles staged in shared memory and keeps a running softmax (max, denominator, weighted sum), as in FlashAttention. The N x M score matrix is never stored. The log-sum-exp per query is saved for the backward pass.

**Lanes per query.** With few queries, one thread per query leaves most of the GPU idle. Forward and dQ can instead split a query's keys over 2-32 threads of a warp and combine the partial softmaxes with warp shuffles. The launcher picks the number from the grid size and key count. On the 512-query call, going from one lane to two raised GPU occupancy from 28% to 52% and cut the forward and dQ kernels from about 19 ms to 12 ms each.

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
python benchmarks/bench.py    # random masks, against SDPA efficient
```

The benchmark uses random masks, so expect smaller speedups than on real data, and slowdowns in fp16.

## Limitations

- Head dims 4, 8, 16 and 32 only; anything else falls back to plain PyTorch.
- One mask for all heads, no dropout, no double backward.
- Masked pairs are skipped one by one, so a mostly empty mask still costs a full scan. Flex can skip whole blocks.
- All math is fp32 without tensor cores, so SDPA and Flex gain more from fp16. With many queries and unstructured masks in fp16, they are faster.
- dK/dV always uses one thread per key. With few keys it fills only 28% of the GPU and takes 63% of the call, so adding lanes there is the clearest next step.
- The lane heuristic is tuned for the RTX 4090 Laptop.

## Layout

| Path | Contents |
|---|---|
| `masked_attention/csrc/kernels.cuh` | The three kernels |
| `masked_attention/csrc/launcher.cu` | Lane selection, template dispatch, launches |
| `masked_attention/attention.py` | Autograd function, build, PyTorch reference |
| `tests/` | Lanes, head dims, dtypes, mask layouts, padding, empty rows |
| `benchmarks/bench.py` | Synthetic benchmark |

## Credits

I (Raymond He) wrote the CUDA kernels. Atindrah Harishankar and I worked together on the benchmarks, baselines and profiling behind these results, and Atindrah ran the correctness checks against the float64 reference.
