"""Forward + backward time and memory on synthetic data: this kernel vs PyTorch's memory-efficient SDPA.

Times both cross-attentions of a MaskFormer-style decoder layer, which share one mask:
  queries <- points   few rows, very long keys
  points <- queries   many rows, short keys, transposed (non-contiguous) mask

    python benchmarks/bench.py [--queries 1536] [--points 65536] [--head-dim 8] [--dtypes fp16,fp32]
"""

import argparse
import sys
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masked_attention import masked_attention  # noqa: E402

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def sdpa_efficient(q, k, v, mask):
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        return scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None])


def make_mask(B, Q, K, density):
    mask = torch.empty(B, Q, K, dtype=torch.bool, device="cuda")
    for b in range(B):
        for r in range(0, Q, 128):  # in chunks, so the random floats never take much memory
            mask[b, r : r + 128] = torch.rand(min(128, Q - r), K, device="cuda") < density
    mask[:, :, 0] = mask[:, 0, :] = True  # no empty rows in either direction (SDPA would give NaN)
    return mask


def measure(fn, mask, a, dtype):
    """Returns (ms per forward + backward, peak MiB above the inputs)."""
    B, Q, K = mask.shape
    make = lambda n: torch.randn(B, n, a.heads, a.head_dim, device="cuda", dtype=dtype).transpose(1, 2).requires_grad_()
    q, k, v = make(Q), make(K), make(K)
    dout = torch.randn(B, a.heads, Q, a.head_dim, device="cuda", dtype=dtype)

    def step():
        q.grad = k.grad = v.grad = None
        fn(q, k, v, mask).backward(dout)

    for _ in range(3):  # warm-up, including the first-call build
        step()
    q.grad = k.grad = v.grad = None
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(a.iters):
        step()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / a.iters, (torch.cuda.max_memory_allocated() - base) / 2**20


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--head-dim", type=int, default=8)
    ap.add_argument("--queries", type=int, default=1536)
    ap.add_argument("--points", type=int, default=65536)
    ap.add_argument("--density", type=float, default=0.25, help="fraction of the mask that is True")
    ap.add_argument("--dtypes", default="fp16,fp32")
    ap.add_argument("--iters", type=int, default=10)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("needs a CUDA GPU")

    print(f"{torch.cuda.get_device_name()}, torch {torch.__version__}, CUDA {torch.version.cuda}")
    print(f"B={a.batch} H={a.heads} Dh={a.head_dim} queries={a.queries} points={a.points} density={a.density}\n")
    print("| Call | dtype | SDPA ms | Kernel ms | Speedup | SDPA MiB | Kernel MiB |")
    print("|---|---|---|---|---|---|---|")
    mask = make_mask(a.batch, a.queries, a.points, a.density)
    for name, m in (("queries <- points", mask), ("points <- queries", mask.transpose(1, 2))):
        for dt in a.dtypes.split(","):
            (t0, m0), (t1, m1) = (measure(fn, m, a, DTYPES[dt]) for fn in (sdpa_efficient, masked_attention))
            print(f"| {name} | {dt} | {t0:.2f} | {t1:.2f} | {t0 / t1:.2f}x | {m0:.0f} | {m1:.0f} |", flush=True)


if __name__ == "__main__":
    main()
