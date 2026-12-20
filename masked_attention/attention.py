"""PyTorch interface to the CUDA masked-attention kernels in csrc/ (JIT-compiled on first use).

MASKED_ATTN_BUILD_DIR sets the build cache directory, MASKED_ATTN_VERBOSE=1 shows compiler output.
"""

import os
from pathlib import Path

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

SUPPORTED_HEAD_DIMS = (4, 8, 16, 32)
SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
SUPPORTED_LANES = (0, 1, 2, 4, 8, 16, 32)
_CSRC = Path(__file__).resolve().parent / "csrc"

_ext_module = None


def _ext():
    """Build (first call only) and return the compiled extension."""
    global _ext_module
    if _ext_module is None:
        from torch.utils.cpp_extension import load

        build_dir = Path(os.environ.get("MASKED_ATTN_BUILD_DIR", Path.home() / ".cache" / "masked_attention_cuda"))
        build_dir.mkdir(parents=True, exist_ok=True)
        _ext_module = load(
            name="masked_attention_ext",
            sources=[str(_CSRC / "binding.cpp"), str(_CSRC / "launcher.cu")],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            build_directory=str(build_dir),
            verbose=os.environ.get("MASKED_ATTN_VERBOSE", "0") == "1",
        )
    return _ext_module


def _normalize_mask(mask: Tensor | None, B: int, Q: int, K: int) -> Tensor | None:
    """(B, Q, K) / (B, 1, Q, K) / broadcastable bool mask -> (B, Q, K) *view* (strides preserved)."""
    if mask is None:
        return None
    if mask.dim() == 4:
        assert mask.shape[1] == 1, "per-head masks are not supported"
        mask = mask[:, 0]
    return mask.expand(B, Q, K)


def reference_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: Tensor | None = None,
    q_mask: Tensor | None = None,
    kv_mask: Tensor | None = None,
    scale: float | None = None,
) -> Tensor:
    """Pure torch version with the same semantics (also the fallback). Inputs are (B, H, N, Dh).

    Rows with no visible key give 0 (and zero gradient) rather than NaN.
    """
    B, _, Q, Dh = q.shape
    K = k.shape[-2]
    scale = Dh**-0.5 if scale is None else scale
    cd = torch.float64 if q.dtype == torch.float64 else torch.float32
    s = torch.matmul(q.to(cd), k.to(cd).transpose(-1, -2)) * scale

    vis = _normalize_mask(mask, B, Q, K)
    if q_mask is not None:
        qm = q_mask.unsqueeze(-1)
        vis = qm if vis is None else vis & qm
    if kv_mask is not None:
        km = kv_mask.unsqueeze(-2)
        vis = km if vis is None else vis & km
    if vis is None:
        return torch.matmul(torch.softmax(s, dim=-1), v.to(cd)).to(q.dtype)

    vis = vis.expand(B, Q, K).unsqueeze(1)
    empty = ~vis.any(-1, keepdim=True)
    s = s.masked_fill(~vis, float("-inf")).masked_fill(empty, 0.0)
    p = torch.softmax(s, dim=-1).masked_fill(empty, 0.0)
    return torch.matmul(p, v.to(cd)).to(q.dtype)


class _MaskedAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask, q_valid, kv_valid, scale, lanes):
        out, lse = _ext().attn_fwd(q, k, v, mask, q_valid, kv_valid, scale, lanes)
        ctx.save_for_backward(q, k, v, lse, mask, q_valid, kv_valid)
        ctx.scale, ctx.lanes = scale, lanes
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dout):
        q, k, v, lse, mask, q_valid, kv_valid = ctx.saved_tensors
        dq, dk, dv = _ext().attn_bwd(q, k, v, dout.contiguous(), lse, mask, q_valid, kv_valid, ctx.scale, ctx.lanes)
        return dq, dk, dv, None, None, None, None, None


@torch.compiler.disable
def masked_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: Tensor | None = None,
    q_mask: Tensor | None = None,
    kv_mask: Tensor | None = None,
    scale: float | None = None,
    lanes: int = 0,
) -> Tensor:
    """Masked multi-head attention.

    Args:
        q: (B, H, Q, Dh) queries, any strides.
        k, v: (B, H, K, Dh) keys / values, any strides, same dtype as q.
        mask: bool (B, Q, K) or (B, 1, Q, K); True = may attend. May be non-contiguous.
        q_mask: bool (B, Q); True = valid query. Invalid rows output 0.
        kv_mask: bool (B, K); True = valid key.
        scale: softmax scale, default Dh ** -0.5.
        lanes: threads per query in forward and dQ. 0 = automatic, otherwise a power of two up to 32.

    Returns:
        (B, H, Q, Dh) in q.dtype. Unsupported inputs (CPU, other head dims or dtypes) use `reference_attention`.
    """
    if lanes not in SUPPORTED_LANES:
        raise ValueError(f"lanes must be one of {SUPPORTED_LANES}, got {lanes}")
    if not q.dtype == k.dtype == v.dtype:
        raise ValueError("q, k and v must have the same dtype")
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    B, _, Q, Dh = q.shape
    K = k.shape[-2]
    if not (q.is_cuda and Dh in SUPPORTED_HEAD_DIMS and q.dtype in SUPPORTED_DTYPES and Q > 0 and K > 0):
        return reference_attention(q, k, v, mask, q_mask, kv_mask, scale)

    mask = _normalize_mask(mask, B, Q, K)
    q_valid = q_mask.contiguous() if q_mask is not None else None
    kv_valid = kv_mask.contiguous() if kv_mask is not None else None
    return _MaskedAttention.apply(q, k, v, mask, q_valid, kv_valid, scale, lanes)
