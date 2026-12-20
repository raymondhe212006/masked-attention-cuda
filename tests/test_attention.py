"""Kernel output and gradients against the pure-torch reference (autograd, fp32 math).

CUDA tests are skipped without a GPU. They need nvcc, because the extension is compiled on first use.
"""

import pytest
import torch

from masked_attention import masked_attention, reference_attention

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
TOL = {torch.float32: 1e-3, torch.float16: 1e-2, torch.bfloat16: 5e-2}


def make_inputs(Q, K, Dh, dtype=torch.float32, device="cuda", B=2, H=4, seed=0):
    """q/k/v are (B, N, H, Dh) tensors transposed to (B, H, N, Dh), so they are not contiguous."""
    gen = torch.Generator().manual_seed(seed)
    rand = lambda n: torch.randn(B, n, H, Dh, generator=gen).to(device, dtype).transpose(1, 2)
    mask = (torch.rand(B, Q, K, generator=gen) < 0.3).to(device)
    return rand(Q), rand(K), rand(K), rand(Q), mask


def run(fn, q, k, v, dout, **kwargs):
    q, k, v = (t.detach().clone().requires_grad_() for t in (q, k, v))
    out = fn(q, k, v, **kwargs)
    out.backward(dout)
    return out.detach(), q.grad, k.grad, v.grad


def assert_matches_reference(q, k, v, dout, lanes=0, **kwargs):
    got = run(masked_attention, q, k, v, dout, lanes=lanes, **kwargs)
    want = run(reference_attention, *(t.float() for t in (q, k, v, dout)), **kwargs)
    for name, g, w in zip(("out", "dq", "dk", "dv"), got, want):
        assert g.dtype == q.dtype
        assert torch.isfinite(g).all(), name
        err = (g.float() - w).abs().max() / w.abs().max().clamp(min=1e-6)
        assert err < TOL[q.dtype], f"{name}: relative error {err:.2e}"


@cuda
@pytest.mark.parametrize("dtype", list(TOL), ids=str)
@pytest.mark.parametrize("Dh", [4, 8, 16, 32])
@pytest.mark.parametrize("lanes", [0, 1, 2, 4, 8, 16, 32])
def test_lanes_head_dims_dtypes(lanes, Dh, dtype):
    q, k, v, dout, mask = make_inputs(37, 301, Dh, dtype)
    assert_matches_reference(q, k, v, dout, lanes=lanes, mask=mask)


@cuda
@pytest.mark.parametrize("Q,K", [(1, 1), (5, 31), (128, 32), (129, 33), (700, 50), (50, 5000)])
def test_shapes(Q, K):
    q, k, v, dout, mask = make_inputs(Q, K, 4)
    assert_matches_reference(q, k, v, dout, mask=mask)


@cuda
def test_no_mask():
    q, k, v, dout, _ = make_inputs(40, 200, 4)
    assert_matches_reference(q, k, v, dout)


@cuda
def test_transposed_mask():
    q, k, v, dout, _ = make_inputs(300, 40, 4)
    mask = make_inputs(40, 300, 4)[-1].transpose(1, 2)
    assert not mask.is_contiguous()
    assert_matches_reference(q, k, v, dout, mask=mask)


@cuda
def test_expanded_mask():
    q, k, v, dout, mask = make_inputs(40, 200, 4)
    assert_matches_reference(q, k, v, dout, mask=mask[:1].expand(2, -1, -1))


@cuda
@pytest.mark.parametrize("lanes", [1, 32])
def test_padding_masks(lanes):
    q, k, v, dout, mask = make_inputs(40, 200, 4)
    q_mask = torch.arange(40, device="cuda").expand(2, -1) < 31
    kv_mask = torch.arange(200, device="cuda").expand(2, -1) < 150
    assert_matches_reference(q, k, v, dout, lanes=lanes, mask=mask, q_mask=q_mask, kv_mask=kv_mask)


@cuda
@pytest.mark.parametrize("lanes", [1, 32])
def test_fully_masked_rows_are_zero(lanes):
    q, k, v, dout, mask = make_inputs(40, 200, 4)
    mask[:, 3] = False
    out, dq, _, _ = run(masked_attention, q, k, v, dout, mask=mask, lanes=lanes)
    assert (out[:, :, 3] == 0).all() and (dq[:, :, 3] == 0).all()
    assert_matches_reference(q, k, v, dout, lanes=lanes, mask=mask)


@cuda
def test_large_scores_do_not_overflow():
    q, k, v, dout, mask = make_inputs(40, 200, 4)
    out, *grads = run(masked_attention, q * 100, k * 100, v, dout, mask=mask)
    assert all(torch.isfinite(t).all() for t in (out, *grads))


def test_reference_matches_sdpa():
    q, k, v, _, mask = make_inputs(20, 60, 8, device="cpu")
    mask[..., 0] = True
    want = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None])
    torch.testing.assert_close(reference_attention(q, k, v, mask=mask), want, rtol=1e-4, atol=1e-5)


def test_cpu_falls_back_to_reference():
    q, k, v, _, mask = make_inputs(20, 60, 8, device="cpu")
    assert torch.equal(masked_attention(q, k, v, mask=mask), reference_attention(q, k, v, mask=mask))


def test_rejects_bad_lanes():
    q, k, v, _, _ = make_inputs(4, 4, 8, device="cpu")
    with pytest.raises(ValueError, match="lanes"):
        masked_attention(q, k, v, lanes=3)
