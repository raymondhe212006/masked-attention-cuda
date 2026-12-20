// Host side: picks the template instantiation and launches the kernels in kernels.cuh.
// Inputs are validated in attention.py: q/k/v are CUDA (B, H, N, Dh) tensors of one dtype, Dh in {4, 8, 16, 32},
// and q_valid / kv_valid are contiguous.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <cmath>
#include <optional>
#include <type_traits>
#include <vector>

#include "kernels.cuh"

using at::Tensor;
using std::optional;
using std::vector;

// threads per block; override with -DKTHREADS=<n>. Must be a multiple of 32 and at most 1024.
#ifndef KTHREADS
#define KTHREADS 128
#endif
constexpr int kThreads = KTHREADS;

// Lanes (threads) per query for forward and dQ. With few queries, one thread per query leaves most of the GPU idle,
// so add lanes until the grid reaches kTargetBlocks, as long as each lane still has enough keys to work on.
static int pick_lanes(int Q, int K, int H, int B) {
  constexpr int kTargetBlocks = 304;
  constexpr int kMinKeysPerLane = 32;
  long long blocks = (long long)((Q + kThreads - 1) / kThreads) * H * B;
  int lanes = 1;
  while (lanes < 32 && blocks * lanes < kTargetBlocks && K / (lanes * 2) >= kMinKeysPerLane) {
    lanes *= 2;
  }
  return lanes;
}

static Strides strides(const Tensor& t) {
  return {t.stride(0), t.stride(1), t.stride(2), t.stride(3)};
}

static MaskStrides mask_strides(const optional<Tensor>& m) {
  if (!m.has_value()) return {0, 0, 0};
  return {m->stride(0), m->stride(1), m->stride(2)};
}

static const bool* bool_ptr(const optional<Tensor>& t) {
  return t.has_value() ? t->data_ptr<bool>() : nullptr;
}

static int blocks_for(int threads) { return (threads + kThreads - 1) / kThreads; }

template <typename T, int DH, int LANES>
vector<Tensor> forward(const Tensor& q, const Tensor& k, const Tensor& v, const optional<Tensor>& mask,
                       const optional<Tensor>& q_valid, const optional<Tensor>& kv_valid, float scale) {
  int B = q.size(0), H = q.size(1), Q = q.size(2), K = k.size(2);
  Tensor out = at::empty(q.sizes(), q.options());
  Tensor lse = at::empty({B, H, Q}, q.options().dtype(at::kFloat));

  dim3 grid(blocks_for(Q * LANES), H, B);
  attention_forward<T, DH, LANES><<<grid, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      q.data_ptr<T>(), k.data_ptr<T>(), v.data_ptr<T>(), bool_ptr(mask), bool_ptr(q_valid), bool_ptr(kv_valid),
      strides(q), strides(k), strides(v), mask_strides(mask), Q, K, H, scale, out.data_ptr<T>(), lse.data_ptr<float>());
  return {out, lse};
}

template <typename T, int DH, int LANES>
vector<Tensor> backward(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& dout, const Tensor& lse,
                        const optional<Tensor>& mask, const optional<Tensor>& q_valid, const optional<Tensor>& kv_valid,
                        float scale) {
  int B = q.size(0), H = q.size(1), Q = q.size(2), K = k.size(2);
  Tensor dq = at::empty(q.sizes(), q.options());
  Tensor dk = at::empty(k.sizes(), k.options());
  Tensor dv = at::empty(v.sizes(), v.options());
  Tensor delta = at::empty({B, H, Q}, q.options().dtype(at::kFloat));  // written by dQ, read by dK/dV

  dim3 grid_q(blocks_for(Q * LANES), H, B);
  attention_backward_dq<T, DH, LANES><<<grid_q, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      q.data_ptr<T>(), k.data_ptr<T>(), v.data_ptr<T>(), dout.data_ptr<T>(), delta.data_ptr<float>(),
      lse.data_ptr<float>(), bool_ptr(mask), bool_ptr(q_valid), bool_ptr(kv_valid), strides(q), strides(k), strides(v),
      strides(dout), mask_strides(mask), Q, K, H, scale, dq.data_ptr<T>());

  // one thread per key
  dim3 grid_kv(blocks_for(K), H, B);
  attention_backward_dkv<T, DH><<<grid_kv, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      q.data_ptr<T>(), k.data_ptr<T>(), v.data_ptr<T>(), dout.data_ptr<T>(), delta.data_ptr<float>(),
      lse.data_ptr<float>(), bool_ptr(mask), bool_ptr(q_valid), bool_ptr(kv_valid), strides(q), strides(k), strides(v),
      strides(dout), mask_strides(mask), Q, K, H, scale, dk.data_ptr<T>(), dv.data_ptr<T>());
  return {dq, dk, dv};
}

// Runtime (dtype, head dim, lanes) -> template arguments. `fn` is called as fn(T{}, integral_constant DH, integral_constant LANES).
template <int N>
using Int = std::integral_constant<int, N>;

template <typename T, typename DH, typename F>
vector<Tensor> dispatch_lanes(int lanes, F fn) {
  switch (lanes) {
    case 1: return fn(T{}, DH{}, Int<1>{});
    case 2: return fn(T{}, DH{}, Int<2>{});
    case 4: return fn(T{}, DH{}, Int<4>{});
    case 8: return fn(T{}, DH{}, Int<8>{});
    case 16: return fn(T{}, DH{}, Int<16>{});
    case 32: return fn(T{}, DH{}, Int<32>{});
  }
  TORCH_CHECK(false, "unsupported lanes: ", lanes);
}

template <typename T, typename F>
vector<Tensor> dispatch_head_dim(int head_dim, int lanes, F fn) {
  switch (head_dim) {
    case 4: return dispatch_lanes<T, Int<4>>(lanes, fn);
    case 8: return dispatch_lanes<T, Int<8>>(lanes, fn);
    case 16: return dispatch_lanes<T, Int<16>>(lanes, fn);
    case 32: return dispatch_lanes<T, Int<32>>(lanes, fn);
  }
  TORCH_CHECK(false, "unsupported head dim: ", head_dim);
}

template <typename F>
vector<Tensor> dispatch(const Tensor& q, const Tensor& k, int64_t lanes, F fn) {
  int n = lanes > 0 ? static_cast<int>(lanes) : pick_lanes(q.size(2), k.size(2), q.size(1), q.size(0));
  switch (q.scalar_type()) {
    case at::kFloat: return dispatch_head_dim<float>(q.size(3), n, fn);
    case at::kHalf: return dispatch_head_dim<at::Half>(q.size(3), n, fn);
    case at::kBFloat16: return dispatch_head_dim<at::BFloat16>(q.size(3), n, fn);
    default: TORCH_CHECK(false, "unsupported dtype: ", q.scalar_type());
  }
}

// Returns {out (q.dtype), lse (B, H, Q) float32 in the log2 domain}.
vector<Tensor> attn_fwd(Tensor q, Tensor k, Tensor v, optional<Tensor> mask, optional<Tensor> q_valid,
                        optional<Tensor> kv_valid, double scale, int64_t lanes) {
  c10::cuda::CUDAGuard guard(q.device());
  return dispatch(q, k, lanes, [&](auto t, auto dh, auto l) {
    return forward<decltype(t), decltype(dh)::value, decltype(l)::value>(q, k, v, mask, q_valid, kv_valid, scale);
  });
}

// Returns {dq, dk, dv}.
vector<Tensor> attn_bwd(Tensor q, Tensor k, Tensor v, Tensor dout, Tensor lse, optional<Tensor> mask,
                        optional<Tensor> q_valid, optional<Tensor> kv_valid, double scale, int64_t lanes) {
  c10::cuda::CUDAGuard guard(q.device());
  return dispatch(q, k, lanes, [&](auto t, auto dh, auto l) {
    return backward<decltype(t), decltype(dh)::value, decltype(l)::value>(q, k, v, dout, lse, mask, q_valid, kv_valid, scale);
  });
}
