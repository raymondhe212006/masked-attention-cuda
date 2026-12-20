// Python bindings for launcher.cu
#include <torch/extension.h>
#include <optional>
#include <vector>

std::vector<at::Tensor> attn_fwd(
    at::Tensor q, at::Tensor k, at::Tensor v,
    std::optional<at::Tensor> mask, std::optional<at::Tensor> q_valid, std::optional<at::Tensor> kv_valid,
    double scale, int64_t lanes);

std::vector<at::Tensor> attn_bwd(
    at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor dout, at::Tensor lse,
    std::optional<at::Tensor> mask, std::optional<at::Tensor> q_valid, std::optional<at::Tensor> kv_valid,
    double scale, int64_t lanes);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("attn_fwd", &attn_fwd, "masked attention forward");
  m.def("attn_bwd", &attn_bwd, "masked attention backward");
}
