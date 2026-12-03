// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include <gsl/span>

#include "kernels/op_kernel.h"

#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"
#undef ORT_API_MANUAL_INIT

struct TelumBackendConfig {
  std::string backend_kind = "zdnn";
};

struct TelumQuantizedMatMulRequest {
  gsl::span<const float> input_a;
  gsl::span<const float> input_b;
  gsl::span<const int8_t> input_a_quant;
  gsl::span<const int8_t> input_b_quant;
  gsl::span<const float> scale_a;
  gsl::span<const float> scale_b;
  gsl::span<float> output;
  gsl::span<const int64_t> a_shape;
  gsl::span<const int64_t> b_shape;
  gsl::span<const int64_t> output_shape;
  bool is_input_a_quantized{false};
  bool is_input_b_quantized{true};
  int8_t clip_min{-127};
  int8_t clip_max{127};
};

struct TelumAttentionRequest {
  gsl::span<const float> q;
  gsl::span<const float> k;
  gsl::span<const float> v;
  gsl::span<const float> mask;
  gsl::span<float> output;
  int64_t batch_size{1};
  int64_t num_heads{1};
  int64_t num_heads_kv{1};
  int64_t seq_len_q{1};
  int64_t seq_len_kv{1};
  int64_t head_dim{64};
  float scale{1.0f};
  bool has_mask{false};
};

struct TelumConv2DRequest {
  gsl::span<const float> input;
  gsl::span<const float> kernel;
  gsl::span<const float> bias;
  gsl::span<float> output;
  gsl::span<const int64_t> input_shape;  // NHWC
  gsl::span<const int64_t> kernel_shape; // HWCK
  gsl::span<const int64_t> output_shape; // NHWC
  uint32_t stride_h{1};
  uint32_t stride_w{1};
  bool same_padding{false};
  bool act_relu{false};
  bool has_bias{false};
};

struct TelumPool2DRequest {
  bool is_max_pool{true};
  gsl::span<const float> input;
  gsl::span<float> output;
  gsl::span<const int64_t> input_shape;  // NHWC
  gsl::span<const int64_t> output_shape; // NHWC
  uint32_t kernel_h{1};
  uint32_t kernel_w{1};
  uint32_t stride_h{1};
  uint32_t stride_w{1};
  bool same_padding{false};
};

struct TelumMatMulRequest {
  gsl::span<const float> input_a;
  gsl::span<const float> input_b;
  gsl::span<float> output;
  gsl::span<const int64_t> a_shape;
  gsl::span<const int64_t> b_shape;
  gsl::span<const int64_t> output_shape;
};

struct TelumBinaryRequest {
  telum::OpKind op_kind{telum::OpKind::kUnknown};
  gsl::span<const float> input_a;
  gsl::span<const float> input_b;
  gsl::span<float> output;
};

struct TelumUnaryRequest {
  telum::OpKind op_kind{telum::OpKind::kUnknown};
  gsl::span<const float> input;
  gsl::span<float> output;
};

struct TelumSoftmaxRequest {
  gsl::span<const float> input;
  gsl::span<float> output;
  gsl::span<const int64_t> input_shape;
  int64_t axis{-1};
};

struct TelumLayerNormRequest {
  gsl::span<const float> input;
  gsl::span<const float> scale;
  gsl::span<const float> bias;
  gsl::span<float> output;
  gsl::span<const int64_t> input_shape;
  gsl::span<const int64_t> scale_shape;
  gsl::span<const int64_t> bias_shape;
  bool has_bias{false};
  int64_t axis{-1};
  float epsilon{1e-5f};
};

struct TelumGemmRequest {
  gsl::span<const float> input_a;
  gsl::span<const float> input_b;
  gsl::span<const float> input_c;
  gsl::span<float> output;
  gsl::span<const int64_t> a_shape;
  gsl::span<const int64_t> b_shape;
  gsl::span<const int64_t> c_shape;
  gsl::span<const int64_t> output_shape;
  bool has_c{false};
  bool trans_a{false};
  bool trans_b{false};
  float alpha{1.0f};
  float beta{1.0f};
};

// Optional fast-path function pointer for Mul. Allows the EP to avoid per-call virtual dispatch and
// redundant span size checks when shapes are already validated.
struct TelumMulTrustedFn {
  using Fn = OrtStatus* (*)(void* ctx,
                            const float* input0,
                            const float* input1,
                            float* output,
                            size_t num_elems) noexcept;

  Fn fn{};
  void* ctx{};

  constexpr explicit operator bool() const noexcept { return fn != nullptr; }
};

class TelumBackend {
 public:
  virtual ~TelumBackend() = default;

  virtual std::string BackendKind() const = 0;
  virtual bool IsRuntimeReady() const noexcept = 0;
  virtual std::string RuntimeStatusMessage() const = 0;
  virtual uint32_t MaxDimIdxSize() const noexcept = 0;

  virtual bool HasParmBlkFormat0() const noexcept { return false; }
  virtual bool HasParmBlkFormat1() const noexcept { return false; }

  virtual bool SupportsMul() const noexcept = 0;
  virtual bool SupportsOp(telum::OpKind op_kind) const noexcept = 0;

  virtual OrtStatus* Mul(gsl::span<const float> input0,
                         gsl::span<const float> input1,
                         gsl::span<float> output) noexcept = 0;

  virtual OrtStatus* Binary(const TelumBinaryRequest& request) noexcept = 0;
  virtual OrtStatus* Unary(const TelumUnaryRequest& request) noexcept = 0;
  virtual OrtStatus* Softmax(const TelumSoftmaxRequest& request) noexcept = 0;
  virtual OrtStatus* LayerNormalization(const TelumLayerNormRequest& request) noexcept = 0;
  virtual OrtStatus* MatMul(const TelumMatMulRequest& request) noexcept = 0;
  virtual OrtStatus* Gemm(const TelumGemmRequest& request) noexcept = 0;

  virtual OrtStatus* QuantizedMatMul(const TelumQuantizedMatMulRequest& /*request*/) noexcept {
    return nullptr;
  }
  virtual OrtStatus* Attention(const TelumAttentionRequest& /*request*/) noexcept {
    return nullptr;
  }
  virtual OrtStatus* Conv2D(const TelumConv2DRequest& /*request*/) noexcept {
    return nullptr;
  }
  virtual OrtStatus* Pool2D(const TelumPool2DRequest& /*request*/) noexcept {
    return nullptr;
  }

  // Return a "trusted" Mul implementation that assumes inputs/outputs are already validated.
  // This is intended for perf-only fast paths in the plugin EP scaffold.
  virtual TelumMulTrustedFn GetMulTrustedFn() noexcept { return {}; }
};

using TelumBackendFactoryFn = std::unique_ptr<TelumBackend> (*)(const OrtApi& api,
                                                                const TelumBackendConfig& config);

void RegisterTelumBackendFactory(TelumBackendFactoryFn factory_fn);
std::unique_ptr<TelumBackend> CreateTelumBackend(const OrtApi& api, const TelumBackendConfig& config);
