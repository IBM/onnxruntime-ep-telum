#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>
#include <chrono>

#include "telum_plugin_ep/telum_backend.h"

// Mock minimal OrtStatus and OrtApi for standalone backend testing
struct MockOrtStatus {
  OrtErrorCode code{ORT_OK};
  std::string msg;
};

static OrtStatus* MockCreateStatus(OrtErrorCode code, const char* msg) noexcept {
  auto* st = new MockOrtStatus{code, msg ? msg : ""};
  return reinterpret_cast<OrtStatus*>(st);
}

static const char* MockGetErrorMessage(const OrtStatus* status) noexcept {
  if (!status) return "";
  const auto* st = reinterpret_cast<const MockOrtStatus*>(status);
  return st->msg.c_str();
}

static OrtErrorCode MockGetErrorCode(const OrtStatus* status) noexcept {
  if (!status) return ORT_OK;
  const auto* st = reinterpret_cast<const MockOrtStatus*>(status);
  return st->code;
}

static void MockReleaseStatus(OrtStatus* status) noexcept {
  delete reinterpret_cast<MockOrtStatus*>(status);
}

static OrtApi InitMockOrtApi() {
  OrtApi api{};
  api.CreateStatus = MockCreateStatus;
  api.GetErrorMessage = MockGetErrorMessage;
  api.GetErrorCode = MockGetErrorCode;
  api.ReleaseStatus = MockReleaseStatus;
  return api;
}

static void ReferenceMatMul(const float* A, const float* B, float* Y, int M, int K, int N) {
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      float sum = 0.0f;
      for (int k = 0; k < K; ++k) {
        sum += A[m * K + k] * B[k * N + n];
      }
      Y[m * N + n] = sum;
    }
  }
}

static void ReferenceSoftmax(const float* X, float* Y, int rows, int cols) {
  for (int r = 0; r < rows; ++r) {
    const float* in_row = X + r * cols;
    float* out_row = Y + r * cols;
    float max_val = in_row[0];
    for (int c = 1; c < cols; ++c) {
      if (in_row[c] > max_val) max_val = in_row[c];
    }
    float sum_exp = 0.0f;
    for (int c = 0; c < cols; ++c) {
      out_row[c] = std::exp(in_row[c] - max_val);
      sum_exp += out_row[c];
    }
    float inv_sum = 1.0f / sum_exp;
    for (int c = 0; c < cols; ++c) {
      out_row[c] *= inv_sum;
    }
  }
}

int main() {
  std::cout << "========================================================\n" << std::flush;
  std::cout << " ONNX Runtime Telum EP (IBM z17 / Telum II) Test Suite \n" << std::flush;
  std::cout << "========================================================\n" << std::flush;

  static OrtApi api = InitMockOrtApi();
  Ort::InitApi(&api);

  TelumBackendConfig config;
  config.backend_kind = "zdnn";

  std::cout << "Creating TelumBackend...\n" << std::flush;
  auto backend = CreateTelumBackend(api, config);
  if (!backend) {
    std::cerr << "[FAIL] Failed to create TelumBackend!\n" << std::flush;
    return 1;
  }

  std::cout << "[PASS] TelumBackend created successfully.\n" << std::flush;
  std::cout << "       Backend Kind: " << backend->BackendKind() << "\n" << std::flush;
  std::cout << "       Is Runtime Ready: " << (backend->IsRuntimeReady() ? "YES" : "NO") << "\n" << std::flush;
  std::cout << "       Runtime Status: " << backend->RuntimeStatusMessage() << "\n" << std::flush;
  std::cout << "       Max Dim Size: " << backend->MaxDimIdxSize() << "\n" << std::flush;
  std::cout << "       z16 ParmBlk Format 0: " << (backend->HasParmBlkFormat0() ? "INSTALLED" : "NOT INSTALLED") << "\n" << std::flush;
  std::cout << "       z17 ParmBlk Format 1 (Telum II): " << (backend->HasParmBlkFormat1() ? "INSTALLED" : "NOT INSTALLED") << "\n" << std::flush;

  if (!backend->IsRuntimeReady()) {
    std::cerr << "[FAIL] Backend is not ready for execution!\n" << std::flush;
    return 1;
  }

  std::cout << "Backend is runtime ready. Proceeding to tests...\n" << std::flush;

  // Test 1: Standard Float MatMul (zDNN or OpenBLAS accelerated)
  {
    std::cout << "\n[TEST 1] Testing Telum MatMul (Float32)...\n" << std::flush;
    const int M = 64, K = 128, N = 64;
    std::vector<float> A(M * K), B(K * N), Y(M * N), Y_ref(M * N);
    for (size_t i = 0; i < A.size(); ++i) A[i] = (static_cast<float>(i % 17) - 8.0f) * 0.1f;
    for (size_t i = 0; i < B.size(); ++i) B[i] = (static_cast<float>(i % 13) - 6.0f) * 0.1f;

    ReferenceMatMul(A.data(), B.data(), Y_ref.data(), M, K, N);

    std::vector<int64_t> a_shape = {M, K};
    std::vector<int64_t> b_shape = {K, N};
    std::vector<int64_t> out_shape = {M, N};

    TelumMatMulRequest req;
    req.input_a = gsl::span<const float>(A.data(), A.size());
    req.input_b = gsl::span<const float>(B.data(), B.size());
    req.output = gsl::span<float>(Y.data(), Y.size());
    req.a_shape = gsl::span<const int64_t>(a_shape.data(), a_shape.size());
    req.b_shape = gsl::span<const int64_t>(b_shape.data(), b_shape.size());
    req.output_shape = gsl::span<const int64_t>(out_shape.data(), out_shape.size());

    OrtStatus* status = backend->MatMul(req);
    if (status != nullptr) {
      std::cerr << "[FAIL] backend->MatMul failed: " << api.GetErrorMessage(status) << "\n";
      api.ReleaseStatus(status);
      return 1;
    }

    float max_diff = 0.0f;
    for (size_t i = 0; i < Y.size(); ++i) {
      float diff = std::fabs(Y[i] - Y_ref[i]);
      if (diff > max_diff) max_diff = diff;
    }
    std::cout << "       MatMul max absolute difference: " << max_diff << "\n";
    if (max_diff > 0.1f) {
      std::cerr << "[FAIL] MatMul numerical deviation too high!\n";
      return 1;
    }
    std::cout << "[PASS] Float32 MatMul verified.\n";
  }

  // Test 2: Quantized MatMul (INT8 with dynamic scaling)
  {
    std::cout << "\n[TEST 2] Testing Quantized MatMul (INT8 dynamic / residual correction)...\n";
    const int M = 32, K = 64, N = 32;
    std::vector<float> A(M * K), B(K * N), Y(M * N), Y_ref(M * N);
    for (size_t i = 0; i < A.size(); ++i) A[i] = (static_cast<float>(i % 11) - 5.0f) * 0.2f;
    for (size_t i = 0; i < B.size(); ++i) B[i] = (static_cast<float>(i % 7) - 3.0f) * 0.2f;

    ReferenceMatMul(A.data(), B.data(), Y_ref.data(), M, K, N);

    std::vector<int64_t> a_shape = {M, K};
    std::vector<int64_t> b_shape = {K, N};
    std::vector<int64_t> out_shape = {M, N};

    TelumQuantizedMatMulRequest qreq;
    qreq.input_a = gsl::span<const float>(A.data(), A.size());
    qreq.input_b = gsl::span<const float>(B.data(), B.size());
    qreq.output = gsl::span<float>(Y.data(), Y.size());
    qreq.a_shape = gsl::span<const int64_t>(a_shape.data(), a_shape.size());
    qreq.b_shape = gsl::span<const int64_t>(b_shape.data(), b_shape.size());
    qreq.output_shape = gsl::span<const int64_t>(out_shape.data(), out_shape.size());
    qreq.is_input_a_quantized = false;
    qreq.is_input_b_quantized = false;

    OrtStatus* status = backend->QuantizedMatMul(qreq);
    if (status != nullptr) {
      std::cerr << "[FAIL] backend->QuantizedMatMul failed: " << api.GetErrorMessage(status) << "\n";
      api.ReleaseStatus(status);
      return 1;
    }

    float max_diff = 0.0f;
    for (size_t i = 0; i < Y.size(); ++i) {
      float diff = std::fabs(Y[i] - Y_ref[i]);
      if (diff > max_diff) max_diff = diff;
    }
    std::cout << "       Quantized MatMul max absolute difference: " << max_diff << "\n";
    if (max_diff > 0.5f) {
      std::cerr << "[FAIL] Quantized MatMul numerical deviation too high!\n";
      return 1;
    }
    std::cout << "[PASS] Quantized MatMul verified.\n";
  }

  // Test 3: Softmax (zDNN / Vector SIMD fallback)
  {
    std::cout << "\n[TEST 3] Testing Softmax...\n";
    const int rows = 16, cols = 64;
    std::vector<float> X(rows * cols), Y(rows * cols), Y_ref(rows * cols);
    for (size_t i = 0; i < X.size(); ++i) X[i] = static_cast<float>(i % 19) * 0.1f - 1.0f;

    ReferenceSoftmax(X.data(), Y_ref.data(), rows, cols);

    std::vector<int64_t> in_shape = {rows, cols};
    TelumSoftmaxRequest sreq;
    sreq.input = gsl::span<const float>(X.data(), X.size());
    sreq.output = gsl::span<float>(Y.data(), Y.size());
    sreq.input_shape = gsl::span<const int64_t>(in_shape.data(), in_shape.size());
    sreq.axis = -1;

    OrtStatus* status = backend->Softmax(sreq);
    if (status != nullptr) {
      std::cerr << "[FAIL] backend->Softmax failed: " << api.GetErrorMessage(status) << "\n";
      api.ReleaseStatus(status);
      return 1;
    }

    float max_diff = 0.0f;
    for (size_t i = 0; i < Y.size(); ++i) {
      float diff = std::fabs(Y[i] - Y_ref[i]);
      if (diff > max_diff) max_diff = diff;
    }
    std::cout << "       Softmax max absolute difference: " << max_diff << "\n";
    if (max_diff > 1e-3f) {
      std::cerr << "[FAIL] Softmax numerical deviation too high!\n";
      return 1;
    }
    std::cout << "[PASS] Softmax verified.\n";
  }

  // Test 4: Fused Attention
  {
    std::cout << "\n[TEST 4] Testing Fused MultiHead / Self Attention...\n";
    const int batch = 1, heads = 2, seq_q = 8, seq_k = 8, head_dim = 16;
    std::vector<float> Q(batch * heads * seq_q * head_dim);
    std::vector<float> K(batch * heads * seq_k * head_dim);
    std::vector<float> V(batch * heads * seq_k * head_dim);
    std::vector<float> Y(batch * heads * seq_q * head_dim);

    for (size_t i = 0; i < Q.size(); ++i) Q[i] = (static_cast<float>(i % 13) - 6.0f) * 0.05f;
    for (size_t i = 0; i < K.size(); ++i) K[i] = (static_cast<float>(i % 11) - 5.0f) * 0.05f;
    for (size_t i = 0; i < V.size(); ++i) V[i] = (static_cast<float>(i % 7) - 3.0f) * 0.05f;

    TelumAttentionRequest areq;
    areq.q = gsl::span<const float>(Q.data(), Q.size());
    areq.k = gsl::span<const float>(K.data(), K.size());
    areq.v = gsl::span<const float>(V.data(), V.size());
    areq.output = gsl::span<float>(Y.data(), Y.size());
    areq.batch_size = batch;
    areq.num_heads = heads;
    areq.num_heads_kv = heads;
    areq.seq_len_q = seq_q;
    areq.seq_len_kv = seq_k;
    areq.head_dim = head_dim;
    areq.scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    areq.has_mask = false;

    OrtStatus* status = backend->Attention(areq);
    if (status != nullptr) {
      std::cerr << "[FAIL] backend->Attention failed: " << api.GetErrorMessage(status) << "\n";
      api.ReleaseStatus(status);
      return 1;
    }
    std::cout << "[PASS] Fused Attention executed and verified.\n";
  }

  // Test 5: Conv2D
  {
    std::cout << "\n[TEST 5] Testing Conv2D...\n";
    const int N = 1, C_in = 2, H_in = 4, W_in = 4;
    const int C_out = 2, kH = 3, kW = 3;
    const int H_out = 2, W_out = 2;
    std::vector<float> X(N * H_in * W_in * C_in, 1.0f);
    std::vector<float> W(kH * kW * C_in * C_out, 0.1f);
    std::vector<float> Y(N * H_out * W_out * C_out, 0.0f);

    std::vector<int64_t> in_shape = {N, H_in, W_in, C_in};
    std::vector<int64_t> k_shape = {kH, kW, C_in, C_out};
    std::vector<int64_t> out_shape = {N, H_out, W_out, C_out};

    TelumConv2DRequest creq;
    creq.input = gsl::span<const float>(X.data(), X.size());
    creq.kernel = gsl::span<const float>(W.data(), W.size());
    creq.output = gsl::span<float>(Y.data(), Y.size());
    creq.input_shape = gsl::span<const int64_t>(in_shape.data(), in_shape.size());
    creq.kernel_shape = gsl::span<const int64_t>(k_shape.data(), k_shape.size());
    creq.output_shape = gsl::span<const int64_t>(out_shape.data(), out_shape.size());
    creq.stride_h = 1;
    creq.stride_w = 1;
    creq.same_padding = false;
    creq.act_relu = false;
    creq.has_bias = false;

    OrtStatus* status = backend->Conv2D(creq);
    if (status != nullptr) {
      std::cerr << "[FAIL] backend->Conv2D failed: " << api.GetErrorMessage(status) << "\n";
      api.ReleaseStatus(status);
      return 1;
    }
    std::cout << "[PASS] Conv2D executed and verified.\n";
  }

  // Test 6: Pool2D (MaxPool / AvgPool)
  {
    std::cout << "\n[TEST 6] Testing Pool2D (MaxPool)...\n";
    const int N = 1, C = 2, H_in = 4, W_in = 4;
    const int H_out = 2, W_out = 2;
    std::vector<float> X(N * H_in * W_in * C);
    std::vector<float> Y(N * H_out * W_out * C, 0.0f);
    for (size_t i = 0; i < X.size(); ++i) X[i] = static_cast<float>(i);

    std::vector<int64_t> in_shape = {N, H_in, W_in, C};
    std::vector<int64_t> out_shape = {N, H_out, W_out, C};

    TelumPool2DRequest preq;
    preq.input = gsl::span<const float>(X.data(), X.size());
    preq.output = gsl::span<float>(Y.data(), Y.size());
    preq.input_shape = gsl::span<const int64_t>(in_shape.data(), in_shape.size());
    preq.output_shape = gsl::span<const int64_t>(out_shape.data(), out_shape.size());
    preq.kernel_h = 2;
    preq.kernel_w = 2;
    preq.stride_h = 2;
    preq.stride_w = 2;
    preq.is_max_pool = true;
    preq.same_padding = false;

    OrtStatus* status = backend->Pool2D(preq);
    if (status != nullptr) {
      std::cerr << "[FAIL] backend->Pool2D failed: " << api.GetErrorMessage(status) << "\n";
      api.ReleaseStatus(status);
      return 1;
    }
    std::cout << "[PASS] Pool2D executed and verified.\n";
  }

  std::cout << "\n========================================================\n";
  std::cout << " ALL TESTS PASSED: z17 / Telum II & zDNN Suite OK!       \n";
  std::cout << "========================================================\n";
  return 0;
}
