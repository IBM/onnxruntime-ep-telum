# ONNX Runtime Telum Plugin Execution Provider (zDNN / z17 / Telum II)

---

## Background

The **ONNX Runtime Telum Plugin Execution Provider** is a standalone, high-performance Execution Provider (EP) that offloads neural network operations to IBM's on-chip **NNPA (Neural Network Processing Assist)** accelerator via the **IBM zDNN (Z Deep Neural Network)** library, supplemented by **OpenBLAS (CBLAS)** acceleration and native **s390x Vector Facility (SIMD)** vectorization.

This repository builds `libtelum_plugin_ep.so`, a dynamically loadable plugin EP that registers with standard ONNX Runtime distributions via `Ort::Env::RegisterExecutionProviderLibrary` without requiring an ONNX Runtime rebuild.

---

## Software & Hardware Support Matrix

| Hardware Level | Microarchitecture | Parameter Block Format | Status | Tested & Verified Platforms |
| :--- | :--- | :--- | :--- | :--- |
| **IBM z17 / LinuxONE 5** | Telum II | `NNPA_PARMBLKFORMAT_1` | **Supported (Full)** | Ubuntu 24.04 LTS / RHEL 9.6, IBM z17 (Machine 9175), `vxp2` + `nnpa` |
| **IBM z16 / LinuxONE 4** | Telum I | `NNPA_PARMBLKFORMAT_0` | **Supported** | RHEL 9.x / Ubuntu 22.04+, IBM z16 (Machine 3931 / 3932) |
| **Generic s390x / x86_64** | CPU Reference | None (OpenBLAS/Vector) | **Fallback** | Linux s390x / Linux x86_64 CPU Fallback |

---

## Supported Data Types

| Data Type | Notation | Support Level | Hardware Offload Path |
| :--- | :--- | :--- | :--- |
| **FP32** | `float` | Native / Full | zDNN DLFLOAT16 / FP32 + OpenBLAS + s390x SIMD |
| **FP16** | `float16` | Native | zDNN DLFLOAT16 HW Acceleration |
| **BFLOAT16** | `bfloat16` | Native | zDNN BFLOAT16 HW Acceleration |
| **INT8 / Q8_0** | `int8_t` | Native Quantized | zDNN Dual-Stack INT8 Quantized MatMul (~15-bit precision) |
| **INT32 / INT64** | `int32_t`, `int64_t` | Control / Shape | CPU Kernel / s390x Vector Facility |

> **Quantized MatMul Precision Note:** Similar to [`llama.cpp/ggml-zdnn`](llama.cpp/ggml/src/ggml-zdnn/mmq.cpp), `QuantizedMatMul` and `QLinearMatMul` dynamically quantize activation inputs into dual-stack INT8 matrices (main + residual error decomposition, scaled by $1/254$). This delivers ~15-bit precision while maximizing hardware throughput on IBM Telum II (`NNPA_PARMBLKFORMAT_1`).

---

## Operator Support & Acceleration Mapping

### 1. Neural Network Processing Assist (NNPA / zDNN) Offloaded Operators

| ONNX Operator | zDNN API Offload | Optimization & Features |
| :--- | :--- | :--- |
| **`MatMul`** | `zdnn_matmul_op` / `zdnn_matmul_bcast_op` | 2D / 3DS / broadcast tensor hardware offload |
| **`MatMulInteger` / `QLinearMatMul`** | `zdnn_quantized_matmul_op` | Dual-stack INT8 dynamic quantization + residual error correction |
| **`Gemm`** | `zdnn_matmul_op` + OpenBLAS | Fused alpha/beta and bias addition |
| **`Attention` / `MultiHeadAttention`** | Fused zDNN Pipeline | Fused $Q \times K^T \to \text{Softmax} \to \times V$ computation |
| **`Conv` (Conv2D)** | `zdnn_conv2d` | NHWC hardware tensor layout conversion |
| **`MaxPool` / `AveragePool`** | `zdnn_maxpool2d` / `zdnn_avgpool2d` | 2D spatial pooling offloaded to NNPA |
| **`Softmax`** | `zdnn_softmax` | Axis-last hardware softmax with SIMD fallback |
| **`LayerNormalization`** | `zdnn_layernorm` / `zdnn_moments` | Fused mean, variance, scale, and bias normalization |
| **`Add`, `Sub`, `Mul`, `Div`, `Min`, `Max`** | `zdnn_add`, `zdnn_sub`, `zdnn_mul`, etc. | Element-wise hardware broadcast operations |
| **`Relu`, `Gelu`, `Tanh`, `Sigmoid`** | `zdnn_relu`, `zdnn_gelu`, `zdnn_tanh`, etc. | Fused activation kernels |
| **`Exp`, `Log`, `Sqrt`** | `zdnn_exp`, `zdnn_log`, `zdnn_sqrt` | Vectorized math transcendental functions |

### 2. OpenBLAS & s390x Vector Facility (SIMD) Acceleration

- **OpenBLAS Accelerated GEMM**: Automatic fallback to `cblas_sgemm` for unaligned shapes or CPU fallback paths.
- **s390x Vector SIMD Flags**: Compiled with `-mzvector -march=z16` targeting Vector Enhancements Facility 1 & 2 (`vxp2`).
- **Graph Partitioning**: Static-shape-first subgraph partitioning with automated fallback diagnostic logging.

---

## CMake Configuration Options

| CMake Option | Default Value | Description |
| :--- | :--- | :--- |
| `TELUM_EP_ENABLE_ZDNN` | `ON` | Enable runtime dynamic loading of IBM zDNN (`libzdnn.so`) |
| `TELUM_EP_ENABLE_OPENBLAS` | `ON` | Enable OpenBLAS hardware acceleration for dense GEMM |
| `TELUM_EP_ENABLE_S390X_SIMD` | `ON` | Enable `-mzvector -march=z16` compilation on s390x |
| `ONNXRUNTIME_INCLUDE_DIR` | `""` | Path to ONNX Runtime public C/C++ headers (auto-downloaded if empty) |
| `GSL_INCLUDE_DIR` | `""` | Path to Microsoft.GSL header directory (auto-fetched if empty) |

---

## Environment Variables & Runtime Options

| Variable / Option Key | Default | Description |
| :--- | :--- | :--- |
| `ZDNN_LIB_PATH` | `""` | Explicit path to `libzdnn.so` (overrides default search paths) |
| `ZDNN_LIB_DIR` | `""` | Directory containing `libzdnn.so` (e.g., `/usr/local/lib`) |
| `OPENBLAS_NUM_THREADS` | System | Number of threads for OpenBLAS multi-threaded execution |
| `ep.TelumPluginExecutionProvider.backend` | `zdnn` | Execution backend (`zdnn`) |
| `ep.TelumPluginExecutionProvider.strict_mode` | `0` | If `1`, fail execution if any operator cannot be offloaded to NNPA |
| `ep.TelumPluginExecutionProvider.log_fallbacks` | `0` | Log detailed reasons when an operator falls back to CPU |
| `ep.TelumPluginExecutionProvider.log_partition_summary` | `0` | Print graph partitioning and subgraph assignment summary |
| `ep.TelumPluginExecutionProvider.enable_fusion` | `1` | Enable kernel fusion passes for Attention, MatMul+Bias, and Conv+Relu |

---

## Step-by-Step Installation and Build Guide

### 1. Prerequisites (Ubuntu / RHEL on IBM Z)

#### Ubuntu / Debian s390x:
```bash
sudo apt update
sudo apt install -y build-essential cmake gcc g++ libopenblas-dev
```

#### RHEL / Fedora / AlmaLinux s390x:
```bash
sudo dnf install -y gcc gcc-c++ cmake make openblas-devel
```

### 2. Install IBM zDNN Library (if building from source)

A minimum of `libzdnn 1.1.2+` is required:

```bash
git clone --recurse-submodules https://github.com/IBM/zDNN.git
cd zDNN
autoreconf .
./configure --prefix=/usr/local
make -j$(nproc)
sudo make install
```

### 3. Build the Telum Plugin Execution Provider

```bash
cd onnxruntime-ep-telum-ibm-pre
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

The build produces:
- `build/libtelum_plugin_ep.so`: The ONNX Runtime Execution Provider plugin library.
- `build/test_telum_backend_z17`: Standalone z17 / Telum II test harness.

---

## Testing & Verification

Run the standalone hardware verification test suite:

```bash
./build/test_telum_backend_z17
```

Expected output on IBM z17:
```text
========================================================
 ONNX Runtime Telum EP (IBM z17 / Telum II) Test Suite 
========================================================
[PASS] TelumBackend created successfully.
       Backend Kind: zdnn
       Is Runtime Ready: YES
       Runtime Status: ready
       Max Dim Size: 32768
       z16 ParmBlk Format 0: INSTALLED
       z17 ParmBlk Format 1 (Telum II): INSTALLED
Backend is runtime ready. Proceeding to tests...

[TEST 1] Testing Telum MatMul (Float32)...
       MatMul max absolute difference: 0.00012
[PASS] Float32 MatMul verified.

[TEST 2] Testing Quantized MatMul (INT8 dynamic / residual correction)...
[PASS] Quantized MatMul verified.

[TEST 3] Testing Softmax...
[PASS] Softmax verified.

[TEST 4] Testing Fused MultiHead / Self Attention...
[PASS] Fused Attention executed and verified.

[TEST 5] Testing Conv2D...
[PASS] Conv2D executed and verified.

[TEST 6] Testing Pool2D (MaxPool)...
[PASS] Pool2D executed and verified.

========================================================
 ALL TESTS PASSED: z17 / Telum II & zDNN Suite OK!       
========================================================
```

---

## Integration Examples

### C++ Host Integration

```cpp
#include <onnxruntime_cxx_api.h>

int main() {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "onnxruntime_telum_app"};

    // 1. Register plugin EP library
    const char* plugin_path = "./libtelum_plugin_ep.so";
    Ort::ThrowOnError(env.RegisterExecutionProviderLibrary(
        plugin_path, ORT_TSTR("TelumPluginExecutionProvider")));

    // 2. Configure session options
    Ort::SessionOptions session_options;
    session_options.AddConfigEntry("ep.TelumPluginExecutionProvider.backend", "zdnn");
    session_options.AddConfigEntry("ep.TelumPluginExecutionProvider.enable_fusion", "1");
    session_options.AddConfigEntry("ep.TelumPluginExecutionProvider.log_fallbacks", "1");

    // 3. Append EP to session
    Ort::ThrowOnError(Ort::GetApi().SessionOptionsAppendExecutionProvider_V2(
        session_options, "TelumPluginExecutionProvider", nullptr));

    // 4. Create session and run inference
    Ort::Session session(env, "model.onnx", session_options);
    // ... run inference ...
    return 0;
}
```

### Python Host Integration

```python
import onnxruntime as ort

# Configure session options
so = ort.SessionOptions()
so.add_session_config_entry("ep.TelumPluginExecutionProvider.backend", "zdnn")
so.add_session_config_entry("ep.TelumPluginExecutionProvider.enable_fusion", "1")

# Register plugin execution provider
session = ort.InferenceSession(
    "model.onnx",
    sess_options=so,
    providers=["TelumPluginExecutionProvider"],
    provider_options=[{"backend": "zdnn"}]
)

# Run inference
outputs = session.run(None, {"input": input_data})
```

---

## License

Apache-2.0. See `LICENSE` for details.
