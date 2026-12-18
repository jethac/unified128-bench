# Upstream vLLM `sm_121` / `sm_121a` (DGX Spark GB10) Blackwell Capability Audit

- **Worktree**: `D:/worktrees/vllm-sm121a-audit`
- **Branch**: `fix/sm121a-blackwell-gates` (based on `b074b7133`)
- **Commit**: `d4037cf94` (`[Bugfix][Blackwell] Fix sm_120/sm_121 capability & fallback gates for FP4/MXFP8 kernels`)
- **Exported Patch**: [`vllm-sm121a-audit.patch`](file:///B:/dev/ai/unified128-bench/patches/vllm-sm121a-audit.patch)
- **Verification**: `14 passed` in `tests/quantization/test_sm121a_blackwell_gates.py` (CPU-runnable mocks for `DeviceCapability(12, 1)` GB10, `DeviceCapability(12, 0)` RTX 5090/5060 Ti, `DeviceCapability(10, 0)` B200, and `DeviceCapability(9, 0)` H100)

---

## 1. Architectural Distinction: Datacenter `sm_10x` vs. Workstation/Consumer `sm_12x`

Per Blackwell PTX/SASS ISA verification (`jethac/blackwell-isa-probe` & `sm121a-probes/README.md`):

| Camp | Devices | NVFP4 / FP8 Tensor Path | vLLM Capability Predicate |
| --- | --- | --- | --- |
| **Datacenter (`tcgen05`)** | B200 (`sm_100a`), B300 (`sm_103a`), Thor (`sm_101`/`sm_110`) | `tcgen05.mma` + TMEM + cluster multicast | `is_device_capability_family(100)` (or `110`) |
| **Consumer / Workstation (`warp-block-scale`)** | RTX 5090 / 5060 Ti (`sm_120a`), DGX Spark GB10 (`sm_121a`) | `mma.sync` (`kind::mxf4nvf4`, `OMMA.SF.16864` with UE4M3 scales) | `is_device_capability_family(120)` |

A recurring class of bugs arises when kernels written for `tcgen05` / `sm_10x` gate on `has_device_capability(100)` (`to_int() >= 100`), which wrongly evaluates to `True` on `DeviceCapability(12, 0)` (`120`) and `DeviceCapability(12, 1)` (`121`), or when SM12x-specific kernels omit capability/dtype/fallback guards.

---

## 2. Bugs Found & Fixed

### 2.1 `FlashInferMxFp4LinearKernel` wrongly claims support on `sm_120` / `sm_121`
- **File**: `vllm/model_executor/kernels/linear/mxfp4/flashinfer.py` (`FlashInferMxFp4LinearKernel.is_supported`)
- **Root Cause**: Checked `current_platform.has_device_capability(100) and has_flashinfer_cutedsl()`, even though `apply_weights()` invokes `flashinfer_scaled_fp4_mm(..., backend="cute-dsl", ...)`. FlashInfer's CuTe-DSL FP4 GEMM uses SM10x-only `tcgen05` instructions (matching `FlashInferCuteDslNvFp4LinearKernel` and `FlashInferCutedslMxfp8LinearKernel`, which both use `is_device_capability_family(100)`). On `sm_120` and `sm_121`, this shadowed `MarlinMxFp4LinearKernel` and crashed at runtime.
- **Fix**: Gate on `current_platform.is_cuda() and current_platform.is_device_capability_family(100) and has_flashinfer_cutedsl()`.

### 2.2 `--linear-backend flashinfer_b12x` explicit opt-in crashes with `ValueError`
- **File**: `vllm/model_executor/kernels/linear/__init__.py` (`init_nvfp4_linear_kernel`)
- **Root Cause**: `_POSSIBLE_NVFP4_KERNELS[PlatformEnum.CUDA]` intentionally comments out `FlashInferB12xNvFp4LinearKernel` from auto-selection with the instruction `"use --linear-backend flashinfer_b12x to opt in explicitly"`. However, `init_nvfp4_linear_kernel()` filtered `possible = list(_POSSIBLE_NVFP4_KERNELS.get(platform, []))` when `linear_backend != "auto"`, so passing `--linear-backend flashinfer_b12x` always yielded an empty `filtered` list and raised `ValueError`.
- **Fix**: Resolve `filtered = [FlashInferB12xNvFp4LinearKernel]` when `linear_backend == "flashinfer_b12x"` and `platform == PlatformEnum.CUDA` while keeping `FlashInferB12xNvFp4LinearKernel` excluded from `"auto"`.
- **Related**: Also tightened `FlashInferB12xNvFp4LinearKernel.is_supported()` in `vllm/model_executor/kernels/linear/nvfp4/flashinfer.py` to `is_cuda() and is_device_capability_family(120) and has_flashinfer_b12x_gemm()` (matching `FlashInferB12xExperts._supports_current_device()`).

### 2.3 Missing capability/CUDA guards on `FlashInferTrtllmNvFp4LinearKernel` & `FlashInferCudnnNvFp4LinearKernel`
- **File**: `vllm/model_executor/kernels/linear/nvfp4/flashinfer.py`
- **Root Cause**: Both `is_supported()` methods returned `(True, None)` whenever `has_flashinfer()` was `True`, with zero `is_cuda()` or `has_device_capability(100)` checks—allowing Hopper/Ampere or non-CUDA platforms with FlashInfer installed to select Blackwell NVFP4 linear kernels ahead of `FbgemmNvFp4LinearKernel` / `EmulationNvFp4LinearKernel`.
- **Fix**: Require `current_platform.is_cuda() and current_platform.has_device_capability(100) and has_flashinfer()`.

### 2.4 Missing FlashInfer/CUDA guards in MXFP8 linear selection & quantization
- **Files**: `vllm/model_executor/kernels/linear/mxfp8/flashinfer.py`, `vllm/model_executor/layers/quantization/utils/mxfp8_utils.py`
- **Root Cause**:
  1. `FlashInferCutlassMxfp8LinearKernel.is_supported()` only checked `current_platform.has_device_capability(100)` without checking `current_platform.is_cuda()` or `has_flashinfer()`, preventing fallback to `MarlinMxfp8LinearKernel` / `EmulationMxfp8LinearKernel` when FlashInfer is absent on `sm_100`/`sm_120`/`sm_121`.
  2. `_mxfp8_e4m3_quantize_impl()` called `flashinfer.mxfp8_quantize(..., backend="cute-dsl")` on `has_device_capability(100)` without checking `is_cuda()` or `has_flashinfer_cutedsl()`, preventing fallback to `_mxfp8_e4m3_quantize_torch`.
- **Fix**: Gate `FlashInferCutlassMxfp8LinearKernel.is_supported()` on `is_cuda() and has_device_capability(100) and has_flashinfer()`, and gate `_mxfp8_e4m3_quantize_impl()` on `is_cuda() and has_device_capability(100) and has_flashinfer_cutedsl()`.

### 2.5 `CutlassExpertsFp4` accepts `float16` on `sm_120` / `sm_121` before failing in C++
- **Files**: `vllm/model_executor/layers/fused_moe/experts/cutlass_moe.py` (matching `csrc/libtorch_stable/quantization/fp4/nvfp4_blockwise_moe_kernel.cu:708-712`)
- **Root Cause**: `nvfp4_blockwise_moe_kernel.cu` hardcodes `bfloat16` output for SM120/SM121 (`120 <= version_num < 130`) and raises `STD_TORCH_CHECK_NOT_IMPLEMENTED("SM120 NVFP4 MOE only supports bfloat16 output")` for `float16`. `CutlassExpertsFp4` did not implement `is_supported_config()` to reject `in_dtype != torch.bfloat16` on `is_device_capability_family(120)`, so `select_nvfp4_moe_backend()` selected `VLLM_CUTLASS` instead of falling back to `MarlinExperts`.
- **Fix**: Add `CutlassExpertsFp4.is_supported_config()` rejecting non-`bfloat16` `in_dtype` when `current_platform.is_device_capability_family(120)`.

---

## 3. Verified Intact `sm_121` / `sm_121a` Paths (No Change Needed)

- **CMake & C++ NVFP4/FP8 kernels**:
  - `CMakeLists.txt`: `CUDA_SUPPORTED_ARCHS` includes `12.1`; `FP4_SM120_ARCHS`, `SCALED_MM_ARCHS`, `CUTLASS_MOE_DATA_ARCHS`, `MARLIN_ARCHS`, and `cmake/external_projects/qutlass.cmake` include `12.0a;12.1a` (CUDA < 13.0) and `12.0f` (CUDA >= 13.0).
  - `csrc/libtorch_stable/cutlass_extensions/common.hpp`: `enable_sm120_family` checks `__CUDA_ARCH__ >= 1200 && __CUDA_ARCH__ < 1300` (covers both `1200` and `1210`).
  - `csrc/libtorch_stable/quantization/fp4/nvfp4_quant_entry.cu`, `nvfp4_scaled_mm_entry.cu`, `nvfp4_blockwise_moe_kernel.cu`: runtime dispatch checks `>= 120 && < 130` (covers `121`).
  - `csrc/libtorch_stable/quantization/w8a8/cutlass/scaled_mm_entry.cu`: runtime dispatch checks `version_num >= 120`.
- **Attention & MLA**:
  - `vllm/v1/attention/backends/flashinfer.py:448`: `supports_compute_capability` explicitly spans `DeviceCapability(8, 0) <= cc <= DeviceCapability(12, 1)`.
  - `vllm/v1/attention/backends/mla/flashinfer_mla_sparse.py:174` & `vllm/platforms/cuda.py:129`: check `capability.major == 12`, properly isolating SM12x from SM10x `tcgen05` MLA/FA4 paths.
  - `vllm/v1/attention/backends/fa_utils.py:157-180`: restricts FA4 to `major == 10` (`tcgen05`/TMEM) and falls back to FA2 on `sm_12x`.
- **Opt-in `b12x` MoE**:
  - `vllm/model_executor/layers/fused_moe/oracle/nvfp4.py:162-164` & `vllm/model_executor/layers/fused_moe/experts/flashinfer_b12x_moe.py:138`: `FlashInferB12xExperts` already checks `p.is_device_capability_family(120)` and is reachable via `moe_backend="flashinfer_b12x"`. Remaining auto-selection enablement depends on upstream CUTLASS SM121 MMA op guard resolution (`research-synthesis.md` §4).

---

## 4. Ready-to-Submit Upstream PR Body

```markdown
## Purpose

Fixes several Blackwell capability-gate and backend-fallback bugs affecting consumer and workstation Blackwell GPUs (`sm_120` RTX 5090 / 5060 Ti and `sm_121` / `sm_121a` DGX Spark GB10), where `tcgen05` (`sm_10x`) kernels were mis-selected via `has_device_capability(100)` or SM12x opt-in/fallback paths failed:

1. **`FlashInferMxFp4LinearKernel`** (`vllm/model_executor/kernels/linear/mxfp4/flashinfer.py`): Gate `is_supported()` on `is_cuda() and is_device_capability_family(100)` instead of `has_device_capability(100)`, because `apply_weights()` calls `backend="cute-dsl"` (SM10x `tcgen05` only). Previously, SM120/SM121 selected CuTe-DSL instead of falling back to `MarlinMxFp4LinearKernel`.
2. **Explicit `--linear-backend flashinfer_b12x` opt-in** (`vllm/model_executor/kernels/linear/__init__.py`): Allow `init_nvfp4_linear_kernel()` to resolve `FlashInferB12xNvFp4LinearKernel` when `--linear-backend flashinfer_b12x` is explicitly requested on CUDA (matching the existing comment in `_POSSIBLE_NVFP4_KERNELS`), while keeping it excluded from `auto`. Also tighten `FlashInferB12xNvFp4LinearKernel.is_supported()` to `is_cuda() and is_device_capability_family(120)`.
3. **`FlashInferTrtllmNvFp4LinearKernel` / `FlashInferCudnnNvFp4LinearKernel`** (`vllm/model_executor/kernels/linear/nvfp4/flashinfer.py`): Add missing `is_cuda() and has_device_capability(100)` checks to `is_supported()`.
4. **MXFP8 FlashInfer / CuTe-DSL fallbacks** (`vllm/model_executor/kernels/linear/mxfp8/flashinfer.py`, `vllm/model_executor/layers/quantization/utils/mxfp8_utils.py`): Require `is_cuda() and has_flashinfer()` in `FlashInferCutlassMxfp8LinearKernel.is_supported()` and `is_cuda() and has_flashinfer_cutedsl()` in `_mxfp8_e4m3_quantize_impl()` so missing FlashInfer/CuTe-DSL falls back cleanly to Marlin / PyTorch.
5. **`CutlassExpertsFp4` SM12x `bfloat16` gate** (`vllm/model_executor/layers/fused_moe/experts/cutlass_moe.py`): Reject `in_dtype != torch.bfloat16` on `is_device_capability_family(120)` in `is_supported_config()`, matching the `SM120 NVFP4 MOE only supports bfloat16 output` check in `csrc/libtorch_stable/quantization/fp4/nvfp4_blockwise_moe_kernel.cu` so `float16` falls back cleanly to `MarlinExperts`.

## Test Plan

Added CPU-runnable unit tests in `tests/quantization/test_sm121a_blackwell_gates.py` mocking `DeviceCapability(12, 1)` (GB10), `DeviceCapability(12, 0)` (RTX 5090/5060 Ti), `DeviceCapability(10, 0)` (B200), and `DeviceCapability(9, 0)` (H100):
- `pytest --noconftest -p no:xonsh tests/quantization/test_sm121a_blackwell_gates.py -v` -> **14 passed**.
```
