# unified128-bench

Cross-vendor **128 GB Unified-Memory Scorecard & Open-Models-Ecosystem (OME) Hardware-Compatibility Suite** across:
- **NVIDIA DGX Spark (GB10, `sm_121a`, 128 GB unified)**: PyTorch CUDA (`cuda-sm121a`)
- **AMD Strix Halo (Ryzen AI MAX+ 395, 128 GB unified)**: PyTorch ROCm (`rocm-gfx1151`), Vulkan `WMMA` (`vulkan-wmma` via `jepa360-vk`), and XDNA2 NPU (`xdna2-aie2p` via `xdna2-vit-cookbook`)
- **Local Dev Workstation (RTX 5060 Ti 16 GB, `sm_120`)**: CUDA + Vulkan WMMA parity & smoke verification

Also includes the upstream **vLLM `sm_121` / `sm_121a` Blackwell capability audit & patch** in [`patches/vllm-sm121a-audit.md`](patches/vllm-sm121a-audit.md) and [`patches/vllm-sm121a-audit.patch`](patches/vllm-sm121a-audit.patch).

## Package Layout

- `unified128/schema.py` — Strict `ScorecardRun` (`unified128-scorecard/v1`) dataclass/JSON schema with hardware metadata, accuracy parity gate vs `fp32` golden reference, and energy/FLOPs roofline (`joules_per_task`, `effective_tflops`, `arithmetic_intensity_flops_per_byte`).
- `unified128/telemetry.py` — `NvmlPowerSampler` (NVML / `nvidia-smi`) and `AmdgpuSysfsSampler` (`amdgpu` hwmon `power1_input`/`power1_average` PPT package watts + `gpu_busy_percent` + `/proc/stat` + XDNA2 `accel0` runtime active time, matching `d1-rocm`).
- `unified128/runners/` — 4 backend runners (`cuda-sm121a`, `rocm-gfx1151`, `vulkan-wmma`, `xdna2-aie2p`) + self-contained DINOv3 / 360-JEPA planar ViT `fp32` golden reference.
- `unified128/ome_export.py` — Exports verified `ScorecardRun` records to OME v2 `hardware` and `model_hardware_compat` JSON seeds and idempotent PostgreSQL upserts.
- `unified128/report.py` — Renders Markdown comparison tables.
- `unified128/cli.py` — `unified128` CLI (`info`, `run`, `ingest`, `export-ome`, `report`).
- `scripts/run_dgx_spark.sh` & `scripts/run_strix_halo.sh` — Turn-key single-node scorecard & distillation scripts.

## CLI Quickstart

```bash
python -m unified128.cli info
python -m unified128.cli run --backend cuda-sm121a --arch vit-b --precision bf16 --measure-idle --out results/vit_b.json
python -m unified128.cli run --backend vulkan-wmma --arch vit-s --iters 30 --out results/vit_s_vk.json
python -m unified128.cli export-ome results/*.json --json-out results/ome_compat.json --sql-out results/ome_compat.sql
python -m unified128.cli report results/*.json --out results/SCORECARD.md
```

## Live Local Workstation Smoke Receipt (`NVIDIA GeForce RTX 5060 Ti`, `sm_120`)

Measured on `rtx-5060ti-16gb-dev` (Windows 11, CUDA 12.8 / PyTorch 2.11.0+cu128 & Vulkan `jepa360-cli` `wmma_coopmat`):

| Backend (`arch_target`) | Model (`precision`) | Median (ms) | p95 (ms) | Panos/s | Eff. TFLOP/s | Cosine Sim | Max Abs Err | Gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `cuda-sm121a` (`sm_120`) | `vit-b` (`bf16`) | 11.740 | 13.911 | 85.18 | 8.3711 | 0.999954 | 9.3068e-02 | PASS |
| `cuda-sm121a` (`sm_120`) | `vit-l` (`bf16`) | 25.124 | 32.296 | 39.80 | 13.5064 | 0.999932 | 8.9938e-02 | PASS |
| `cuda-sm121a` (`sm_120`) | `vit-s` (`fp8`) | 11.866 | 13.650 | 84.27 | 2.2909 | 0.998962 | 1.9862e-01 | PASS |
| `vulkan-wmma` (`wmma_coopmat`) | `vit-s` (`fp16`) | 6.732 | 7.561 | 148.55 | 4.0383 | 1.000000 | 1.0860e-03 | PASS |
| `xdna2-aie2p` (`aie2p-6x8`, `bfp16ebs8-sim`) | `vit-s` (`bfp16ebs8`) | 354.555 | 354.555 | 2.82 | 0.0767 | 0.999912 | 6.6275e-02 | PASS |

## Tests

```bash
python -m unittest discover -s tests -v
```

## Ecosystem & Pretrained Weights

- **[`jethac/jepa360-vk`](https://github.com/jethac/jepa360-vk)** — Standalone Apache-2.0 Rust + Vulkan `KHR_cooperative_matrix` (`WMMA 16×16×16`) runtime for `360-JEPA` ViTs & spherical ERP warping.
- **Pretrained Weights ([`jethac/jepa360-vk` `v0.1.0`](https://github.com/jethac/jepa360-vk/releases/tag/v0.1.0))** — Real B300-distilled `360-jepa-c-distill-vits16`, `360-jepa-c-distill-vitb16`, MIT `360-jepa-c-mit-vjepa2-vitl16` SafeTensors, static-RoPE ONNX (opset 17), and GGUF v3 (`F16` & `Q8_0`).
- **[`jethac/xdna2-vit-cookbook`](https://github.com/jethac/xdna2-vit-cookbook)** — AMD Strix Halo XDNA2 (`aie2p` / MLIR-AIE / IRON) engineering cookbook & single-context `bfp16ebs8` ViT reference pipeline.

## License

Apache License 2.0. See [LICENSE](LICENSE).
