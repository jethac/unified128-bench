# SPDX-License-Identifier: Apache-2.0
"""PyTorch CUDA runner for DGX Spark GB10 (`sm_121a`) and local RTX 5060 Ti (`sm_120`)."""

from __future__ import annotations

import statistics
import time

from unified128.runners.base import (
    BackendRunner,
    RunRequest,
    build_planar_vit_reference,
    compute_parity_metrics,
    percentile,
)
from unified128.schema import (
    ScorecardRun,
    compute_roofline,
    evaluate_parity_gate,
    make_model_spec,
)
from unified128.telemetry import NvmlPowerSampler, PowerMeter, measure_idle_watts


def _resolve_cuda_dtype(precision: str):
    import torch

    if precision == "fp32":
        return torch.float32
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    if precision == "fp8":
        return torch.bfloat16  # input/output dtype; linear weights cast through e4m3fn
    raise ValueError(
        f"Unsupported CUDA precision '{precision}'; expected fp32, bf16, fp16, or fp8"
    )


class CudaSm121aRunner(BackendRunner):
    backend_id = "cuda-sm121a"

    def is_available(self) -> tuple[bool, str]:
        try:
            import torch

            if not torch.cuda.is_available():
                return False, "torch.cuda.is_available() is False"
            major, minor = torch.cuda.get_device_capability(0)
            return True, f"{torch.cuda.get_device_name(0)} (sm_{major}{minor})"
        except Exception as exc:
            return False, f"PyTorch CUDA unavailable: {exc}"

    def run(self, req: RunRequest) -> ScorecardRun:
        import torch

        ok, detail = self.is_available()
        if not ok:
            raise RuntimeError(detail)

        device = torch.device("cuda:0")
        major, minor = torch.cuda.get_device_capability(0)
        dev_name = torch.cuda.get_device_name(0)
        arch_target = f"sm_{major}{minor}a" if (major, minor) == (12, 1) else f"sm_{major}{minor}"

        profile_id = req.profile_id
        if profile_id is None:
            profile_id = (
                "dgx-spark-gb10-128gb"
                if (major, minor) == (12, 1)
                else "rtx-5060ti-16gb-dev"
            )

        model_spec = make_model_spec(req.arch, req.precision, batch_size=req.batch_size)
        ref_model = build_planar_vit_reference(req.arch)

        torch.manual_seed(0)
        x_cpu = torch.randn(req.batch_size, 3, 256, 512, dtype=torch.float32)
        with torch.no_grad():
            y_ref = ref_model(x_cpu)

        dtype = _resolve_cuda_dtype(req.precision)
        dut = ref_model.to(device=device, dtype=dtype)
        if req.precision == "fp8":
            # Simulate quantized FP8 E4M3 storage + dequantized weight parity on CUDA.
            with torch.no_grad():
                for param in dut.parameters():
                    if param.ndim >= 2:
                        max_val = param.abs().amax().clamp(min=1e-6)
                        scale = max_val / 448.0
                        q = (param / scale).to(torch.float8_e4m3fn)
                        param.copy_(q.to(dtype) * scale)

        run_fn = dut
        if req.use_compile:
            run_fn = torch.compile(dut, mode="reduce-overhead")

        x_dev = x_cpu.to(device=device, dtype=dtype)

        sampler = NvmlPowerSampler(0)
        idle_watts = (
            measure_idle_watts(sampler, duration_s=req.idle_seconds)
            if req.measure_idle
            else None
        )

        with torch.no_grad():
            for _ in range(req.warmup):
                _ = run_fn(x_dev)
            torch.cuda.synchronize(device)

            latencies_ms: list[float] = []
            with PowerMeter(sampler, interval_s=0.05) as meter:
                for _ in range(req.iters):
                    start_ev = torch.cuda.Event(enable_timing=True)
                    end_ev = torch.cuda.Event(enable_timing=True)
                    start_ev.record()
                    y_dev = run_fn(x_dev)
                    end_ev.record()
                    torch.cuda.synchronize(device)
                    latencies_ms.append(float(start_ev.elapsed_time(end_ev)))
            y_out = y_dev.detach()

        sampler.close()
        watts_stat = meter.summary().get("watts")
        active_watts = watts_stat["median"] if watts_stat else None

        latencies_ms.sort()
        med_ms = statistics.median(latencies_ms)
        p95_ms = percentile(latencies_ms, 0.95)

        max_err, rmse, cos = compute_parity_metrics(y_ref, y_out)
        min_cos = 0.990 if req.precision == "fp8" else 0.998
        max_allowed = 1.5 if req.precision == "fp8" else 0.5
        acc = evaluate_parity_gate(
            max_abs_err=max_err,
            rmse=rmse,
            cosine_sim=cos,
            min_cosine_sim=min_cos,
            max_allowed_abs_err=max_allowed,
            rotated_miou=req.rotated_miou,
            depth_delta1=req.depth_delta1,
        )

        hw = self.profile_meta(
            profile_id,
            backend=self.backend_id,
            device_name=dev_name,
            arch_target=arch_target,
            driver_version=f"cuda-{torch.version.cuda or 'unknown'}",
            compiler_digest=(
                f"torch-{torch.__version__}"
                + ("+compile" if req.use_compile else "")
            ),
        )
        roof = compute_roofline(
            median_ms=med_ms,
            p95_ms=p95_ms,
            model_spec=model_spec,
            idle_watts=idle_watts,
            active_package_watts=active_watts,
            iters=req.iters,
            warmup=req.warmup,
        )
        return ScorecardRun(
            hardware=hw,
            model=model_spec,
            accuracy=acc,
            roofline=roof,
            notes=f"PyTorch CUDA {arch_target} precision={req.precision}",
        )
