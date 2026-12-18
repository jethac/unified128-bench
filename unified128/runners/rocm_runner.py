# SPDX-License-Identifier: Apache-2.0
"""PyTorch ROCm runner for AMD Strix Halo (`gfx1151`, Radeon 8060S)."""

from __future__ import annotations

import statistics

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
from unified128.telemetry import AmdgpuSysfsSampler, PowerMeter, measure_idle_watts


class RocmGfx1151Runner(BackendRunner):
    backend_id = "rocm-gfx1151"

    def is_available(self) -> tuple[bool, str]:
        try:
            import torch

            hip_ver = getattr(torch.version, "hip", None)
            if not hip_ver or not torch.cuda.is_available():
                return False, "PyTorch ROCm/HIP device not detected"
            return True, f"{torch.cuda.get_device_name(0)} (ROCm {hip_ver})"
        except Exception as exc:
            return False, f"PyTorch ROCm unavailable: {exc}"

    def run(self, req: RunRequest) -> ScorecardRun:
        import torch

        ok, detail = self.is_available()
        if not ok:
            raise RuntimeError(detail)

        device = torch.device("cuda:0")
        dev_name = torch.cuda.get_device_name(0)
        hip_ver = getattr(torch.version, "hip", "unknown")
        profile_id = req.profile_id or "strix-halo-395-128gb"

        dtype_map = {
            "fp32": torch.float32,
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
        }
        if req.precision not in dtype_map:
            raise ValueError(
                f"Unsupported ROCm precision '{req.precision}'; expected fp32, bf16, or fp16"
            )
        dtype = dtype_map[req.precision]

        model_spec = make_model_spec(req.arch, req.precision, batch_size=req.batch_size)
        ref_model = build_planar_vit_reference(req.arch)

        torch.manual_seed(0)
        x_cpu = torch.randn(req.batch_size, 3, 256, 512, dtype=torch.float32)
        with torch.no_grad():
            y_ref = ref_model(x_cpu)

        dut = ref_model.to(device=device, dtype=dtype)
        run_fn = torch.compile(dut) if req.use_compile else dut
        x_dev = x_cpu.to(device=device, dtype=dtype)

        sampler = AmdgpuSysfsSampler()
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

        watts_stat = meter.summary().get("watts")
        active_watts = watts_stat["median"] if watts_stat else None

        latencies_ms.sort()
        med_ms = statistics.median(latencies_ms)
        p95_ms = percentile(latencies_ms, 0.95)
        max_err, rmse, cos = compute_parity_metrics(y_ref, y_out)
        acc = evaluate_parity_gate(
            max_abs_err=max_err,
            rmse=rmse,
            cosine_sim=cos,
            min_cosine_sim=0.998,
            max_allowed_abs_err=0.5,
            rotated_miou=req.rotated_miou,
            depth_delta1=req.depth_delta1,
        )

        hw = self.profile_meta(
            profile_id,
            backend=self.backend_id,
            device_name=dev_name,
            arch_target="gfx1151",
            driver_version=f"rocm-{hip_ver}",
            compiler_digest=f"torch-{torch.__version__}" + ("+compile" if req.use_compile else ""),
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
            notes=f"PyTorch ROCm gfx1151 precision={req.precision}",
        )
