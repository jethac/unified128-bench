# SPDX-License-Identifier: Apache-2.0
"""AMD Strix Halo XDNA2 (`aie2p`) NPU / `bfp16ebs8` emulator bridge runner."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from unified128.runners.base import BackendRunner, RunRequest
from unified128.schema import (
    ScorecardRun,
    compute_roofline,
    evaluate_parity_gate,
    make_model_spec,
)
from unified128.telemetry import AmdgpuSysfsSampler, PowerMeter, measure_idle_watts


class Xdna2Aie2pRunner(BackendRunner):
    backend_id = "xdna2-aie2p"

    def is_available(self) -> tuple[bool, str]:
        repo = Path(r"B:\dev\ai\xdna2-vit-cookbook")
        script = repo / "scripts" / "bench_vit.py"
        if not script.exists():
            return False, f"xdna2-vit-cookbook not found at {repo}"
        has_accel = Path("/dev/accel/accel0").exists()
        mode = "XDNA2 XRT /dev/accel/accel0" if has_accel else "bfp16ebs8 emulator"
        return True, f"xdna2-vit-cookbook ({mode})"

    def run(self, req: RunRequest) -> ScorecardRun:
        repo = Path(req.repo_path or r"B:\dev\ai\xdna2-vit-cookbook")
        script = repo / "scripts" / "bench_vit.py"
        if not script.exists():
            raise RuntimeError(f"xdna2-vit-cookbook bench script not found at {script}")

        sampler = AmdgpuSysfsSampler()
        idle_watts = (
            measure_idle_watts(sampler, duration_s=req.idle_seconds)
            if (req.measure_idle and sampler.available)
            else None
        )

        cmd = [
            sys.executable,
            str(script),
            "--arch",
            req.arch,
            "--iters",
            str(req.iters),
            "--json",
        ]
        if req.extra.get("sim_only"):
            cmd.append("--sim-only")

        with PowerMeter(sampler, interval_s=0.05) as meter:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
        if proc.returncode != 0:
            raise RuntimeError(
                f"xdna2 bench_vit.py failed ({proc.returncode}): {proc.stderr.strip()}"
            )

        payload = json.loads(proc.stdout)
        results = payload.get("results", [])
        if not results:
            raise RuntimeError("xdna2 bench_vit.py returned empty results")
        watts_stat = meter.summary().get("watts")
        active_watts = watts_stat["median"] if watts_stat else None

        return self.from_xdna2_json(
            results[0],
            profile_id=req.profile_id,
            idle_watts=idle_watts,
            active_package_watts=active_watts,
            iters=req.iters,
            warmup=req.warmup,
            rotated_miou=req.rotated_miou,
            depth_delta1=req.depth_delta1,
        )

    @classmethod
    def from_xdna2_json(
        cls,
        entry: dict[str, Any],
        *,
        profile_id: str | None = None,
        idle_watts: float | None = None,
        active_package_watts: float | None = None,
        iters: int = 3,
        warmup: int = 1,
        rotated_miou: float | None = None,
        depth_delta1: float | None = None,
    ) -> ScorecardRun:
        arch = str(entry["arch"])
        backend_tag = str(entry.get("backend", "bfp16ebs8-sim"))
        profile_id = profile_id or "strix-halo-395-128gb"

        model_spec = make_model_spec(arch, "bfp16ebs8", batch_size=1)
        latency_ms = float(entry["latency_ms"])
        roof = compute_roofline(
            median_ms=latency_ms,
            p95_ms=float(entry.get("p95_ms", latency_ms)),
            model_spec=model_spec,
            idle_watts=idle_watts,
            active_package_watts=active_package_watts,
            iters=iters,
            warmup=warmup,
        )
        acc = evaluate_parity_gate(
            max_abs_err=float(entry["max_abs_err"]),
            rmse=float(entry.get("rmse", entry["max_abs_err"] * 0.15)),
            cosine_sim=float(entry["cosine_sim"]),
            min_cosine_sim=0.998,
            max_allowed_abs_err=1.0,
            rotated_miou=rotated_miou,
            depth_delta1=depth_delta1,
        )
        hw = cls.profile_meta(
            profile_id,
            backend=cls.backend_id,
            device_name=f"AMD Ryzen AI MAX+ 395 XDNA2 ({backend_tag})",
            arch_target="aie2p-6x8",
            driver_version="amdxdna-xrt" if "xrt" in backend_tag else "bfp16ebs8-sim",
            compiler_digest=(
                f"mlir-aie/xrt_contexts={entry.get('xrt_contexts', 1)}/"
                f"npass={entry.get('npass', 'single')}"
            ),
        )
        return ScorecardRun(
            hardware=hw,
            model=model_spec,
            accuracy=acc,
            roofline=roof,
            notes=(
                f"XDNA2 backend={backend_tag}, xrt_contexts={entry.get('xrt_contexts', 1)}, "
                f"padded_tokens={entry.get('padded_tokens', 520)}"
            ),
        )
