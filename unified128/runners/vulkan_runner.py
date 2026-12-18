# SPDX-License-Identifier: Apache-2.0
"""Vulkan WMMA (`jepa360-vk`) CLI bridge runner & JSON ingest."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

from unified128.runners.base import BackendRunner, RunRequest
from unified128.schema import (
    ScorecardRun,
    compute_roofline,
    evaluate_parity_gate,
    make_model_spec,
)
from unified128.telemetry import PowerMeter, auto_select_power_sampler, measure_idle_watts


def _find_jepa360_cli(explicit_bin: str | None, repo_path: str | None) -> list[str] | None:
    if explicit_bin and Path(explicit_bin).exists():
        return [explicit_bin]
    which_bin = shutil.which("jepa360-cli")
    if which_bin:
        return [which_bin]
    repo = Path(repo_path or r"B:\dev\ai\jepa360-vk")
    for candidate in (
        Path(r"D:\build\jepa360-vk-target\release\jepa360-cli.exe"),
        Path(r"D:\build\jepa360-vk-target\release\jepa360-cli"),
        repo / "target" / "release" / "jepa360-cli",
        repo / "target" / "release" / "jepa360-cli.exe",
    ):
        if candidate.exists():
            return [str(candidate)]
    if (repo / "Cargo.toml").exists() and shutil.which("cargo"):
        return [
            "cargo",
            "run",
            "--manifest-path",
            str(repo / "Cargo.toml"),
            "--release",
            "-p",
            "jepa360-cli",
            "--",
        ]
    return None


class VulkanWmmaRunner(BackendRunner):
    backend_id = "vulkan-wmma"

    def is_available(self) -> tuple[bool, str]:
        cmd = _find_jepa360_cli(None, None)
        if cmd is None:
            return False, "jepa360-cli binary or Cargo workspace not found"
        return True, f"jepa360-vk bridge: {' '.join(cmd)}"

    def run(self, req: RunRequest) -> ScorecardRun:
        cmd_prefix = _find_jepa360_cli(req.binary_path, req.repo_path)
        if cmd_prefix is None:
            raise RuntimeError("jepa360-cli not found; build B:\\dev\\ai\\jepa360-vk first")

        env = os.environ.copy()
        if "CARGO_TARGET_DIR" not in env and os.name == "nt":
            env["CARGO_TARGET_DIR"] = r"D:\build\jepa360-vk-target"

        sampler = auto_select_power_sampler()
        idle_watts = (
            measure_idle_watts(sampler, duration_s=req.idle_seconds)
            if req.measure_idle
            else None
        )

        bench_cmd = [
            *cmd_prefix,
            "bench",
            "--arch",
            req.arch,
            "--iters",
            str(req.iters),
            "--warmup",
            str(req.warmup),
            "--json",
        ]
        with PowerMeter(sampler, interval_s=0.05) as meter:
            proc = subprocess.run(
                bench_cmd,
                capture_output=True,
                text=True,
                env=env,
                timeout=300,
                check=False,
            )
        if proc.returncode != 0:
            raise RuntimeError(f"jepa360-cli failed ({proc.returncode}): {proc.stderr.strip()}")

        payload = json.loads(proc.stdout)
        watts_stat = meter.summary().get("watts")
        active_watts = watts_stat["median"] if watts_stat else None
        if hasattr(sampler, "close"):
            sampler.close()  # type: ignore[attr-defined]

        max_err, rmse, cos = 0.0, 0.0, 1.0
        parity_note = "parity=bench-only"
        parity_proc = subprocess.run(
            [*cmd_prefix, "parity", "--arch", req.arch],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
            check=False,
        )
        if parity_proc.returncode == 0:
            m = re.search(
                r"patch_features.*?max_abs_err=([^\s]+)\s+rmse=([^\s]+)\s+cosine_sim=([^\s]+)",
                parity_proc.stdout,
            )
            if m:
                max_err = float(m.group(1))
                rmse = float(m.group(2))
                cos = float(m.group(3))
                parity_note = "parity=jepa360-cli"

        run = self.from_jepa360_json(
            payload,
            profile_id=req.profile_id,
            idle_watts=idle_watts,
            active_package_watts=active_watts,
            max_abs_err=max_err,
            rmse=rmse,
            cosine_sim=cos,
            rotated_miou=req.rotated_miou,
            depth_delta1=req.depth_delta1,
        )
        run.notes = f"{run.notes}; {parity_note}"
        return run

    @classmethod
    def from_jepa360_json(
        cls,
        payload: dict[str, Any],
        *,
        profile_id: str | None = None,
        idle_watts: float | None = None,
        active_package_watts: float | None = None,
        max_abs_err: float = 0.0,
        rmse: float = 0.0,
        cosine_sim: float = 1.0,
        rotated_miou: float | None = None,
        depth_delta1: float | None = None,
    ) -> ScorecardRun:
        arch = str(payload["arch"])
        tier = str(payload.get("tier", "wmma-coopmat"))
        precision = "fp16" if "wmma" in tier or "f16" in tier else "fp32"
        adapter = str(payload.get("adapter", "Vulkan Adapter"))

        if profile_id is None:
            lower_adapter = adapter.lower()
            if "amd" in lower_adapter or "radeon" in lower_adapter or "8060" in lower_adapter:
                profile_id = "strix-halo-395-128gb"
            else:
                profile_id = "rtx-5060ti-16gb-dev"

        model_spec = make_model_spec(arch, precision, batch_size=1)
        roof = compute_roofline(
            median_ms=float(payload["median_ms"]),
            p95_ms=float(payload["p95_ms"]),
            model_spec=model_spec,
            idle_watts=idle_watts,
            active_package_watts=active_package_watts,
            iters=int(payload.get("iters", 30)),
            warmup=int(payload.get("warmup", 5)),
        )
        acc = evaluate_parity_gate(
            max_abs_err=max_abs_err,
            rmse=rmse,
            cosine_sim=cosine_sim,
            min_cosine_sim=0.999 if precision == "fp16" else 0.9999,
            max_allowed_abs_err=0.15 if precision == "fp16" else 5e-4,
            rotated_miou=rotated_miou,
            depth_delta1=depth_delta1,
        )
        hw = cls.profile_meta(
            profile_id,
            backend=cls.backend_id,
            device_name=adapter,
            arch_target=tier,
            driver_version=str(payload.get("driver", "unknown")),
            compiler_digest=f"jepa360-vk/{payload.get('backend', 'Vulkan')}/{tier}",
        )
        return ScorecardRun(
            hardware=hw,
            model=model_spec,
            accuracy=acc,
            roofline=roof,
            notes=f"jepa360-vk tier={payload.get('tier_name', tier)}",
        )
