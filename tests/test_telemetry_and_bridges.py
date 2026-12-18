# SPDX-License-Identifier: Apache-2.0
"""Unit tests for telemetry samplers, Vulkan/XDNA2 bridges, CLI, and PyTorch parity."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import unittest

import torch

from unified128.cli import main as cli_main
from unified128.runners.base import build_planar_vit_reference, compute_parity_metrics
from unified128.runners.vulkan_runner import VulkanWmmaRunner
from unified128.runners.xdna2_runner import Xdna2Aie2pRunner
from unified128.schema import ScorecardRun
from unified128.telemetry import AmdgpuSysfsSampler, PowerMeter


class TestTelemetryAndBridges(unittest.TestCase):
    def test_amdgpu_sysfs_sampler_reads_ppt_watts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            hwmon = root / "hwmon0"
            hwmon.mkdir()
            (hwmon / "name").write_text("amdgpu\n", encoding="utf-8")
            (hwmon / "power1_average").write_text("64250000\n", encoding="utf-8")  # 64.25 W

            drm = root / "card0" / "device"
            drm.mkdir(parents=True)
            (drm / "gpu_busy_percent").write_text("88\n", encoding="utf-8")

            npu = root / "accel0" / "device" / "power"
            npu.mkdir(parents=True)
            (npu / "runtime_active_time").write_text("1000\n", encoding="utf-8")
            (npu / "runtime_status").write_text("active\n", encoding="utf-8")

            proc_stat = root / "stat"
            proc_stat.write_text("cpu  1000 0 500 8500 0 0 0 0 0 0\n", encoding="utf-8")

            sampler = AmdgpuSysfsSampler(
                hwmon_dir=str(hwmon),
                drm_glob=str(root / "card*" / "device"),
                npu_power_dir=str(npu),
                proc_stat_path=str(proc_stat),
            )
            self.assertTrue(sampler.available)

            # Advance counters for second sample
            proc_stat.write_text("cpu  1200 0 550 8750 0 0 0 0 0 0\n", encoding="utf-8")
            (npu / "runtime_active_time").write_text("1050\n", encoding="utf-8")
            time.sleep(0.02)

            with PowerMeter(sampler, interval_s=0.02) as meter:
                time.sleep(0.05)
            summary = meter.summary()
            self.assertIsNotNone(summary["watts"])
            self.assertAlmostEqual(summary["watts"]["median"], 64.25, places=2)
            self.assertEqual(summary["gpu_busy"]["median"], 88.0)

    def test_vulkan_wmma_json_bridge(self) -> None:
        raw_vk = {
            "arch": "vit-b",
            "tier": "wmma-coopmat",
            "tier_name": "Tier 0: VK_KHR_cooperative_matrix (16x16x16 FP16->FP32)",
            "adapter": "AMD Radeon Graphics (RADV GFX1151)",
            "backend": "Vulkan",
            "driver": "Mesa 25.1",
            "iters": 30,
            "warmup": 5,
            "hidden_size": 768,
            "num_layers": 12,
            "num_heads": 12,
            "tokens": 517,
            "patch_grid": [16, 32],
            "total_flops": 2.18e10,
            "median_ms": 11.4,
            "p95_ms": 12.1,
            "min_ms": 11.1,
            "max_ms": 12.4,
            "wall_median_ms": 11.8,
            "panos_per_sec": 87.7,
            "effective_tflops": 1.91,
        }
        run = VulkanWmmaRunner.from_jepa360_json(
            raw_vk, idle_watts=16.0, active_package_watts=78.0
        )
        self.assertEqual(run.hardware.profile_id, "strix-halo-395-128gb")
        self.assertEqual(run.hardware.backend, "vulkan-wmma")
        self.assertEqual(run.model.precision, "fp16")
        self.assertAlmostEqual(run.roofline.joules_per_task or 0.0, 78.0 * 0.0114, places=4)

    def test_xdna2_json_bridge_and_cli_ingest(self) -> None:
        raw_xdna = {
            "results": [
                {
                    "schema": "unified128-bench/v1",
                    "arch": "vit-s",
                    "tokens": 517,
                    "spatial_grid": [16, 32],
                    "hidden_size": 384,
                    "layers": 12,
                    "heads": 6,
                    "backend": "aie2p-xrt",
                    "xrt_contexts": 1,
                    "npass": "single-context",
                    "padded_tokens": 520,
                    "cosine_sim": 0.9991,
                    "max_abs_err": 0.085,
                    "latency_ms": 7.2,
                    "panos_per_sec": 138.89,
                    "gflops": 4.63,
                    "effective_tflops": 0.643,
                }
            ]
        }
        run = Xdna2Aie2pRunner.from_xdna2_json(
            raw_xdna["results"][0], idle_watts=15.0, active_package_watts=40.0
        )
        self.assertEqual(run.hardware.backend, "xdna2-aie2p")
        self.assertEqual(run.model.precision, "bfp16ebs8")
        self.assertTrue(run.accuracy.passed_gate)

        with tempfile.TemporaryDirectory() as td:
            in_path = Path(td) / "xdna.json"
            out_path = Path(td) / "score.json"
            ome_path = Path(td) / "ome.json"
            md_path = Path(td) / "report.md"
            in_path.write_text(json.dumps(raw_xdna), encoding="utf-8")

            rc = cli_main(
                [
                    "ingest",
                    "--kind",
                    "xdna2-aie2p",
                    "--input",
                    str(in_path),
                    "--active-watts",
                    "41.0",
                    "--out",
                    str(out_path),
                ]
            )
            self.assertEqual(rc, 0)
            loaded = ScorecardRun.load(out_path)
            self.assertEqual(loaded.hardware.backend, "xdna2-aie2p")

            rc2 = cli_main(
                ["export-ome", str(out_path), "--json-out", str(ome_path)]
            )
            self.assertEqual(rc2, 0)
            self.assertTrue(ome_path.exists())

            rc3 = cli_main(["report", str(out_path), "--out", str(md_path)])
            self.assertEqual(rc3, 0)
            self.assertIn("xdna2-aie2p", md_path.read_text(encoding="utf-8"))

    def test_planar_vit_reference_bf16_parity_cpu(self) -> None:
        ref = build_planar_vit_reference(
            "vit-s", num_layers_override=2, hidden_size_override=96, num_heads_override=4
        )
        x = torch.randn(1, 3, 256, 512, dtype=torch.float32)
        with torch.no_grad():
            y_fp32 = ref(x)
            y_bf16 = ref.to(torch.bfloat16)(x.to(torch.bfloat16))
        max_err, rmse, cos = compute_parity_metrics(y_fp32, y_bf16)
        self.assertGreater(cos, 0.999)
        self.assertLess(max_err, 0.1)
        self.assertLess(rmse, 0.02)


if __name__ == "__main__":
    unittest.main()
