# SPDX-License-Identifier: Apache-2.0
"""Unit tests for unified128 schema, roofline math, OME export, and Markdown report."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from unified128.ome_export import export_ome_json, export_ome_sql
from unified128.report import render_markdown_report
from unified128.schema import (
    BACKEND_IDS,
    HARDWARE_PROFILES,
    MODEL_SPECS,
    SCHEMA_VERSION,
    HardwareMeta,
    ScorecardRun,
    compute_roofline,
    evaluate_parity_gate,
    make_model_spec,
)


def _sample_run(
    *,
    profile_id: str = "dgx-spark-gb10-128gb",
    backend: str = "cuda-sm121a",
    arch: str = "vit-l",
    precision: str = "bf16",
    median_ms: float = 12.5,
    active_watts: float | None = 68.0,
    cosine_sim: float = 0.99985,
    max_abs_err: float = 0.015,
) -> ScorecardRun:
    prof = HARDWARE_PROFILES[profile_id]
    hw = HardwareMeta(
        profile_id=profile_id,
        device_name=prof.ome_name,
        vendor=prof.manufacturer,
        unified_memory_gb=prof.unified_memory_gb,
        peak_bandwidth_gb_s=prof.peak_bandwidth_gb_s,
        backend=backend,
        arch_target=prof.default_arch_target,
        driver_version="580.95",
        kernel_version="6.11.0",
        compiler_digest="torch-2.11",
    )
    model = make_model_spec(arch, precision, batch_size=1)
    roof = compute_roofline(
        median_ms=median_ms,
        p95_ms=median_ms * 1.1,
        model_spec=model,
        idle_watts=18.5,
        active_package_watts=active_watts,
        iters=30,
        warmup=5,
    )
    acc = evaluate_parity_gate(
        max_abs_err=max_abs_err,
        rmse=max_abs_err * 0.1,
        cosine_sim=cosine_sim,
        rotated_miou=0.742,
        depth_delta1=0.918,
    )
    return ScorecardRun(hardware=hw, model=model, accuracy=acc, roofline=roof, notes="unit-test")


class TestSchemaAndOme(unittest.TestCase):
    def test_profiles_and_model_specs(self) -> None:
        self.assertIn("dgx-spark-gb10-128gb", HARDWARE_PROFILES)
        self.assertIn("strix-halo-395-128gb", HARDWARE_PROFILES)
        self.assertIn("rtx-5060ti-16gb-dev", HARDWARE_PROFILES)
        self.assertEqual(MODEL_SPECS, ("vit-s", "vit-b", "vit-l", "6.7b"))
        self.assertEqual(
            BACKEND_IDS,
            ("cuda-sm121a", "rocm-gfx1151", "vulkan-wmma", "xdna2-aie2p"),
        )
        m7b = make_model_spec("6.7b", "bf16")
        self.assertEqual(m7b.hidden_size, 4096)
        self.assertEqual(m7b.num_layers, 40)
        self.assertGreater(m7b.min_vram_gb, 10)

    def test_roofline_and_parity_gate(self) -> None:
        run = _sample_run(median_ms=10.0, active_watts=50.0)
        self.assertEqual(run.schema_version, SCHEMA_VERSION)
        self.assertAlmostEqual(run.roofline.throughput_per_sec, 100.0, places=3)
        self.assertAlmostEqual(run.roofline.joules_per_task or 0.0, 0.5, places=5)
        self.assertGreater(run.roofline.effective_tflops, 1.0)
        self.assertGreater(run.roofline.arithmetic_intensity_flops_per_byte, 10.0)
        self.assertTrue(run.accuracy.passed_gate)

        bad_gate = evaluate_parity_gate(
            max_abs_err=2.0, rmse=0.3, cosine_sim=0.980, min_cosine_sim=0.995
        )
        self.assertFalse(bad_gate.passed_gate)

    def test_json_roundtrip(self) -> None:
        run = _sample_run()
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "scorecard.json"
            run.save(out)
            loaded = ScorecardRun.load(out)
            self.assertEqual(loaded.to_dict(), run.to_dict())

    def test_invalid_backend_rejected(self) -> None:
        run = _sample_run()
        run.hardware.backend = "invalid-backend"
        with self.assertRaises(ValueError):
            run.validate()

    def test_ome_json_and_sql_export_and_report(self) -> None:
        runs = [
            _sample_run(
                profile_id="dgx-spark-gb10-128gb",
                backend="cuda-sm121a",
                arch="vit-l",
                precision="bf16",
                median_ms=8.0,
                active_watts=72.0,
            ),
            _sample_run(
                profile_id="strix-halo-395-128gb",
                backend="rocm-gfx1151",
                arch="vit-l",
                precision="bf16",
                median_ms=14.0,
                active_watts=85.0,
            ),
            _sample_run(
                profile_id="strix-halo-395-128gb",
                backend="vulkan-wmma",
                arch="vit-l",
                precision="fp16",
                median_ms=13.0,
                active_watts=80.0,
            ),
            _sample_run(
                profile_id="strix-halo-395-128gb",
                backend="xdna2-aie2p",
                arch="vit-s",
                precision="bfp16ebs8",
                median_ms=6.5,
                active_watts=42.0,
            ),
        ]

        with tempfile.TemporaryDirectory() as td:
            json_out = Path(td) / "ome.json"
            sql_out = Path(td) / "ome.sql"
            md_out = Path(td) / "SCORECARD.md"

            payload = export_ome_json(runs, out_path=json_out)
            self.assertTrue(json_out.exists())
            parsed = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(len(parsed["hardware"]), 3)  # GB10 GPU, Strix GPU, Strix NPU
            self.assertEqual(len(parsed["model_hardware_compat"]), 4)
            for row in payload["model_hardware_compat"]:
                self.assertLessEqual(len(row["precision"]), 20)
                self.assertIn("parity_gate=PASS", row["notes"])

            sql_text = export_ome_sql(runs, out_path=sql_out)
            self.assertIn("INSERT INTO hardware", sql_text)
            self.assertIn("INSERT INTO model_hardware_compat", sql_text)
            self.assertIn("ON CONFLICT ON CONSTRAINT uq_model_hardware_precision", sql_text)

            md = render_markdown_report(runs, out_path=md_out)
            self.assertIn("dgx-spark-gb10-128gb", md)
            self.assertIn("strix-halo-395-128gb", md)
            self.assertIn("PASS", md)


if __name__ == "__main__":
    unittest.main()
