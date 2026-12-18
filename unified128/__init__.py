# SPDX-License-Identifier: Apache-2.0
"""unified128: Cross-vendor 128 GB Unified-Memory Scorecard & OME Hardware-Compat Suite."""

from unified128.ome_export import export_ome_json, export_ome_sql
from unified128.report import render_markdown_report
from unified128.schema import (
    BACKEND_IDS,
    HARDWARE_PROFILES,
    MODEL_SPECS,
    SCHEMA_VERSION,
    AccuracyGate,
    HardwareMeta,
    ModelSpec,
    RooflineMetrics,
    ScorecardRun,
    compute_roofline,
    evaluate_parity_gate,
    make_model_spec,
)

__all__ = [
    "BACKEND_IDS",
    "HARDWARE_PROFILES",
    "MODEL_SPECS",
    "SCHEMA_VERSION",
    "AccuracyGate",
    "HardwareMeta",
    "ModelSpec",
    "RooflineMetrics",
    "ScorecardRun",
    "compute_roofline",
    "evaluate_parity_gate",
    "export_ome_json",
    "export_ome_sql",
    "make_model_spec",
    "render_markdown_report",
]
