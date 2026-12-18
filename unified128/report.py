# SPDX-License-Identifier: Apache-2.0
"""Markdown scorecard comparison report generator."""

from __future__ import annotations

from pathlib import Path

from unified128.schema import ScorecardRun


def _fmt_opt(val: float | None, fmt: str = ".2f", fallback: str = "-") -> str:
    if val is None:
        return fallback
    return format(val, fmt)


def render_markdown_report(
    runs: list[ScorecardRun],
    *,
    title: str = "128 GB Unified-Memory Cross-Vendor Scorecard (`unified128-bench`)",
    out_path: str | Path | None = None,
) -> str:
    lines = [
        f"# {title}",
        "",
        "| Hardware Profile | Backend (`arch_target`) | Model (`precision`) | Median (ms) | p95 (ms) | Panos/s | Eff. TFLOP/s | AI (FLOP/B) | Watts (Idle / Active) | Joules/Task | Cosine Sim | Max Abs Err | Gate |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in runs:
        r.validate()
        watts_str = (
            f"{_fmt_opt(r.roofline.idle_watts, '.1f')} / "
            f"{_fmt_opt(r.roofline.active_package_watts, '.1f')}"
        )
        gate_str = "PASS" if r.accuracy.passed_gate else "FAIL"
        lines.append(
            f"| {r.hardware.profile_id} | {r.hardware.backend} (`{r.hardware.arch_target}`) | "
            f"{r.model.arch} (`{r.model.precision}`) | "
            f"{r.roofline.median_ms:.3f} | {r.roofline.p95_ms:.3f} | "
            f"{r.roofline.throughput_per_sec:.2f} | {r.roofline.effective_tflops:.4f} | "
            f"{r.roofline.arithmetic_intensity_flops_per_byte:.1f} | "
            f"{watts_str} | {_fmt_opt(r.roofline.joules_per_task, '.4f')} | "
            f"{r.accuracy.cosine_sim:.6f} | {r.accuracy.max_abs_err:.4e} | {gate_str} |"
        )
    lines.append("")
    md = "\n".join(lines)
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")
    return md
