# SPDX-License-Identifier: Apache-2.0
"""CLI entrypoint for `unified128`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from unified128.ome_export import export_ome_json, export_ome_sql
from unified128.report import render_markdown_report
from unified128.runners import RUNNERS, RunRequest, VulkanWmmaRunner, Xdna2Aie2pRunner
from unified128.schema import BACKEND_IDS, HARDWARE_PROFILES, MODEL_SPECS, ScorecardRun


def _load_runs(inputs: list[str]) -> list[ScorecardRun]:
    runs: list[ScorecardRun] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            for child in sorted(p.glob("*.json")):
                data = json.loads(child.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "schema_version" in data:
                    runs.append(ScorecardRun.from_dict(data))
        else:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, list):
                runs.extend(
                    ScorecardRun.from_dict(item)
                    for item in data
                    if isinstance(item, dict) and "schema_version" in item
                )
            elif isinstance(data, dict) and "schema_version" in data:
                runs.append(ScorecardRun.from_dict(data))
    if not runs:
        raise ValueError("No valid ScorecardRun JSON files found in inputs")
    return runs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="unified128",
        description="Cross-vendor 128GB Unified-Memory Scorecard & OME Hardware-Compat Suite",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="Show hardware profiles and local backend availability")

    p_run = sub.add_parser("run", help="Run a live benchmark and emit a ScorecardRun JSON")
    p_run.add_argument("--backend", required=True, choices=BACKEND_IDS)
    p_run.add_argument("--arch", default="vit-s", choices=MODEL_SPECS)
    p_run.add_argument("--precision", default="bf16")
    p_run.add_argument("--iters", type=int, default=10)
    p_run.add_argument("--warmup", type=int, default=2)
    p_run.add_argument("--batch-size", type=int, default=1)
    p_run.add_argument("--compile", action="store_true")
    p_run.add_argument("--profile", default=None, choices=tuple(HARDWARE_PROFILES))
    p_run.add_argument("--measure-idle", action="store_true")
    p_run.add_argument("--idle-seconds", type=float, default=0.5)
    p_run.add_argument("--repo-path", default=None)
    p_run.add_argument("--binary-path", default=None)
    p_run.add_argument("--out", default=None, help="Output ScorecardRun JSON path")

    p_ing = sub.add_parser(
        "ingest",
        help="Convert raw jepa360-cli or xdna2 bench_vit JSON into a ScorecardRun JSON",
    )
    p_ing.add_argument("--kind", required=True, choices=("vulkan-wmma", "xdna2-aie2p"))
    p_ing.add_argument("--input", required=True)
    p_ing.add_argument("--profile", default=None, choices=tuple(HARDWARE_PROFILES))
    p_ing.add_argument("--idle-watts", type=float, default=None)
    p_ing.add_argument("--active-watts", type=float, default=None)
    p_ing.add_argument("--out", required=True)

    p_ome = sub.add_parser("export-ome", help="Export ScorecardRun JSONs to OME JSON/SQL")
    p_ome.add_argument("inputs", nargs="+")
    p_ome.add_argument("--json-out", default=None)
    p_ome.add_argument("--sql-out", default=None)

    p_rep = sub.add_parser("report", help="Render Markdown comparison table")
    p_rep.add_argument("inputs", nargs="+")
    p_rep.add_argument("--out", default=None)

    args = ap.parse_args(argv)

    if args.cmd == "info":
        print("Profiles:", ", ".join(HARDWARE_PROFILES))
        for bid, cls in RUNNERS.items():
            ok, msg = cls().is_available()
            status = "AVAILABLE" if ok else "UNAVAILABLE"
            print(f"  {bid:<14s} [{status}] {msg}")
        return 0

    if args.cmd == "run":
        runner = RUNNERS[args.backend]()
        req = RunRequest(
            arch=args.arch,
            precision=args.precision,
            iters=args.iters,
            warmup=args.warmup,
            batch_size=args.batch_size,
            use_compile=args.compile,
            profile_id=args.profile,
            repo_path=args.repo_path,
            binary_path=args.binary_path,
            measure_idle=args.measure_idle,
            idle_seconds=args.idle_seconds,
        )
        run = runner.run(req)
        if args.out:
            run.save(args.out)
        print(run.to_json(), end="")
        return 0

    if args.cmd == "ingest":
        raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
        if args.kind == "vulkan-wmma":
            run = VulkanWmmaRunner.from_jepa360_json(
                raw,
                profile_id=args.profile,
                idle_watts=args.idle_watts,
                active_package_watts=args.active_watts,
            )
        else:
            entry = raw["results"][0] if "results" in raw else raw
            run = Xdna2Aie2pRunner.from_xdna2_json(
                entry,
                profile_id=args.profile,
                idle_watts=args.idle_watts,
                active_package_watts=args.active_watts,
            )
        run.save(args.out)
        print(run.to_json(), end="")
        return 0

    if args.cmd == "export-ome":
        runs = _load_runs(args.inputs)
        payload = export_ome_json(runs, out_path=args.json_out)
        if args.sql_out:
            export_ome_sql(runs, out_path=args.sql_out)
        if not args.json_out and not args.sql_out:
            print(json.dumps(payload, indent=2))
        return 0

    if args.cmd == "report":
        runs = _load_runs(args.inputs)
        md = render_markdown_report(runs, out_path=args.out)
        if not args.out:
            print(md, end="")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
