# SPDX-License-Identifier: Apache-2.0
"""Strict scorecard schema, hardware profiles, ViT roofline specs, and parity gates."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
import uuid

SCHEMA_VERSION = "unified128-scorecard/v1"

BACKEND_IDS: tuple[str, ...] = (
    "cuda-sm121a",
    "rocm-gfx1151",
    "vulkan-wmma",
    "xdna2-aie2p",
)


@dataclass(frozen=True)
class HardwareProfile:
    profile_id: str
    ome_slug: str
    ome_name: str
    hardware_type: str  # gpu, npu, apu, cpu
    manufacturer: str
    unified_memory_gb: int
    peak_bandwidth_gb_s: float
    default_arch_target: str


HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "dgx-spark-gb10-128gb": HardwareProfile(
        profile_id="dgx-spark-gb10-128gb",
        ome_slug="nvidia-dgx-spark-gb10-128gb",
        ome_name="NVIDIA DGX Spark (GB10 128GB)",
        hardware_type="gpu",
        manufacturer="NVIDIA",
        unified_memory_gb=128,
        peak_bandwidth_gb_s=273.0,
        default_arch_target="sm_121a",
    ),
    "strix-halo-395-128gb": HardwareProfile(
        profile_id="strix-halo-395-128gb",
        ome_slug="amd-strix-halo-395-128gb",
        ome_name="AMD Ryzen AI MAX+ 395 (Strix Halo 128GB)",
        hardware_type="gpu",
        manufacturer="AMD",
        unified_memory_gb=128,
        peak_bandwidth_gb_s=256.0,
        default_arch_target="gfx1151",
    ),
    "rtx-5060ti-16gb-dev": HardwareProfile(
        profile_id="rtx-5060ti-16gb-dev",
        ome_slug="nvidia-rtx-5060ti-16gb",
        ome_name="NVIDIA GeForce RTX 5060 Ti (16GB)",
        hardware_type="gpu",
        manufacturer="NVIDIA",
        unified_memory_gb=16,
        peak_bandwidth_gb_s=448.0,
        default_arch_target="sm_120",
    ),
}

_ARCH_PRESETS: dict[str, dict[str, Any]] = {
    "vit-s": {
        "model_id": "360-jepa/dinov3-vits16-erp",
        "hidden_size": 384,
        "intermediate_size": 1536,
        "num_layers": 12,
        "num_heads": 6,
        "gated_mlp": False,
    },
    "vit-b": {
        "model_id": "360-jepa/dinov3-vitb16-erp",
        "hidden_size": 768,
        "intermediate_size": 3072,
        "num_layers": 12,
        "num_heads": 12,
        "gated_mlp": False,
    },
    "vit-l": {
        "model_id": "360-jepa/dinov3-vitl16-erp",
        "hidden_size": 1024,
        "intermediate_size": 4096,
        "num_layers": 24,
        "num_heads": 16,
        "gated_mlp": False,
    },
    "6.7b": {
        "model_id": "facebook/dinov3-vit7b16-pretrain-lvd1689m",
        "hidden_size": 4096,
        "intermediate_size": 8192,
        "num_layers": 40,
        "num_heads": 32,
        "gated_mlp": True,
    },
}

_PRECISION_BYTES: dict[str, float] = {
    "fp32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "bfp16ebs8": 1.125,  # 8 x int8 mantissa + 1 shared 8-bit exponent per 8 values
    "nvfp4": 0.5625,  # 2 FP4 values/byte + 1 FP8 scale per 16 elements
    "int4": 0.5,
}


def estimate_vit_flops_and_bytes(
    arch: str,
    precision: str,
    batch_size: int = 1,
    tokens: int = 517,
    patch_size: int = 16,
    num_patches: int = 512,
) -> tuple[float, float, int]:
    """Compute theoretical FLOPs, bytes moved, and approximate parameter count.

    Uses 360-JEPA / DINOv3 planar 256x512 ERP geometry (1 CLS + 4 registers +
    16x32=512 patches = 517 tokens).
    """
    if arch not in _ARCH_PRESETS:
        raise ValueError(f"Unknown arch '{arch}'; expected one of {tuple(_ARCH_PRESETS)}")
    if precision not in _PRECISION_BYTES:
        raise ValueError(
            f"Unknown precision '{precision}'; expected one of {tuple(_PRECISION_BYTES)}"
        )

    spec = _ARCH_PRESETS[arch]
    d = spec["hidden_size"]
    inter = spec["intermediate_size"]
    layers = spec["num_layers"]
    mlp_mats = 3 if spec["gated_mlp"] else 2

    # Parameters: patch embed + per-block QKV/O + MLP + norms
    patch_params = num_patches * 0 + d * 3 * patch_size * patch_size + d
    attn_params = 4 * d * d + 3 * d  # Q/V/O bias, no K bias
    mlp_params = mlp_mats * d * inter + (inter + d)
    total_params = patch_params + layers * (attn_params + mlp_params + 4 * d)

    # FLOPs (2 * MACs)
    conv_flops = 2.0 * num_patches * d * (3 * patch_size * patch_size)
    attn_proj = 2.0 * (4.0 * tokens * d * d)
    sdpa = 2.0 * (2.0 * tokens * tokens * d)
    mlp_flops = 2.0 * (mlp_mats * tokens * d * inter)
    total_flops = float(batch_size) * (conv_flops + layers * (attn_proj + sdpa + mlp_flops))

    # Weight reads (1x per batch) + activation traffic (approx 2 bytes/elem read+write)
    w_bytes = total_params * _PRECISION_BYTES[precision]
    act_bytes = float(batch_size) * layers * tokens * (8 * d + 2 * inter) * 2.0
    total_bytes = float(w_bytes + act_bytes)
    return total_flops, total_bytes, int(total_params)


@dataclass
class HardwareMeta:
    profile_id: str
    device_name: str
    vendor: str
    unified_memory_gb: int
    backend: str
    arch_target: str
    driver_version: str = "unknown"
    kernel_version: str = "unknown"
    compiler_digest: str = "unknown"
    peak_bandwidth_gb_s: float = 0.0

    def validate(self) -> None:
        if self.profile_id not in HARDWARE_PROFILES:
            raise ValueError(
                f"Unknown hardware profile_id '{self.profile_id}'; "
                f"expected one of {tuple(HARDWARE_PROFILES)}"
            )
        if self.backend not in BACKEND_IDS:
            raise ValueError(
                f"Unknown backend '{self.backend}'; expected one of {BACKEND_IDS}"
            )
        if self.unified_memory_gb <= 0:
            raise ValueError("unified_memory_gb must be positive")


@dataclass
class ModelSpec:
    arch: str
    model_id: str
    precision: str
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    tokens: int
    flops_per_task: float
    bytes_moved_per_task: float
    min_vram_gb: int
    batch_size: int = 1

    def validate(self) -> None:
        if self.arch not in _ARCH_PRESETS:
            raise ValueError(f"Unknown arch '{self.arch}'")
        if self.precision not in _PRECISION_BYTES:
            raise ValueError(f"Unknown precision '{self.precision}'")
        if self.flops_per_task <= 0 or self.bytes_moved_per_task <= 0:
            raise ValueError("flops_per_task and bytes_moved_per_task must be > 0")
        if self.min_vram_gb <= 0:
            raise ValueError("min_vram_gb must be >= 1")


MODEL_SPECS = tuple(_ARCH_PRESETS.keys())


def make_model_spec(arch: str, precision: str, batch_size: int = 1) -> ModelSpec:
    preset = _ARCH_PRESETS[arch]
    flops, bytes_moved, total_params = estimate_vit_flops_and_bytes(
        arch=arch, precision=precision, batch_size=batch_size
    )
    weight_gb = (total_params * _PRECISION_BYTES[precision]) / (1024.0**3)
    min_vram_gb = max(1, int(round(weight_gb * 1.5 + 0.5)))
    return ModelSpec(
        arch=arch,
        model_id=preset["model_id"],
        precision=precision,
        hidden_size=preset["hidden_size"],
        intermediate_size=preset["intermediate_size"],
        num_layers=preset["num_layers"],
        num_heads=preset["num_heads"],
        tokens=517,
        flops_per_task=flops,
        bytes_moved_per_task=bytes_moved,
        min_vram_gb=min_vram_gb,
        batch_size=batch_size,
    )


@dataclass
class AccuracyGate:
    max_abs_err: float
    rmse: float
    cosine_sim: float
    passed_gate: bool
    min_cosine_sim: float = 0.995
    max_allowed_abs_err: float = 0.5
    rotated_miou: float | None = None
    depth_delta1: float | None = None

    def validate(self) -> None:
        if self.max_abs_err < 0 or self.rmse < 0:
            raise ValueError("Error metrics must be non-negative")
        if not (-1.0001 <= self.cosine_sim <= 1.0001):
            raise ValueError(f"cosine_sim out of [-1, 1]: {self.cosine_sim}")


def evaluate_parity_gate(
    *,
    max_abs_err: float,
    rmse: float,
    cosine_sim: float,
    min_cosine_sim: float = 0.995,
    max_allowed_abs_err: float = 0.5,
    rotated_miou: float | None = None,
    depth_delta1: float | None = None,
) -> AccuracyGate:
    passed = (cosine_sim >= min_cosine_sim) and (max_abs_err <= max_allowed_abs_err)
    return AccuracyGate(
        max_abs_err=round(float(max_abs_err), 8),
        rmse=round(float(rmse), 8),
        cosine_sim=round(float(cosine_sim), 6),
        passed_gate=bool(passed),
        min_cosine_sim=min_cosine_sim,
        max_allowed_abs_err=max_allowed_abs_err,
        rotated_miou=rotated_miou,
        depth_delta1=depth_delta1,
    )


@dataclass
class RooflineMetrics:
    median_ms: float
    p95_ms: float
    throughput_per_sec: float
    idle_watts: float | None
    active_package_watts: float | None
    joules_per_task: float | None
    effective_tflops: float
    arithmetic_intensity_flops_per_byte: float
    iters: int = 10
    warmup: int = 2

    def validate(self) -> None:
        if self.median_ms <= 0 or self.p95_ms <= 0:
            raise ValueError("Latency metrics must be > 0")
        if self.throughput_per_sec <= 0:
            raise ValueError("throughput_per_sec must be > 0")
        if self.effective_tflops < 0 or self.arithmetic_intensity_flops_per_byte <= 0:
            raise ValueError("Invalid roofline metrics")


def compute_roofline(
    *,
    median_ms: float,
    p95_ms: float,
    model_spec: ModelSpec,
    idle_watts: float | None = None,
    active_package_watts: float | None = None,
    iters: int = 10,
    warmup: int = 2,
) -> RooflineMetrics:
    sec_per_task = median_ms / 1000.0
    throughput = (model_spec.batch_size / sec_per_task) if sec_per_task > 0 else 0.0
    eff_tflops = (model_spec.flops_per_task / sec_per_task) / 1e12
    ai = model_spec.flops_per_task / model_spec.bytes_moved_per_task
    joules = (
        round(active_package_watts * (sec_per_task / model_spec.batch_size), 6)
        if active_package_watts is not None
        else None
    )
    return RooflineMetrics(
        median_ms=round(float(median_ms), 4),
        p95_ms=round(float(p95_ms), 4),
        throughput_per_sec=round(float(throughput), 4),
        idle_watts=round(float(idle_watts), 3) if idle_watts is not None else None,
        active_package_watts=(
            round(float(active_package_watts), 3)
            if active_package_watts is not None
            else None
        ),
        joules_per_task=joules,
        effective_tflops=round(float(eff_tflops), 4),
        arithmetic_intensity_flops_per_byte=round(float(ai), 2),
        iters=iters,
        warmup=warmup,
    )


@dataclass
class ScorecardRun:
    hardware: HardwareMeta
    model: ModelSpec
    accuracy: AccuracyGate
    roofline: RooflineMetrics
    schema_version: str = SCHEMA_VERSION
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    notes: str = ""
    known_issues: str = ""

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported schema_version '{self.schema_version}'")
        self.hardware.validate()
        self.model.validate()
        self.accuracy.validate()
        self.roofline.validate()

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent) + "\n"

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json(), encoding="utf-8")
        return p

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScorecardRun":
        run = cls(
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            run_id=data["run_id"],
            timestamp_utc=data["timestamp_utc"],
            hardware=HardwareMeta(**data["hardware"]),
            model=ModelSpec(**data["model"]),
            accuracy=AccuracyGate(**data["accuracy"]),
            roofline=RooflineMetrics(**data["roofline"]),
            notes=data.get("notes", ""),
            known_issues=data.get("known_issues", ""),
        )
        run.validate()
        return run

    @classmethod
    def load(cls, path: str | Path) -> "ScorecardRun":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
