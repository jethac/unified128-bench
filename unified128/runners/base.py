# SPDX-License-Identifier: Apache-2.0
"""Shared runner abstractions and pure-PyTorch 360-JEPA / DINOv3 golden reference."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import math
import platform
from typing import Any

from unified128.schema import (
    HARDWARE_PROFILES,
    HardwareMeta,
    ModelSpec,
    ScorecardRun,
    _ARCH_PRESETS,
)


@dataclass
class RunRequest:
    arch: str = "vit-s"
    precision: str = "bf16"
    iters: int = 10
    warmup: int = 2
    batch_size: int = 1
    use_compile: bool = False
    profile_id: str | None = None
    repo_path: str | None = None
    binary_path: str | None = None
    measure_idle: bool = False
    idle_seconds: float = 0.5
    rotated_miou: float | None = None
    depth_delta1: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def percentile(sorted_values: list[float], p: float) -> float:
    if not sorted_values:
        return 0.0
    idx = round((len(sorted_values) - 1) * p)
    idx = max(0, min(len(sorted_values) - 1, idx))
    return float(sorted_values[idx])


def compute_parity_metrics(ref: Any, test: Any) -> tuple[float, float, float]:
    """Compute (max_abs_err, rmse, cosine_sim) between two torch tensors."""
    import torch
    import torch.nn.functional as F

    ref_f = ref.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    test_f = test.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    diff = ref_f - test_f
    max_abs_err = float(diff.abs().max().item())
    rmse = float(torch.sqrt(torch.mean(diff * diff)).item())
    cos = float(F.cosine_similarity(ref_f.unsqueeze(0), test_f.unsqueeze(0)).item())
    return max_abs_err, rmse, cos


def build_planar_vit_reference(
    arch: str,
    *,
    num_layers_override: int | None = None,
    hidden_size_override: int | None = None,
    num_heads_override: int | None = None,
):
    """Build a self-contained DINOv3 / 360-JEPA Planar ViT encoder matching ERP specs.

    Architecture matches `360-JEPA`:
    - `256x512` ERP input, `patch_size=16` -> `16x32 = 512` patches
    - `1` CLS + `4` register tokens + `512` patch tokens = `517` tokens
    - 2D axial RoPE (`theta=100.0`) on patch tokens only
    - `Q/V` bias, no `K` bias, `LayerScale`, `GELU` MLP (or SwiGLU for `6.7b`)
    """
    import torch
    from torch import nn
    from torch.nn import functional as F

    spec = _ARCH_PRESETS[arch]
    hidden_size = hidden_size_override or spec["hidden_size"]
    num_heads = num_heads_override or spec["num_heads"]
    num_layers = num_layers_override or spec["num_layers"]
    intermediate_size = (
        hidden_size * 4 if hidden_size_override else spec["intermediate_size"]
    )
    gated_mlp = bool(spec["gated_mlp"])

    class LayerScale(nn.Module):
        def __init__(self, dim: int, init_value: float = 1.0) -> None:
            super().__init__()
            self.lambda1 = nn.Parameter(torch.full((dim,), init_value))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.lambda1

    class Attention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_heads = num_heads
            self.head_dim = hidden_size // num_heads
            self.q_proj = nn.Linear(hidden_size, hidden_size, bias=True)
            self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.v_proj = nn.Linear(hidden_size, hidden_size, bias=True)
            self.o_proj = nn.Linear(hidden_size, hidden_size, bias=True)

        def forward(
            self,
            x: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            prefix: int,
        ) -> torch.Tensor:
            b, n, c = x.shape
            q = self.q_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)

            # Apply 2D axial RoPE to patch tokens only (skip CLS + registers)
            q_pre, q_pat = q[:, :, :prefix], q[:, :, prefix:]
            k_pre, k_pat = k[:, :, :prefix], k[:, :, prefix:]

            def _rot(t: torch.Tensor) -> torch.Tensor:
                t1, t2 = t.chunk(2, dim=-1)
                return torch.cat((-t2, t1), dim=-1)

            q_pat = q_pat * cos + _rot(q_pat) * sin
            k_pat = k_pat * cos + _rot(k_pat) * sin
            q = torch.cat((q_pre, q_pat), dim=2)
            k = torch.cat((k_pre, k_pat), dim=2)

            y = F.scaled_dot_product_attention(q, k, v)
            y = y.transpose(1, 2).contiguous().view(b, n, c)
            return self.o_proj(y)

    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(hidden_size, eps=1e-5)
            self.attn = Attention()
            self.ls1 = LayerScale(hidden_size, 1.0)
            self.norm2 = nn.LayerNorm(hidden_size, eps=1e-5)
            self.gated = gated_mlp
            if gated_mlp:
                self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=True)
                self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=True)
                self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=True)
            else:
                self.fc1 = nn.Linear(hidden_size, intermediate_size, bias=True)
                self.fc2 = nn.Linear(intermediate_size, hidden_size, bias=True)
            self.ls2 = LayerScale(hidden_size, 1.0)

        def forward(
            self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, prefix: int
        ) -> torch.Tensor:
            x = x + self.ls1(self.attn(self.norm1(x), cos, sin, prefix))
            h = self.norm2(x)
            if self.gated:
                h = F.silu(self.gate_proj(h)) * self.up_proj(h)
                h = self.down_proj(h)
            else:
                h = self.fc2(F.gelu(self.fc1(h)))
            return x + self.ls2(h)

    class PlanarViT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.patch_embed = nn.Conv2d(3, hidden_size, kernel_size=16, stride=16)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
            self.reg_tokens = nn.Parameter(torch.zeros(1, 4, hidden_size))
            self.prefix = 5
            self.blocks = nn.ModuleList([Block() for _ in range(num_layers)])
            self.norm = nn.LayerNorm(hidden_size, eps=1e-5)

            # Precompute 2D axial RoPE frequencies for 16x32 patches
            head_dim = hidden_size // num_heads
            half_dim = head_dim // 2
            inv_freq = 1.0 / (
                100.0 ** (torch.arange(0, half_dim, 2, dtype=torch.float32) / half_dim)
            )
            gy = torch.linspace(-1.0, 1.0, 16)
            gx = torch.linspace(-1.0, 1.0, 32)
            yy, xx = torch.meshgrid(gy, gx, indexing="ij")
            coords = torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=-1)  # [512, 2]
            angles = coords.unsqueeze(-1) * inv_freq.view(1, 1, -1)  # [512, 2, half_dim/2]
            angles = angles.reshape(512, -1)
            emb = torch.cat((angles, angles), dim=-1)
            if emb.shape[-1] < head_dim:
                emb = F.pad(emb, (0, head_dim - emb.shape[-1]))
            self.register_buffer("rope_cos", emb.cos().view(1, 1, 512, head_dim))
            self.register_buffer("rope_sin", emb.sin().view(1, 1, 512, head_dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            patches = self.patch_embed(x).flatten(2).transpose(1, 2)
            b = patches.shape[0]
            prefix_toks = torch.cat(
                (self.cls_token.expand(b, -1, -1), self.reg_tokens.expand(b, -1, -1)),
                dim=1,
            )
            h = torch.cat((prefix_toks, patches), dim=1)
            cos = self.rope_cos.to(dtype=h.dtype)
            sin = self.rope_sin.to(dtype=h.dtype)
            for blk in self.blocks:
                h = blk(h, cos, sin, self.prefix)
            return self.norm(h)[:, self.prefix :]

    torch.manual_seed(42)
    return PlanarViT().eval()


class BackendRunner(ABC):
    backend_id: str

    @abstractmethod
    def is_available(self) -> tuple[bool, str]:
        ...

    @abstractmethod
    def run(self, req: RunRequest) -> ScorecardRun:
        ...

    @staticmethod
    def kernel_release() -> str:
        return platform.release()

    @staticmethod
    def profile_meta(
        profile_id: str,
        *,
        backend: str,
        device_name: str,
        arch_target: str,
        driver_version: str,
        compiler_digest: str,
    ) -> HardwareMeta:
        prof = HARDWARE_PROFILES[profile_id]
        return HardwareMeta(
            profile_id=prof.profile_id,
            device_name=device_name or prof.ome_name,
            vendor=prof.manufacturer,
            unified_memory_gb=prof.unified_memory_gb,
            peak_bandwidth_gb_s=prof.peak_bandwidth_gb_s,
            backend=backend,
            arch_target=arch_target,
            driver_version=driver_version,
            kernel_version=platform.release(),
            compiler_digest=compiler_digest,
        )
