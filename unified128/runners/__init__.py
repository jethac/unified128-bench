# SPDX-License-Identifier: Apache-2.0
"""Backend runners for unified128-bench."""

from unified128.runners.base import BackendRunner, RunRequest, compute_parity_metrics
from unified128.runners.cuda_runner import CudaSm121aRunner
from unified128.runners.rocm_runner import RocmGfx1151Runner
from unified128.runners.vulkan_runner import VulkanWmmaRunner
from unified128.runners.xdna2_runner import Xdna2Aie2pRunner

RUNNERS: dict[str, type[BackendRunner]] = {
    "cuda-sm121a": CudaSm121aRunner,
    "rocm-gfx1151": RocmGfx1151Runner,
    "vulkan-wmma": VulkanWmmaRunner,
    "xdna2-aie2p": Xdna2Aie2pRunner,
}

__all__ = [
    "RUNNERS",
    "BackendRunner",
    "CudaSm121aRunner",
    "RocmGfx1151Runner",
    "RunRequest",
    "VulkanWmmaRunner",
    "Xdna2Aie2pRunner",
    "compute_parity_metrics",
]
