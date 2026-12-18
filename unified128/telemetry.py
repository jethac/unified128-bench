# SPDX-License-Identifier: Apache-2.0
"""Cross-vendor power & utilization telemetry samplers (NVIDIA NVML/smi & AMD amdgpu PPT)."""

from __future__ import annotations

import glob
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import threading
import time
from typing import Any, Protocol


class PowerSampler(Protocol):
    name: str

    def sample(self) -> dict[str, Any]:
        ...


def _read_text(path: str | Path) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _read_float(path: str | Path) -> float | None:
    txt = _read_text(path)
    if txt is None:
        return None
    try:
        return float(txt)
    except ValueError:
        return None


def _read_int(path: str | Path) -> int | None:
    txt = _read_text(path)
    if txt is None:
        return None
    try:
        return int(txt)
    except ValueError:
        return None


class NvmlPowerSampler:
    """NVIDIA GPU power & utilization sampler via NVML (`pynvml`) or `nvidia-smi`."""

    name = "nvidia-nvml"

    def __init__(self, device_index: int = 0) -> None:
        self.device_index = device_index
        self._nvml = None
        self._handle = None
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            self._nvml = pynvml
        except Exception:
            self._nvml = None
            self._handle = None

        self._has_smi = shutil.which("nvidia-smi") is not None

    @property
    def available(self) -> bool:
        return self._handle is not None or self._has_smi

    def sample(self) -> dict[str, Any]:
        out: dict[str, Any] = {"t": time.time(), "source": self.name}
        if self._nvml is not None and self._handle is not None:
            try:
                mw = self._nvml.nvmlDeviceGetPowerUsage(self._handle)
                util = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
                out["watts"] = round(mw / 1000.0, 2)
                out["gpu_busy"] = int(util.gpu)
                return out
            except Exception:
                pass

        if self._has_smi:
            try:
                res = subprocess.run(
                    [
                        "nvidia-smi",
                        f"--id={self.device_index}",
                        "--query-gpu=power.draw,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                    check=False,
                )
                if res.returncode == 0 and res.stdout.strip():
                    parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
                    if parts[0] not in ("", "N/A", "[N/A]"):
                        out["watts"] = round(float(parts[0]), 2)
                    if len(parts) > 1 and parts[1] not in ("", "N/A", "[N/A]"):
                        out["gpu_busy"] = int(float(parts[1]))
                    out["source"] = "nvidia-smi"
                    return out
            except Exception:
                pass

        out["watts"] = None
        return out

    def close(self) -> None:
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml = None
            self._handle = None


def _find_amdgpu_hwmon(hwmon_glob: str = "/sys/class/hwmon/hwmon*") -> str | None:
    for d in sorted(glob.glob(hwmon_glob)):
        if _read_text(os.path.join(d, "name")) == "amdgpu":
            return d
    return None


def _read_cpu_times(proc_stat: str = "/proc/stat") -> tuple[int, int] | None:
    txt = _read_text(proc_stat)
    if not txt:
        return None
    parts = txt.splitlines()[0].split()[1:]
    if len(parts) < 5:
        return None
    vals = [int(x) for x in parts]
    idle = vals[3] + vals[4]
    return sum(vals) - idle, sum(vals)


class AmdgpuSysfsSampler:
    """AMD Strix Halo `amdgpu` hwmon PPT package-power sampler (`d1-rocm` methodology).

    Reads `power1_input` / `power1_average` (microwatts -> Watts) covering CPU +
    Radeon 8060S GPU + XDNA2 NPU + SoC, plus `gpu_busy_percent`, `/proc/stat`,
    and XDNA2 `/sys/class/accel/accel0/device/power/runtime_active_time`.
    """

    name = "amdgpu-ppt-sysfs"

    def __init__(
        self,
        *,
        hwmon_dir: str | None = None,
        hwmon_glob: str = "/sys/class/hwmon/hwmon*",
        drm_glob: str = "/sys/class/drm/card*/device",
        npu_power_dir: str = "/sys/class/accel/accel0/device/power",
        proc_stat_path: str = "/proc/stat",
    ) -> None:
        self.hwmon_dir = hwmon_dir if hwmon_dir is not None else _find_amdgpu_hwmon(hwmon_glob)
        self.drm_dir = next(
            (
                d
                for d in sorted(glob.glob(drm_glob))
                if os.path.exists(os.path.join(d, "gpu_busy_percent"))
            ),
            None,
        )
        self.npu_power_dir = npu_power_dir if os.path.exists(npu_power_dir) else None
        self.proc_stat_path = proc_stat_path
        self._prev_cpu = _read_cpu_times(proc_stat_path)
        self._prev_npu = (
            _read_float(os.path.join(self.npu_power_dir, "runtime_active_time"))
            if self.npu_power_dir
            else None,
            time.monotonic(),
        )

    @property
    def available(self) -> bool:
        return self.hwmon_dir is not None

    def sample(self) -> dict[str, Any]:
        out: dict[str, Any] = {"t": time.time(), "source": self.name}
        if self.hwmon_dir:
            uw = _read_float(os.path.join(self.hwmon_dir, "power1_input"))
            if uw is None:
                uw = _read_float(os.path.join(self.hwmon_dir, "power1_average"))
            out["watts"] = round(uw / 1e6, 2) if uw is not None else None
        else:
            out["watts"] = None

        if self.drm_dir:
            out["gpu_busy"] = _read_int(os.path.join(self.drm_dir, "gpu_busy_percent"))

        cpu_now = _read_cpu_times(self.proc_stat_path)
        if cpu_now is not None and self._prev_cpu is not None:
            db = cpu_now[0] - self._prev_cpu[0]
            dt = cpu_now[1] - self._prev_cpu[1]
            out["cpu_busy"] = round(100.0 * db / dt, 1) if dt > 0 else None
        self._prev_cpu = cpu_now

        if self.npu_power_dir:
            active_ms = _read_float(os.path.join(self.npu_power_dir, "runtime_active_time"))
            now = time.monotonic()
            prev_ms, then = self._prev_npu
            if active_ms is not None and prev_ms is not None and now > then:
                out["npu_active"] = round(
                    min(100.0, 100.0 * (active_ms - prev_ms) / 1000.0 / (now - then)), 1
                )
            self._prev_npu = (active_ms, now)
            out["npu_state"] = _read_text(os.path.join(self.npu_power_dir, "runtime_status"))

        return out


class NullPowerSampler:
    name = "none"

    @property
    def available(self) -> bool:
        return False

    def sample(self) -> dict[str, Any]:
        return {"t": time.time(), "source": self.name, "watts": None}


def auto_select_power_sampler(prefer_vendor: str | None = None) -> PowerSampler:
    """Select the best available hardware power sampler."""
    if prefer_vendor and prefer_vendor.lower() == "amd":
        amd = AmdgpuSysfsSampler()
        if amd.available:
            return amd
    nv = NvmlPowerSampler()
    if nv.available and (prefer_vendor is None or prefer_vendor.lower() == "nvidia"):
        return nv
    amd = AmdgpuSysfsSampler()
    if amd.available:
        return amd
    if nv.available:
        return nv
    return NullPowerSampler()


class PowerMeter:
    """Background polling power meter matching `d1rocm.power.Meter`."""

    def __init__(self, sampler: PowerSampler, interval_s: float = 0.1) -> None:
        self.sampler = sampler
        self.interval_s = interval_s
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "PowerMeter":
        # Take an initial sample immediately so very short runs still have telemetry.
        self.samples.append(self.sampler.sample())

        def _loop() -> None:
            while not self._stop.wait(self.interval_s):
                self.samples.append(self.sampler.sample())

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.samples.append(self.sampler.sample())

    def summary(self) -> dict[str, Any]:
        def _stat(key: str) -> dict[str, float] | None:
            vals = [float(s[key]) for s in self.samples if s.get(key) is not None]
            if not vals:
                return None
            return {
                "mean": round(statistics.fmean(vals), 3),
                "median": round(statistics.median(vals), 3),
                "min": round(min(vals), 3),
                "max": round(max(vals), 3),
            }

        return {
            "source": getattr(self.sampler, "name", "unknown"),
            "samples": len(self.samples),
            "watts": _stat("watts"),
            "gpu_busy": _stat("gpu_busy"),
            "cpu_busy": _stat("cpu_busy"),
            "npu_active": _stat("npu_active"),
        }


def measure_idle_watts(
    sampler: PowerSampler, duration_s: float = 1.0, interval_s: float = 0.1
) -> float | None:
    """Measure baseline idle watts while sleeping."""
    with PowerMeter(sampler, interval_s=interval_s) as meter:
        time.sleep(duration_s)
    watts = meter.summary().get("watts")
    return watts["median"] if watts else None
