"""Per-process VRAM budgeting, NVML memory tracking, and reproducible run logging."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _get_git_stamp(cwd: Path | None = None) -> dict[str, Any]:
    git_path = shutil.which("git")
    if not git_path:
        return {"git_commit": None, "git_dirty": None}
    repo_dir = cwd or Path.cwd()
    head = subprocess.run(
        [git_path, "rev-parse", "HEAD"],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    if head.returncode != 0:
        return {"git_commit": None, "git_dirty": None}
    status = subprocess.run(
        [git_path, "status", "--porcelain"],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "git_commit": head.stdout.strip(),
        "git_dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
    }


def enforce_vram_budget(budget_gb: float, device: int = 0) -> float:
    """Cap PyTorch CUDA allocations for the current process to budget_gb (GiB).

    Returns the applied fraction of total device VRAM.
    """
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; cannot enforce VRAM budget.")
    total_bytes = torch.cuda.get_device_properties(device).total_memory
    budget_bytes = budget_gb * (1024**3)
    fraction = min(max(budget_bytes / total_bytes, 0.01), 1.0)
    torch.cuda.set_per_process_memory_fraction(fraction, device=device)
    return fraction


def get_process_vram_mb(pid: int | None = None, device: int = 0) -> float | None:
    """Return GPU memory (MiB) used exclusively by the given PID via NVML.

    Falls back to None if NVML is unavailable or the PID holds no CUDA context.
    """
    target_pid = os.getpid() if pid is None else pid
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(device)
            procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
            for p in procs:
                if p.pid == target_pid and getattr(p, "usedGpuMemory", None) is not None:
                    return round(p.usedGpuMemory / (1024**2), 2)
            return 0.0
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001
        return None


class ResourceTracker:
    """Context manager measuring wall time, peak PyTorch VRAM, and per-PID NVML VRAM."""

    def __init__(self, device: int = 0, reset_peak: bool = True) -> None:
        self.device = device
        self.reset_peak = reset_peak
        self._start_time = 0.0
        self.metrics: dict[str, Any] = {}

    def __enter__(self) -> "ResourceTracker":
        try:
            import torch

            self._has_cuda = torch.cuda.is_available()
            if self._has_cuda:
                torch.cuda.synchronize(self.device)
                if self.reset_peak:
                    torch.cuda.reset_peak_memory_stats(self.device)
        except ImportError:
            self._has_cuda = False
        self._nvml_start = get_process_vram_mb(device=self.device)
        self._start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        elapsed_ms = (time.perf_counter() - self._start_time) * 1000.0
        peak_alloc_mb: float | None = None
        peak_reserved_mb: float | None = None
        if self._has_cuda:
            import torch

            torch.cuda.synchronize(self.device)
            peak_alloc_mb = round(
                torch.cuda.max_memory_allocated(self.device) / (1024**2), 2
            )
            peak_reserved_mb = round(
                torch.cuda.max_memory_reserved(self.device) / (1024**2), 2
            )
        nvml_end = get_process_vram_mb(device=self.device)
        self.metrics = {
            "elapsed_ms": round(elapsed_ms, 3),
            "peak_torch_allocated_mb": peak_alloc_mb,
            "peak_torch_reserved_mb": peak_reserved_mb,
            "process_nvml_start_mb": self._nvml_start,
            "process_nvml_end_mb": nvml_end,
            "pid": os.getpid(),
        }


def build_env_stamp(cwd: Path | None = None) -> dict[str, Any]:
    """Build a reproducibility metadata stamp for JSON logs."""
    stamp: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "os": platform.platform(),
        **_get_git_stamp(cwd=cwd),
    }
    try:
        import torch

        stamp["torch_version"] = torch.__version__
        stamp["cuda_version"] = torch.version.cuda
        stamp["gpu_name"] = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        )
    except ImportError:
        stamp["torch_version"] = None
        stamp["cuda_version"] = None
        stamp["gpu_name"] = None
    return stamp


def save_run_log(path: Path, payload: dict[str, Any], cwd: Path | None = None) -> Path:
    """Persist an experiment or audit log JSON stamped with git and runtime metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "_meta": build_env_stamp(cwd=cwd),
        **payload,
    }
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
