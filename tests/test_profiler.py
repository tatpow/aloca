"""Smoke tests for ResourceTracker, per-PID NVML memory query, and save_run_log."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from src.profiling.resources import ResourceTracker, get_process_vram_mb, save_run_log


def test_resource_tracker_live_cuda() -> None:
    assert torch.cuda.is_available()
    with ResourceTracker(device=0) as tr:
        x = torch.randn((1024, 1024), device="cuda", dtype=torch.bfloat16)
        _ = (x @ x).sum().item()
        del x
    assert tr.metrics["elapsed_ms"] > 0
    assert tr.metrics["peak_torch_allocated_mb"] is not None
    assert tr.metrics["peak_torch_allocated_mb"] > 0
    nvml_mb = get_process_vram_mb(device=0)
    assert nvml_mb is None or nvml_mb >= 0.0


def test_save_run_log_stamps_metadata(tmp_path: Path) -> None:
    out = tmp_path / "run.json"
    save_run_log(out, {"score": 0.42})
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["score"] == 0.42
    assert "_meta" in data
    assert data["_meta"]["torch_version"] is not None
    assert "git_commit" in data["_meta"]
