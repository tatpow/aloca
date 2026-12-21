"""Environment, hardware, ML stack, and model-architecture inspector for Aloca."""

from __future__ import annotations

import argparse
import ctypes
import importlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

# (import_name, dist_name)
ML_PACKAGES: list[tuple[str, str]] = [
    ("torch", "torch"),
    ("transformers", "transformers"),
    ("peft", "peft"),
    ("trl", "trl"),
    ("datasets", "datasets"),
    ("accelerate", "accelerate"),
    ("bitsandbytes", "bitsandbytes"),
    ("sklearn", "scikit-learn"),
    ("yaml", "PyYAML"),
    ("duckdb", "duckdb"),
    ("pynvml", "nvidia-ml-py"),
    ("pytest", "pytest"),
]

VISION_PREFIXES = (
    "visual",
    "vision_tower",
    "vision_model",
    "vision_encoder",
    "multi_modal_projector",
    "mm_projector",
)


def _get_ram_info() -> dict[str, Any]:
    """Return total and available physical RAM in GiB without external packages."""
    system = platform.system()
    if system == "Windows":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            gib = 1024**3
            return {
                "total_gib": round(stat.ullTotalPhys / gib, 2),
                "available_gib": round(stat.ullAvailPhys / gib, 2),
                "memory_load_pct": stat.dwMemoryLoad,
            }
        return {"error": "GlobalMemoryStatusEx failed"}

    meminfo_path = Path("/proc/meminfo")
    if meminfo_path.exists():
        info: dict[str, int] = {}
        for line in meminfo_path.read_text(encoding="utf-8").splitlines():
            parts = line.split(":")
            if len(parts) == 2:
                key = parts[0].strip()
                val_parts = parts[1].strip().split()
                if val_parts and val_parts[0].isdigit():
                    info[key] = int(val_parts[0])  # kB
        kib_to_gib = 1024**2
        total = info.get("MemTotal")
        avail = info.get("MemAvailable", info.get("MemFree"))
        return {
            "total_gib": round(total / kib_to_gib, 2) if total is not None else None,
            "available_gib": round(avail / kib_to_gib, 2) if avail is not None else None,
        }

    return {"error": f"RAM inspection unsupported on {system}"}


def _get_git_info(cwd: Path) -> dict[str, Any]:
    """Check git availability and current repository commit hash."""
    git_path = shutil.which("git")
    if not git_path:
        return {"available": False, "status": "git not found"}

    version_res = subprocess.run(
        [git_path, "--version"], capture_output=True, text=True, check=False
    )
    commit_res = subprocess.run(
        [git_path, "rev-parse", "--short", "HEAD"],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    if commit_res.returncode == 0:
        commit = commit_res.stdout.strip()
        status = "git repo"
    else:
        commit = None
        status = "not a git repo"
    return {
        "available": True,
        "version": version_res.stdout.strip(),
        "status": status,
        "commit": commit,
    }


def collect_system_info(cwd: Path) -> dict[str, Any]:
    """Collect OS, Python, CPU, RAM, disk, and git information."""
    disk = shutil.disk_usage(cwd)
    gib = 1024**3
    return {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "cpu_logical_cores": os.cpu_count(),
        "ram": _get_ram_info(),
        "disk": {
            "path": str(cwd),
            "total_gib": round(disk.total / gib, 2),
            "free_gib": round(disk.free / gib, 2),
        },
        "git": _get_git_info(cwd),
    }


def _parse_cuda_version(cuda_str: str | None) -> tuple[int, int] | None:
    if not cuda_str:
        return None
    match = re.match(r"(\d+)\.(\d+)", cuda_str.strip())
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def collect_gpu_info() -> dict[str, Any]:
    """Query nvidia-smi and PyTorch CUDA details if available."""
    gpus_smi: list[dict[str, str]] = []
    smi_path = shutil.which("nvidia-smi")
    if smi_path:
        res = subprocess.run(
            [
                smi_path,
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0:
            for line in res.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3:
                    gpus_smi.append(
                        {
                            "name": parts[0],
                            "memory_total": parts[1],
                            "driver_version": parts[2],
                        }
                    )

    torch_cuda: dict[str, Any] = {"torch_installed": False}
    try:
        torch = importlib.import_module("torch")
        torch_cuda["torch_installed"] = True
        torch_cuda["torch_version"] = getattr(torch, "__version__", "unknown")
        torch_cuda["cuda_build"] = getattr(torch.version, "cuda", None)
        cuda_avail = bool(torch.cuda.is_available())
        torch_cuda["cuda_available"] = cuda_avail
        if cuda_avail:
            torch_cuda["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
            devices = []
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                devices.append(
                    {
                        "index": idx,
                        "name": props.name,
                        "total_vram_gib": round(props.total_memory / (1024**3), 2),
                        "compute_capability": f"{props.major}.{props.minor}",
                        "major": props.major,
                        "minor": props.minor,
                    }
                )
            torch_cuda["devices"] = devices
    except ImportError:
        pass

    warnings: list[str] = []
    is_blackwell = any("RTX 50" in g["name"].upper() for g in gpus_smi) or any(
        d.get("major", 0) >= 12 for d in torch_cuda.get("devices", [])
    )
    if is_blackwell:
        cuda_ver = _parse_cuda_version(torch_cuda.get("cuda_build"))
        if not torch_cuda["torch_installed"]:
            warnings.append(
                "Blackwell GPU (RTX 50-series) detected and PyTorch is not installed. "
                "Install PyTorch built with CUDA 12.8+ (e.g., cu128) for sm_120 support."
            )
        elif cuda_ver is None or cuda_ver < (12, 8):
            warnings.append(
                f"Blackwell GPU (RTX 50-series) detected, but PyTorch CUDA build is "
                f"{torch_cuda.get('cuda_build')}. CUDA 12.8+ (cu128) is recommended."
            )

    return {
        "nvidia_smi": gpus_smi,
        "torch_cuda": torch_cuda,
        "warnings": warnings,
    }


def collect_ml_stack() -> dict[str, dict[str, Any]]:
    """Check presence and versions of planned ML dependencies."""
    results: dict[str, dict[str, Any]] = {}
    for import_name, dist_name in ML_PACKAGES:
        installed = False
        version: str | None = None
        try:
            mod = importlib.import_module(import_name)
            installed = True
            version = getattr(mod, "__version__", None)
            if not version:
                try:
                    version = importlib.metadata.version(dist_name)
                except importlib.metadata.PackageNotFoundError:
                    version = "installed (version unknown)"
        except ImportError:
            try:
                version = importlib.metadata.version(dist_name)
                installed = True
            except importlib.metadata.PackageNotFoundError:
                installed = False
        results[dist_name] = {"installed": installed, "version": version}
    return results


def inspect_model_architecture(repo_id: str) -> dict[str, Any]:
    """Instantiate model skeleton on meta device (config only, no weights) and inspect Linear layers."""
    try:
        torch = importlib.import_module("torch")
        nn = torch.nn
        transformers = importlib.import_module("transformers")
    except ImportError as exc:
        return {"error": f"Requires torch and transformers to inspect models: {exc}"}

    try:
        config = transformers.AutoConfig.from_pretrained(repo_id)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"Failed to load AutoConfig for '{repo_id}': {exc}"}

    architectures = getattr(config, "architectures", []) or []
    model = None
    loader_used = None
    loader_candidates = [
        "AutoModelForCausalLM",
        "AutoModelForImageTextToText",
        "AutoModel",
    ]
    last_err = None
    with torch.device("meta"):
        for loader_name in loader_candidates:
            loader_cls = getattr(transformers, loader_name, None)
            if loader_cls is None:
                continue
            try:
                model = loader_cls.from_config(config)
                loader_used = loader_name
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc

    if model is None:
        return {"error": f"Could not build meta model for '{repo_id}': {last_err}"}

    vision_prefixes_found: set[str] = set()
    text_linear_leaves: set[str] = set()
    all_linear_leaves: set[str] = set()
    text_linear_count = 0
    vision_linear_count = 0

    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        leaf = name.split(".")[-1]
        all_linear_leaves.add(leaf)
        top_prefix = name.split(".")[0]
        is_vision = any(
            part in VISION_PREFIXES or top_prefix.startswith(vp)
            for vp in VISION_PREFIXES
            for part in name.split(".")
        )
        if is_vision:
            vision_prefixes_found.add(top_prefix)
            vision_linear_count += 1
        else:
            text_linear_leaves.add(leaf)
            text_linear_count += 1

    hybrid_deltanet_markers = sorted(
        leaf
        for leaf in text_linear_leaves
        if any(tok in leaf.lower() for tok in ("delta", "in_proj", "out_proj", "conv", "gate"))
    )

    return {
        "repo_id": repo_id,
        "model_type": getattr(config, "model_type", "unknown"),
        "architectures": architectures,
        "loader_used": loader_used,
        "vision_prefixes_detected": sorted(vision_prefixes_found),
        "vision_linear_count": vision_linear_count,
        "text_linear_count": text_linear_count,
        "text_linear_leaf_names": sorted(text_linear_leaves),
        "hybrid_or_gating_leaf_hints": hybrid_deltanet_markers,
    }


def _print_report(report: dict[str, Any]) -> None:
    sys_info = report["system"]
    print("=== Aloca Environment Check ===")
    print(f"OS:           {sys_info['os']}")
    print(f"Python:       {sys_info['python_version']} ({sys_info['python_executable']})")
    print(f"CPU Cores:    {sys_info['cpu_logical_cores']}")
    ram = sys_info["ram"]
    if "total_gib" in ram:
        print(f"RAM:          {ram.get('available_gib')} GiB free / {ram.get('total_gib')} GiB total")
    else:
        print(f"RAM:          {ram}")
    disk = sys_info["disk"]
    print(f"Disk ({disk['path']}): {disk['free_gib']} GiB free / {disk['total_gib']} GiB total")
    git = sys_info["git"]
    print(f"Git:          {git.get('status')} ({git.get('version', 'n/a')}, commit={git.get('commit')})")

    print("\n--- GPU & CUDA ---")
    gpu = report["gpu"]
    if gpu["nvidia_smi"]:
        for idx, g in enumerate(gpu["nvidia_smi"]):
            print(f"nvidia-smi[{idx}]: {g['name']} | {g['memory_total']} | driver {g['driver_version']}")
    else:
        print("nvidia-smi:   not found or no NVIDIA GPU reported")

    tc = gpu["torch_cuda"]
    if tc["torch_installed"]:
        print(
            f"PyTorch:      {tc['torch_version']} | CUDA build={tc['cuda_build']} | "
            f"cuda_available={tc['cuda_available']}"
        )
        for dev in tc.get("devices", []):
            print(
                f"  Device[{dev['index']}]: {dev['name']} | {dev['total_vram_gib']} GiB | "
                f"sm_{dev['major']}{dev['minor']} | bf16={tc.get('bf16_supported')}"
            )
    else:
        print("PyTorch:      not installed")

    for warn in gpu.get("warnings", []):
        print(f"[WARNING] {warn}")

    print("\n--- ML Stack ---")
    for pkg, info in report["ml_stack"].items():
        status = info["version"] if info["installed"] else "NOT INSTALLED"
        print(f"  {pkg:<15} {status}")

    if "model_inspection" in report:
        print("\n--- Model Architecture Inspection (meta device) ---")
        mi = report["model_inspection"]
        if "error" in mi:
            print(f"  [ERROR] {mi['error']}")
        else:
            print(f"  Repo:            {mi['repo_id']}")
            print(f"  Model type:      {mi['model_type']} ({mi['loader_used']})")
            print(f"  Architectures:   {mi['architectures']}")
            print(f"  Vision prefixes: {mi['vision_prefixes_detected']} ({mi['vision_linear_count']} Linear)")
            print(f"  Text Linear cnt: {mi['text_linear_count']}")
            print(f"  Text Linear leaf names: {mi['text_linear_leaf_names']}")
            if mi["hybrid_or_gating_leaf_hints"]:
                print(f"  Hybrid/Gating hints:    {mi['hybrid_or_gating_leaf_hints']}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect hardware, VRAM, ML dependencies, and optional HF model layers for Aloca."
    )
    parser.add_argument(
        "--inspect-model",
        type=str,
        default=None,
        help="Optional Hugging Face model ID to inspect on meta device (downloads config only).",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Optional path to write the JSON report.",
    )
    args = parser.parse_args()

    cwd = Path.cwd()
    report: dict[str, Any] = {
        "system": collect_system_info(cwd),
        "gpu": collect_gpu_info(),
        "ml_stack": collect_ml_stack(),
    }
    if args.inspect_model:
        report["model_inspection"] = inspect_model_architecture(args.inspect_model)

    _print_report(report)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
