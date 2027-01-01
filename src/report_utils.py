#!/usr/bin/env python3
"""Shared metadata and JSON helpers for generated result reports."""

import hashlib
import json
import shlex
import subprocess
import sys
from datetime import date
from pathlib import Path

import torch

ROOT = Path.home() / "projects/sparsedrive-trt"
SD_ROOT = Path.home() / "projects/SparseDrive"


def commit_id(repo, dirty_suffix=True):
    """Return a short commit id, optionally marked when the worktree is dirty."""
    repo = Path(repo)

    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=repo, text=True, stderr=subprocess.DEVNULL
        ).strip()

    try:
        commit = git("rev-parse", "--short=7", "HEAD")
        if dirty_suffix and git("status", "--porcelain"):
            commit += "+dirty"
        return commit
    except (OSError, subprocess.CalledProcessError):
        return None


def software_versions(extra=None):
    """Collect the versions that materially affect deployment results."""
    versions = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
    }
    try:
        import onnx

        versions["onnx"] = onnx.__version__
    except ImportError:
        pass
    try:
        import tensorrt

        versions["tensorrt"] = tensorrt.__version__
    except ImportError:
        pass
    if extra:
        versions.update(extra)
    return versions


def hardware_info(device=None):
    """Describe the CUDA device used by a run."""
    if device is None:
        device = torch.device("cuda:0")
    if isinstance(device, str):
        device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return "CPU"
    properties = torch.cuda.get_device_properties(device)
    return f"{properties.name}, {int(properties.total_memory / 1024 / 1024)} MiB"


def artifact_record(path):
    """Return path, size and SHA-256 for a deployment artifact."""
    path = Path(path)
    return {
        "file": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size_bytes": path.stat().st_size,
    }


def invoked_command(argv=None):
    items = [sys.executable, *(sys.argv if argv is None else argv)]
    return " ".join(shlex.quote(str(item)) for item in items)


def report_metadata(artifact, command, scope, software=None, hardware=None, device=None):
    """Build the common provenance block shared by result JSON files."""
    return {
        "artifact": artifact,
        "date": date.today().isoformat(),
        "hardware": hardware or hardware_info(device),
        "software": software or software_versions(),
        "repo_commit": commit_id(ROOT),
        "upstream_commit": commit_id(SD_ROOT, dirty_suffix=False),
        "command": command,
        "scope": scope,
    }


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
