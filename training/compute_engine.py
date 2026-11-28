"""NOVA's portable compute discovery and device-selection layer.

This software can select and schedule work on existing hardware. It cannot
manufacture a physical GPU or add compute capacity that the host does not have.
"""
from __future__ import annotations
import os
import torch


def inspect_devices():
    devices = [{
        "name": "cpu",
        "available": True,
        "description": f"{os.cpu_count() or 1} logical CPU cores",
        "training_supported": True,
    }]
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            devices.append({
                "name": f"cuda:{index}",
                "available": True,
                "description": props.name,
                "memory_bytes": props.total_memory,
                "training_supported": True,
            })
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devices.append({
            "name": "mps",
            "available": True,
            "description": "Apple Metal Performance Shaders",
            "training_supported": True,
        })
    return devices


def select_device(requested="auto"):
    available = {item["name"]: item for item in inspect_devices()}
    if requested == "auto":
        if "cuda:0" in available:
            return torch.device("cuda:0")
        if "mps" in available:
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda":
        requested = "cuda:0"
    if requested not in available:
        raise RuntimeError(
            f"Requested device {requested!r} is unavailable. "
            f"Detected: {', '.join(available)}"
        )
    return torch.device(requested)


def compute_report():
    devices = inspect_devices()
    return {
        "engine": "NOVA Portable Compute",
        "engine_version": "0.1.0",
        "devices": devices,
        "selected_auto": str(select_device("auto")),
        "physical_gpu_created": False,
        "note": "NOVA software schedules available hardware; it does not create GPU silicon.",
    }
