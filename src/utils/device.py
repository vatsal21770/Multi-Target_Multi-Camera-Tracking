"""Universal device + precision selection: CPU / desktop GPU / Jetson.

Import this everywhere instead of hardcoding .cuda() / .cpu(), so the same
code runs unchanged on the WSL dev box, a desktop GPU, and a Jetson.
"""
import os
import torch


def _read(path):
    try:
        with open(path) as f:
            return f.read()
    except Exception:
        return ""


def is_jetson():
    """True on NVIDIA Jetson / Tegra hardware."""
    model = _read("/proc/device-tree/model").lower()
    return ("jetson" in model or "tegra" in model
            or os.path.exists("/etc/nv_tegra_release"))


def get_device(prefer_gpu=True):
    """torch.device: cuda if a working CUDA build is present, else cpu."""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def default_dtype(device):
    """fp16 pays off on CUDA (esp. Jetson); fp32 on CPU for stability."""
    return torch.float16 if device.type == "cuda" else torch.float32


def device_report():
    """Dict describing where we're running — print alongside any benchmark."""
    dev = get_device()
    info = {
        "device": dev.type,
        "cuda_available": torch.cuda.is_available(),
        "torch": torch.__version__,
        "jetson": is_jetson(),
        "precision": "fp16" if dev.type == "cuda" else "fp32",
    }
    if dev.type == "cuda":
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
    return info


if __name__ == "__main__":
    import json
    print(json.dumps(device_report(), indent=2))
