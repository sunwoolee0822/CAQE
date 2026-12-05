"""Helpers for the main entrypoint: device selection."""

import torch


def resolve_device(cuda: int) -> torch.device:
    """Return cuda:{cuda} if available else cpu, logging which one is used."""
    device = torch.device(f"cuda:{cuda}" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("\033[33m[WARN] CUDA not available, running on CPU (this will be very slow)\033[0m")
    else:
        print(f"\033[32m[INFO] Using GPU {cuda}\033[0m")
    return device
