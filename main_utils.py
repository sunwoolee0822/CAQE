"""Helpers for the main entrypoint: seeding, credentials, config overrides."""

import random
from pathlib import Path

import numpy as np
import torch
import yaml


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(cuda: int) -> torch.device:
    """Return cuda:{cuda} if available else cpu, logging which one is used."""
    device = torch.device(f"cuda:{cuda}" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("\033[33m[WARN] CUDA not available, running on CPU (this will be very slow)\033[0m")
    else:
        print(f"\033[32m[INFO] Using GPU {cuda}\033[0m")
    return device


def load_credentials() -> tuple[str | None, str | None]:
    creds_path = Path("_credentials.yaml")
    if not creds_path.exists():
        return None, None
    with open(creds_path) as f:
        creds = yaml.safe_load(f) or {}
    return creds.get("wandb_api_key"), creds.get("wandb_entity")


def read_backbone_dims(train_datasets: list[str], chunk_dirs: list[Path]) -> tuple[int, int]:
    """Return the backbone's (h_dim, vocab_size) from the extraction metadata, raising if corpora disagree.

    h_dim and vocab_size come from the backbone (tokenizer), so every corpus extracted with it reports the same values.
    Each corpus writes them into its own data/hidden/{ds}/{bb}/metadata.yaml, so this reads and cross-checks them.
    """
    dims = {}
    for ds, chunk_dir in zip(train_datasets, chunk_dirs):
        with open(chunk_dir / "metadata.yaml") as f:
            meta = yaml.safe_load(f)
        dims[ds] = (meta["h_dim"], meta["vocab_size"])
    if len(set(dims.values())) != 1:
        raise ValueError(f"h_dim/vocab_size mismatch across train corpora: {dims}")
    return dims[train_datasets[0]]
