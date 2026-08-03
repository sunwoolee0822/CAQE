"""Shared, family-agnostic utilities for hidden vector extraction."""

import json
import random
from pathlib import Path

import torch
import yaml
from torch.utils.data import Dataset


class RecordDataset(Dataset):
    def __init__(self, records: list[dict]):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i: int) -> dict:
        return self.records[i]


def load_records(jsonl_path: Path, n_sample: int | None = None, seed: int = 0) -> list[dict]:
    """Load jsonl and tag each record (sample) with its sample_id.

    seed is used only when n_sample is set (shuffle, then take a random subset).
    """
    with open(jsonl_path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    if n_sample is not None:
        random.Random(seed).shuffle(records)
        records = records[:n_sample]

    for sample_id, rec in enumerate(records):
        rec["sample_id"] = sample_id

    return records


def make_content_mask(attention_mask: torch.Tensor, special_mask: torch.Tensor) -> torch.Tensor:
    """
    Make mask of real (non-pad), non-special tokens. Punctuation and subwords count as content.

    Args:
        attention_mask: padding mask of shape (tok_bs, L)
        special_mask: special token mask of shape (tok_bs, L)
            Comes directly from the tokenizer (return_special_tokens_mask=True),
            marking special tokens (e.g., [CLS]/[SEP]/[PAD] for BERT).

    Returns: content token mask (bool) of shape (tok_bs, L)

    cf. L is the padded sequence length within each batch.
    """
    return attention_mask.bool() & ~special_mask.bool()


def flush(buf: dict, out: Path, chunk: int):
    data = {k: torch.cat(v, dim=0) for k, v in buf.items()}
    torch.save(data, out / f"chunk_{chunk:06d}.pt")
    for v in buf.values():
        v.clear()


def save_meta(out: Path, records: list[dict], backbone: str, family: str, h_dim: int, vocab: int):
    with open(out / "records.jsonl", "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    meta = {
        "backbone": backbone,
        "family": family,
        "h_dim": h_dim,
        "vocab_size": vocab,
        "n_records": len(records),
    }
    with open(out / "metadata.yaml", "w") as f:
        yaml.dump(meta, f)
