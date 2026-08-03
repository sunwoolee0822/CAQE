"""Streaming loader over hidden vector chunks for VQCAE training.

Loading whole chunks at once is too large for RAM (~34G per backbone), so stream them one at a time.
"""

import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, IterableDataset


class ChunkDataset(IterableDataset):
    """Iterable dataset over hidden vector chunk files.

    1. Load each chunk.
    2. Yield all rows within it.
    3. Move to the next chunk.

    mode:
        "train": yield (hidden, target_id)
        "eval": yield full record dict

    With num_workers > 0, chunks are split evenly across workers.
    """

    def __init__(self, chunks: list[Path], shuffle: bool, mode: str = "train"):
        if not chunks:
            raise FileNotFoundError("No chunk files provided.")
        if mode not in ("train", "eval"):
            raise ValueError(f"mode must be 'train' or 'eval', got {mode!r}")

        self.chunks = chunks
        self.shuffle = shuffle
        self.mode = mode

    # approximate: assumes equal chunk sizes (last chunk is smaller)
    # trainer counts actual batches, so this is only a rough hint
    def __len__(self):
        sample = torch.load(self.chunks[0], map_location="cpu", weights_only=True)
        return sample["hidden"].shape[0] * len(self.chunks)

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        chunks = list(self.chunks)
        if worker_info is not None:
            chunks = chunks[worker_info.id :: worker_info.num_workers]
        if self.shuffle:
            random.shuffle(chunks)

        for chunk_path in chunks:
            data = torch.load(chunk_path, map_location="cpu", weights_only=True)
            n = data["hidden"].shape[0]
            indices = list(range(n))
            if self.shuffle:
                random.shuffle(indices)
            for i in indices:
                # train: (hidden, target_id) for VQCAE forward (val loss uses this too)
                # eval: full record dict for downstream analysis
                if self.mode == "train":
                    yield data["hidden"][i], data["target_id"][i]
                else:
                    yield {k: data[k][i] for k in data}


def split_chunks(chunk_dirs: list[Path], val_ratio: float) -> tuple[list[Path], list[Path]]:
    """Split each dir's chunks into train/val by holding out the tail val_ratio fraction.

    Each dir is split independently, so every corpus contributes to both splits.
    Rows were shuffled at extraction, so the tail chunks are representative.
    """
    train_chunks, val_chunks = [], []
    for chunk_dir in chunk_dirs:
        chunks = sorted(chunk_dir.glob("chunk_*.pt"))
        if not chunks:
            raise FileNotFoundError(f"No chunk files found: {chunk_dir}")

        n_val = max(1, int(len(chunks) * val_ratio))
        train_chunks.extend(chunks[:-n_val])
        val_chunks.extend(chunks[-n_val:])

    return train_chunks, val_chunks


def make_loader(
    chunks: list[Path], batch_size: int, num_workers: int, shuffle: bool, mode: str = "train"
) -> DataLoader:
    """Wrap chunk files into a DataLoader: mode="train" yields (hidden, target_id), "eval" yields record dicts."""
    return DataLoader(
        ChunkDataset(chunks, shuffle=shuffle, mode=mode),
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
