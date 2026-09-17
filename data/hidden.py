"""Hidden vector extraction: raw samples (from jsonl) -> mask -> (frozen) LLM forward -> cache hidden vectors.

One shared extraction pipeline for training and every experiment (removes the train/eval divergence).
Cache stores hidden vectors, not logits: logits = head(hidden) is a cheap matmul, so derived at experiment time.

Cache fields (one row per masked copy):
    - hidden: last-layer hidden vector at the masked position, (D,) per row
    - sample_id: global sample index into the materialized record list (records.jsonl)
    - token_pos: masked position within the tokenized sequence
    - target_id: original token ID (label) at that position, before masking

Shape notation:
    - tok_bs: samples tokenized together (one DataLoader batch)
    - L: padded sequence length within each batch
    - M_i: number of content tokens in sample i
    - sum(M_i): masked copies from one tok_bs batch (one [MASK] copy per content token)
    - fwd_bs: max copies forwarded at once (forward batch size)
    - C: forward chunk of copies (<= fwd_bs)
    - D: hidden dimension of LLM

Pipeline:
    MLM:
        - collate_mlm: (tok_bs, L) -> (sum(M_i), L)
        - forward_mlm: (C, L, D) -> (C, D) -> (sum(M_i), D)
"""

from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForMaskedLM, AutoTokenizer

from data import hidden_utils as htu


def collate_mlm(
    records: list[dict],
    tokenizer,
    max_length: int,
    truncation: bool = True,
    padding: bool = True,
) -> dict:
    """Tokenize a sample batch, then emit one [MASK] copy per content token.

    Expand tok_bs samples into sum(M_i) masked copies, where M_i is the number of content tokens of the ith sample.

    Args:
        max_length: maximum number of tokens per sequence (longer sequences are truncated to this length)
        truncation: cut sequences longer than max_length
        padding: pad the batch to its longest sequence (not to max_length)
    """
    texts = [rec["text"] for rec in records]
    enc = tokenizer(
        texts,
        max_length=max_length,
        truncation=truncation,
        padding=padding,
        return_special_tokens_mask=True,
        return_tensors="pt",
    )  # samples tokenized together, not the forward batch

    # shape of each field is (tok_bs, L)
    tok_ids = enc["input_ids"]  # token vocab IDs, not yet masked
    attn_mask = enc["attention_mask"]  # 1: real token, 0: [PAD]
    spec_mask = enc["special_tokens_mask"]  # 1: special token ([CLS]/[SEP]/[PAD]), 0: non-special token

    # rows: which of the tok_bs samples each content token belongs to (row index into the batch)
    # cols: that content token's position in the sequence
    rows, cols = htu.make_content_mask(attn_mask, spec_mask).nonzero(as_tuple=True)
    masked = tok_ids[rows].clone()  # replicate each sample once per its content token, (sum(M_i), L)
    masked[torch.arange(masked.shape[0]), cols] = tokenizer.mask_token_id  # mask exactly that one position
    sample_id = torch.tensor([rec["sample_id"] for rec in records])

    return {
        "input_ids": masked,  # token vocab IDs, masked
        "attention_mask": attn_mask[rows],  # replicated per copy, unchanged ([MASK] is real, not [PAD])
        "sample_id": sample_id[rows],  # for tracing each copy back to its sample
        "token_pos": cols,  # where to gather hidden after forward
        "target_id": tok_ids[rows, cols],  # original token ID (label) before masking
    }


@torch.no_grad()
def forward_mlm(model, batch: dict, fwd_bs: int, device) -> torch.Tensor:
    """Forward the masked copies (sub-batched by fwd_bs) and gather hidden at each [MASK] position."""
    input_ids, attn_mask, token_pos = batch["input_ids"], batch["attention_mask"], batch["token_pos"]

    out = []
    for s in range(0, input_ids.shape[0], fwd_bs):
        # forward this chunk of copies
        e = s + fwd_bs
        hidden = model(
            input_ids=input_ids[s:e].to(device),
            attention_mask=attn_mask[s:e].to(device),
        ).hidden_states[-1]  # (C, L, D)

        # gather the [MASK] hidden, one per forwarded row
        rows = torch.arange(hidden.shape[0], device=device)
        out.append(hidden[rows, token_pos[s:e].to(device)].float().cpu())  # (C, D)

    return torch.cat(out, dim=0)  # (sum(M_i), D)


def collate_unmasked(
    records: list[dict],
    tokenizer,
    max_length: int,
    truncation: bool = True,
    padding: bool = True,
) -> dict:
    """Tokenize a sample batch; no masking, no replication -- one row per sample.

    Content token positions are recorded per sample so forward_unmasked can gather every
    content-token hidden vector from a single forward pass per sequence.
    """
    texts = [rec["text"] for rec in records]
    enc = tokenizer(
        texts,
        max_length=max_length,
        truncation=truncation,
        padding=padding,
        return_special_tokens_mask=True,
        return_tensors="pt",
    )  # (tok_bs, L)

    tok_ids = enc["input_ids"]
    attn_mask = enc["attention_mask"]
    spec_mask = enc["special_tokens_mask"]

    # rows: which of the tok_bs samples each content token belongs to (row index into the batch)
    # cols: that content token's position in the sequence
    rows, cols = htu.make_content_mask(attn_mask, spec_mask).nonzero(as_tuple=True)
    sample_id = torch.tensor([rec["sample_id"] for rec in records])

    return {
        "input_ids": tok_ids,  # (tok_bs, L), unmasked
        "attention_mask": attn_mask,  # (tok_bs, L)
        "row": rows,  # which forwarded sequence each content token belongs to
        "sample_id": sample_id[rows],  # for tracing each copy back to its sample
        "token_pos": cols,  # where to gather hidden after forward
        "target_id": tok_ids[rows, cols],  # token ID at that position
    }


@torch.no_grad()
def forward_unmasked(model, batch: dict, fwd_bs: int, device) -> torch.Tensor:
    """Forward each sequence once (sub-batched by fwd_bs), then gather hidden at every content position."""
    input_ids, attn_mask = batch["input_ids"], batch["attention_mask"]
    row, token_pos = batch["row"], batch["token_pos"]

    out = []
    for s in range(0, input_ids.shape[0], fwd_bs):
        # forward this chunk of sequences (unmasked)
        e = s + fwd_bs
        hidden = model(
            input_ids=input_ids[s:e].to(device),
            attention_mask=attn_mask[s:e].to(device),
        ).hidden_states[-1]  # (C, L, D)

        # gather every content-token hidden belonging to a sequence in this chunk
        sel = (row >= s) & (row < e)
        local_rows = (row[sel] - s).to(device)
        cols = token_pos[sel].to(device)
        out.append(hidden[local_rows, cols].float().cpu())

    return torch.cat(out, dim=0)  # (sum(M_i), D)


# (model class, collate, forward) for one hidden vector extraction family
# register a new family by adding its own collate_* and forward_*
FAMILIES = {
    "mlm": (AutoModelForMaskedLM, collate_mlm, forward_mlm),
    "unmasked": (AutoModelForMaskedLM, collate_unmasked, forward_unmasked),
    # "ntp": (AutoModelForCausalLM, collate_ntp, forward_ntp),  # TODO
}


def make_hidden(
    jsonl_path: str | Path,
    family: str,
    backbone: str,
    out_dir: str | Path,
    max_length: int,
    tok_bs: int,
    num_workers: int,
    fwd_bs: int,
    chunk_size: int,
    n_sample: int | None,
    seed: int,
    device,
):
    if family not in FAMILIES:
        print(f"{family.upper()} family not implemented, skip ({backbone})")
        return

    jsonl_path, out_dir = Path(jsonl_path), Path(out_dir)
    if out_dir.exists():
        print(f"[{family.upper()}] Output directory already exists, skip ({out_dir})")
        return
    out_dir.mkdir(parents=True)

    model_cls, collate, forward = FAMILIES[family]
    tokenizer = AutoTokenizer.from_pretrained(backbone)
    model = model_cls.from_pretrained(backbone, output_hidden_states=True, dtype=torch.bfloat16)
    model.eval().to(device)

    records = htu.load_records(jsonl_path, n_sample, seed)
    loader = DataLoader(
        htu.RecordDataset(records),
        batch_size=tok_bs,
        num_workers=num_workers,
        collate_fn=partial(collate, tokenizer=tokenizer, max_length=max_length),
    )

    buf, chunk = {"hidden": [], "sample_id": [], "token_pos": [], "target_id": []}, 0
    n = 0
    desc = f"[{jsonl_path.stem.upper()}] Running {out_dir.name.upper()} ({family.upper()})"
    for batch in tqdm(loader, desc=desc, dynamic_ncols=True):
        buf["hidden"].append(forward(model, batch, fwd_bs, device))
        buf["sample_id"].append(batch["sample_id"])
        buf["token_pos"].append(batch["token_pos"])
        buf["target_id"].append(batch["target_id"])
        n += batch["sample_id"].shape[0]
        if n >= chunk_size:
            htu.flush(buf, out_dir, chunk)
            chunk += 1
            n = 0
    if n > 0:
        htu.flush(buf, out_dir, chunk)

    htu.save_meta(out_dir, records, backbone, family, model.config.hidden_size, len(tokenizer))
    print(f"Saved {len(records):,} samples -> {out_dir}")
