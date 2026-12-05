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
    - sum(M_i): masked copies from one tok_bs batch (one copy per content token; each copy masks that token's whole word)
    - fwd_bs: max copies forwarded at once (forward batch size)
    - C: forward chunk of copies (<= fwd_bs)
    - D: hidden dimension of LLM

Pipeline:
    MLM:
        - collate_mlm: (tok_bs, L) -> (sum(M_i), L)
        - forward_mlm: (C, L, D) -> (C, D) -> (sum(M_i), D)
    NTP (causal LM, no masking, no replication):
        - collate_ntp: (tok_bs, L) plus one row index per predicted piece
        - forward_ntp: (C, L, D) -> hidden at (piece position - 1) -> (number of pieces, D)
"""

import shutil
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM

from data import hidden_utils as htu


def collate_mlm(
    records: list[dict],
    tokenizer,
    max_length: int,
    truncation: bool = True,
    padding: bool = True,
) -> dict:
    """Tokenize a sample batch, then emit one masked copy per content token (whole-word masking).

    Expand tok_bs samples into sum(M_i) masked copies, where M_i is the number of content tokens of the ith sample.
    The copy for content token t hides the whole *core span* of t's whitespace word (hidden_utils.core_spans):
    "cl ##atter ##ed" and "boar ' s" are masked as one unit, the trailing comma of "england ," stays visible, and a
    punctuation token outside its word's core masks only itself. token_pos / target_id still refer to t alone, so the
    token grid (sample_id, token_pos, target_id) is identical to single-position masking.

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
        return_offsets_mapping=True,
        return_tensors="pt",
    )  # samples tokenized together, not the forward batch

    # shape of each field is (tok_bs, L)
    tok_ids = enc["input_ids"]  # token vocab IDs, not yet masked
    attn_mask = enc["attention_mask"]  # 1: real token, 0: [PAD]
    spec_mask = enc["special_tokens_mask"]  # 1: special token ([CLS]/[SEP]/[PAD]), 0: non-special token

    # rows: which of the tok_bs samples each content token belongs to (row index into the batch)
    # cols: that content token's position in the sequence
    content = htu.make_content_mask(attn_mask, spec_mask)
    rows, cols = content.nonzero(as_tuple=True)
    lo, hi = htu.core_spans(texts, enc["offset_mapping"], content)  # (tok_bs, L): span each token's copy must hide
    masked = tok_ids[rows].clone()  # replicate each sample once per its content token, (sum(M_i), L)
    pos = torch.arange(masked.shape[1])[None]
    span = (pos >= lo[rows, cols][:, None]) & (pos <= hi[rows, cols][:, None])  # (sum(M_i), L)
    masked[span] = tokenizer.mask_token_id  # whole-word: the full core span of the token's word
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


def collate_l2r(
    records: list[dict],
    tokenizer,
    max_length: int,
    truncation: bool = True,
    padding: bool = True,
) -> dict:
    """Tokenize a sample batch, then emit one *word-l2r* masked copy per predicted piece.

    A word's predicted pieces p_1..p_m are its core-span tokens with an alphanumeric character (hidden_utils.pred_pieces).
    The copy for piece j hides p_j..p_m and shows p_1..p_{j-1} (plus the rest of the sentence, in-core punctuation included):
        x_1 = the [MASK] [MASK] [MASK] ,   x_2 = the un [MASK] [MASK] ,   x_3 = the un ##believ [MASK]
    token_pos / target_id refer to p_j. Punctuation tokens never get a row. Extra fields: j (1-based piece index), m
    (pieces of the word). The j = 1 row equals collate_mlm's whole-word copy when the core has no inner punctuation.
    """
    texts = [rec["text"] for rec in records]
    enc = tokenizer(
        texts,
        max_length=max_length,
        truncation=truncation,
        padding=padding,
        return_special_tokens_mask=True,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    tok_ids, attn_mask, spec_mask = enc["input_ids"], enc["attention_mask"], enc["special_tokens_mask"]
    content = htu.make_content_mask(attn_mask, spec_mask)
    pieces = htu.pred_pieces(texts, enc["offset_mapping"], content)

    rows, cols, jj, mm = [], [], [], []
    for i, words in enumerate(pieces):
        for P in words:
            for j in range(len(P)):
                rows.append(i)
                cols.append(P[j])
                jj.append(j + 1)
                mm.append(len(P))
    rows, cols = torch.tensor(rows, dtype=torch.long), torch.tensor(cols, dtype=torch.long)
    masked = tok_ids[rows].clone()  # (N, L)
    n = 0
    for words in pieces:
        for P in words:
            for j in range(len(P)):
                row = masked[n]
                row[torch.tensor(P[j:])] = tokenizer.mask_token_id  # p_j..p_m
                n += 1
    assert n == len(rows)
    sample_id = torch.tensor([rec["sample_id"] for rec in records])

    return {
        "input_ids": masked,
        "attention_mask": attn_mask[rows],
        "sample_id": sample_id[rows],
        "token_pos": cols,
        "target_id": tok_ids[rows, cols],
        "j": torch.tensor(jj, dtype=torch.long),
        "m": torch.tensor(mm, dtype=torch.long),
    }


def _ntp_rows(records: list[dict], texts: list[str], tok_ids, attn, content, offsets) -> dict:
    """Rows for the causal families: one row per predicted piece p_j, no masking and no replication.

    Same pieces as collate_l2r (hidden_utils.pred_pieces), so the rows line up one to one with the l2r caches and with
    playground/words.py. A causal LM predicts p_j from the hidden at p_j - 1, so forward_ntp gathers there; token_pos
    still records p_j itself (the target position), exactly like the masked families.
    """
    pieces = htu.pred_pieces(texts, offsets, content)
    rows, cols, jj, mm = [], [], [], []
    for i, words in enumerate(pieces):
        for P in words:
            for j in range(len(P)):
                rows.append(i)
                cols.append(P[j])
                jj.append(j + 1)
                mm.append(len(P))
    rows, cols = torch.tensor(rows, dtype=torch.long), torch.tensor(cols, dtype=torch.long)
    assert (cols >= 1).all(), "a predicted piece at position 0 has no left context (BOS missing)"
    sample_id = torch.tensor([rec["sample_id"] for rec in records])
    return {
        "input_ids": tok_ids,  # (tok_bs, L), one row per sample
        "attention_mask": attn,  # (tok_bs, L)
        "row": rows,  # which forwarded sequence each piece belongs to (not saved)
        "sample_id": sample_id[rows],
        "token_pos": cols,  # position of the target piece p_j; hidden is read at token_pos - 1
        "target_id": tok_ids[rows, cols],
        "j": torch.tensor(jj, dtype=torch.long),
        "m": torch.tensor(mm, dtype=torch.long),
    }


def collate_ntp(
    records: list[dict],
    tokenizer,
    max_length: int,
    truncation: bool = True,
    padding: bool = True,
) -> dict:
    """Tokenize a sample batch for a causal LM: [BOS] sentence, one forward per sentence (see _ntp_rows)."""
    texts = [rec["text"] for rec in records]
    enc = tokenizer(
        texts,
        max_length=max_length,
        truncation=truncation,
        padding=padding,
        return_special_tokens_mask=True,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    tok_ids, attn_mask = enc["input_ids"], enc["attention_mask"]
    assert tokenizer.bos_token_id is not None and (tok_ids[:, 0] == tokenizer.bos_token_id).all(), "tokenizer must prepend BOS"
    content = htu.make_content_mask(attn_mask, enc["special_tokens_mask"])
    return _ntp_rows(records, texts, tok_ids, attn_mask, content, enc["offset_mapping"])


@torch.no_grad()
def forward_ntp(model, batch: dict, fwd_bs: int, device) -> torch.Tensor:
    """Forward each sequence once (sub-batched by fwd_bs); gather the hidden that predicts each piece (position p_j - 1).

    Runs the bare decoder (no LM head: logits = lm_head(hidden) is derived at experiment time, like the MLM caches).
    """
    input_ids, attn_mask = batch["input_ids"], batch["attention_mask"]
    row, token_pos = batch["row"], batch["token_pos"]

    out = []
    for s in range(0, input_ids.shape[0], fwd_bs):
        e = s + fwd_bs
        hidden = model.base_model(
            input_ids=input_ids[s:e].to(device),
            attention_mask=attn_mask[s:e].to(device),
            output_hidden_states=True,
        ).hidden_states[-1]  # (C, L, D)

        sel = (row >= s) & (row < e)
        local_rows = (row[sel] - s).to(device)
        cols = (token_pos[sel] - 1).to(device)
        out.append(hidden[local_rows, cols].float().cpu())

    return torch.cat(out, dim=0)  # (number of pieces, D)


# context-window families --------------------------------------------------
# Records carry ctx_left / ctx_right (neighbouring sentences in corpus order, built by playground/ctx_records.py).
# The window is [CLS] left-tail  text  right-head [SEP] with at most ctx_tokens tokens: the sentence sits in the middle and
# the remaining budget is split half/half (a short side hands its leftover to the other). Rows (content tokens / predicted
# pieces) come from the sentence only; context tokens are visible but never a row. Piece rules are the same as the
# sentence-level families (pred_pieces on the sentence text, positions shifted by the left length).
# causal=True (ntp_ctx*): [BOS] left-tail  text, the whole budget goes to the left (a causal LM never sees the right).


def _ctx_batch(records: list[dict], tokenizer, ctx_tokens: int, causal: bool = False):
    lefts = [rec.get("ctx_left", "") for rec in records]
    rights = ["" if causal else rec.get("ctx_right", "") for rec in records]
    texts = [rec["text"] for rec in records]
    if htu.space_sensitive(tokenizer):  # BPE: a piece that follows other text needs its leading space (no-op for WordPiece)
        texts = [" " + t if l else t for t, l in zip(texts, lefts)]  # pred_pieces skips the leading space (offsets index into this string)
        rights = [" " + r if r else r for r in rights]
    enc_t = tokenizer(texts, add_special_tokens=False, return_offsets_mapping=True)
    enc_l = tokenizer(lefts, add_special_tokens=False)
    enc_r = tokenizer(rights, add_special_tokens=False)
    pad = tokenizer.pad_token_id
    head, tail = ([tokenizer.bos_token_id], []) if causal else ([tokenizer.cls_token_id], [tokenizer.sep_token_id])
    assert None not in head + tail, "tokenizer lacks the special tokens this family needs"
    n_special = len(head) + len(tail)
    seqs, spans, offs = [], [], []
    for i in range(len(records)):
        t = enc_t["input_ids"][i][: ctx_tokens - n_special]  # a sentence longer than the window is cut (never happens: max 139 tokens)
        o = enc_t["offset_mapping"][i][: len(t)]
        budget = ctx_tokens - n_special - len(t)
        l, r = enc_l["input_ids"][i], enc_r["input_ids"][i]
        lb = budget if causal else budget // 2
        rb = budget - lb
        if len(l) < lb:
            rb, lb = rb + (lb - len(l)), len(l)
        if len(r) < rb:
            lb, rb = min(len(l), lb + (rb - len(r))), len(r)
        l = l[len(l) - lb :] if lb > 0 else []
        r = r[:rb]
        seqs.append(head + l + t + r + tail)
        spans.append((len(head) + len(l), len(head) + len(l) + len(t)))
        offs.append(o)
    L = max(len(q) for q in seqs)
    tok_ids = torch.full((len(seqs), L), pad, dtype=torch.long)
    attn = torch.zeros((len(seqs), L), dtype=torch.long)
    content = torch.zeros((len(seqs), L), dtype=torch.bool)
    offsets = torch.zeros((len(seqs), L, 2), dtype=torch.long)
    for i, (q, (a, b), o) in enumerate(zip(seqs, spans, offs)):
        tok_ids[i, : len(q)] = torch.tensor(q)
        attn[i, : len(q)] = 1
        content[i, a:b] = True
        if b > a:
            offsets[i, a:b] = torch.tensor(o)
    return texts, tok_ids, attn, content, offsets


def collate_l2r_ctx(records: list[dict], tokenizer, max_length: int, ctx_tokens: int, truncation: bool = True, padding: bool = True) -> dict:
    """collate_l2r with a ctx_tokens context window; pieces and masking are inside the centre sentence only."""
    texts, tok_ids, attn, content, offsets = _ctx_batch(records, tokenizer, ctx_tokens)
    pieces = htu.pred_pieces(texts, offsets, content)
    rows, cols, jj, mm = [], [], [], []
    for i, words in enumerate(pieces):
        for P in words:
            for j in range(len(P)):
                rows.append(i)
                cols.append(P[j])
                jj.append(j + 1)
                mm.append(len(P))
    rows, cols = torch.tensor(rows, dtype=torch.long), torch.tensor(cols, dtype=torch.long)
    masked = tok_ids[rows].clone()
    n = 0
    for words in pieces:
        for P in words:
            for j in range(len(P)):
                masked[n][torch.tensor(P[j:])] = tokenizer.mask_token_id
                n += 1
    assert n == len(rows)
    sample_id = torch.tensor([rec["sample_id"] for rec in records])
    return {"input_ids": masked, "attention_mask": attn[rows], "sample_id": sample_id[rows], "token_pos": cols, "target_id": tok_ids[rows, cols],
            "j": torch.tensor(jj, dtype=torch.long), "m": torch.tensor(mm, dtype=torch.long)}


def collate_ntp_ctx(records: list[dict], tokenizer, max_length: int, ctx_tokens: int, truncation: bool = True, padding: bool = True) -> dict:
    """collate_ntp with up to ctx_tokens of left context; rows come from the centre sentence only."""
    texts, tok_ids, attn, content, offsets = _ctx_batch(records, tokenizer, ctx_tokens, causal=True)
    return _ntp_rows(records, texts, tok_ids, attn, content, offsets)


# (model class, collate, forward) for one hidden vector extraction family
# register a new family by adding its own collate_* and forward_*
FAMILIES = {
    "mlm": (AutoModelForMaskedLM, collate_mlm, forward_mlm),
    "mlm_l2r": (AutoModelForMaskedLM, collate_l2r, forward_mlm),  # word-l2r: one copy per predicted piece, p_j..p_m hidden
    "ntp": (AutoModelForCausalLM, collate_ntp, forward_ntp),  # causal LM: one forward per sentence, hidden at p_j - 1 predicts piece p_j
}
for _n in (256, 512):  # context-window variants: same rows as mlm_l2r, input = sentence + neighbours up to _n tokens
    FAMILIES[f"mlm_l2r_ctx{_n}"] = (AutoModelForMaskedLM, partial(collate_l2r_ctx, ctx_tokens=_n), forward_mlm)
    FAMILIES[f"ntp_ctx{_n}"] = (AutoModelForCausalLM, partial(collate_ntp_ctx, ctx_tokens=_n), forward_ntp)  # left context only
MASKING = {"mlm": "whole_word_core", "mlm_l2r": "word_l2r", "ntp": "none_causal", **{f"mlm_l2r_ctx{n}": f"word_l2r_ctx{n}" for n in (256, 512)}, **{f"ntp_ctx{n}": f"none_causal_ctx{n}" for n in (256, 512)}}  # recorded in metadata.yaml (caches made before 2026-10-19 used single-position masking)
META_KEYS = ("sample_id", "token_pos", "target_id", "j", "m")  # collate output fields saved next to hidden (whichever are present)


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
    if out_dir.exists() and (out_dir / "metadata.yaml").exists():
        print(f"[{family.upper()}] Output directory already exists, skip ({out_dir})")
        return
    if out_dir.exists():  # metadata.yaml is written last: a directory without it is a killed run -> rebuild from scratch
        print(f"[{family.upper()}] Incomplete cache (no metadata.yaml), rebuilding ({out_dir})")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    model_cls, collate, forward = FAMILIES[family]
    tokenizer = htu.load_tokenizer(backbone)
    model = model_cls.from_pretrained(backbone, output_hidden_states=True, dtype=torch.bfloat16)
    model.eval().to(device)

    records = htu.load_records(jsonl_path, n_sample, seed)
    loader = DataLoader(
        htu.RecordDataset(records),
        batch_size=tok_bs,
        num_workers=num_workers,
        collate_fn=partial(collate, tokenizer=tokenizer, max_length=max_length),
    )

    buf, chunk = None, 0
    n = 0
    desc = f"[{jsonl_path.stem.upper()}] Running {out_dir.name.upper()} ({family.upper()})"
    for batch in tqdm(loader, desc=desc, dynamic_ncols=True):
        if buf is None:
            buf = {k: [] for k in ("hidden",) + tuple(k for k in META_KEYS if k in batch)}
        buf["hidden"].append(forward(model, batch, fwd_bs, device))
        for k in buf:
            if k != "hidden":
                buf[k].append(batch[k])
        n += batch["sample_id"].shape[0]
        if n >= chunk_size:
            htu.flush(buf, out_dir, chunk)
            chunk += 1
            n = 0
    if n > 0:
        htu.flush(buf, out_dir, chunk)

    htu.save_meta(out_dir, records, backbone, family, model.config.hidden_size, len(tokenizer), MASKING[family])
    print(f"Saved {len(records):,} samples -> {out_dir}")
