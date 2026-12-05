"""Shared, family-agnostic utilities for hidden vector extraction."""

import json
import random
from pathlib import Path

import torch
import yaml
from tokenizers.processors import Sequence, TemplateProcessing
from torch.utils.data import Dataset
from transformers import AutoTokenizer


def load_tokenizer(hf_id: str):
    """Tokenizer for extraction and for every script that must reproduce the same token grid.

    Causal LMs may ship without a pad token (Llama, GPT-2): reuse EOS and pad on the right, which leaves every real
    position untouched under causal attention. MLM tokenizers already have both, so nothing changes for them.

    Some causal tokenizers add no special token at all (GPT-2, Qwen), so the first word would have nothing to its
    left to be predicted from. For those, <|endoftext|> (BOS if defined, else EOS) is prepended by the tokenizer
    itself, the usual convention for GPT-2 surprisal; then every caller sees [start] sentence exactly as with OPT and
    Llama, with the start token flagged in special_tokens_mask. Tokenizers that already add specials are left as is.
    """
    tok = AutoTokenizer.from_pretrained(hf_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    if tok("x")["input_ids"] == tok("x", add_special_tokens=False)["input_ids"]:  # adds no specials: prepend a start token
        if tok.bos_token is None:
            tok.bos_token = tok.eos_token
        start = TemplateProcessing(single=f"{tok.bos_token} $A", pair=f"{tok.bos_token} $A $B", special_tokens=[(tok.bos_token, tok.bos_token_id)])
        prev = tok.backend_tokenizer.post_processor  # keep it (ByteLevel trim_offsets), then add the start token
        tok.backend_tokenizer.post_processor = start if prev is None else Sequence([prev, start])
        assert tok("x")["input_ids"][0] == tok.bos_token_id and tok("x", add_special_tokens=False)["input_ids"] == tok("x")["input_ids"][1:]
    return tok


def space_sensitive(tokenizer) -> bool:
    """True when a word tokenizes differently after a space (BPE: 'Ġword' vs 'word'); False for WordPiece (BERT).

    Context-window collates tokenize the centre sentence on its own, so for these tokenizers the sentence gets a
    leading space whenever something precedes it (same ids as tokenizing the joined string).
    """
    return tokenizer(" x", add_special_tokens=False)["input_ids"] != tokenizer("x", add_special_tokens=False)["input_ids"]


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


def char_to_word(text: str) -> list[int]:
    """Per character, the index of the whitespace word it belongs to (-1 on the separating spaces)."""
    c2w = []
    for i, w in enumerate(text.split(" ")):
        c2w.extend([i] * len(w))
        c2w.append(-1)  # the space after this word (one extra at the very end, harmless)
    return c2w


def core_spans(texts: list[str], offsets: torch.Tensor, content: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Whole-word masking spans: per token, the [lo, hi] token-position range its masked copy must cover.

    A word = whitespace-delimited chunk of the raw text (the RT zone). Its *core* runs from the first to the last
    token containing an alphanumeric character, so "cl ##atter ##ed" and "boar ' s" are one span each, while the
    trailing comma of "england ," is outside the core. A token inside its word's core gets the whole core as its
    span; any other token (punctuation, or a word with no alphanumeric token) gets only itself.

    Args:
        texts: raw text per sample, (tok_bs,)
        offsets: char offsets per token from the tokenizer (return_offsets_mapping), (tok_bs, L, 2)
        content: content token mask (make_content_mask), (tok_bs, L)

    Returns: lo, hi -- long tensors of shape (tok_bs, L); non-content tokens get lo = hi = own position.
    """
    B, L = content.shape
    lo = torch.arange(L).expand(B, L).clone()
    hi = lo.clone()
    for i, text in enumerate(texts):
        c2w = char_to_word(text)
        word_of, core = {}, {}  # token pos -> word idx ; word idx -> core token positions (ascending)
        for p in content[i].nonzero().flatten().tolist():
            s, e = offsets[i, p].tolist()
            if e <= s:
                continue
            while s < e and c2w[s] == -1:  # defensive: tokenizer without trim_offsets keeps the leading space
                s += 1
            if s >= e:  # whitespace-only token
                continue
            w = c2w[s]
            assert w >= 0 and c2w[e - 1] == w, f"token {p} spans words: {text[s:e]!r}"
            word_of[p] = w
            if any(ch.isalnum() for ch in text[s:e]):
                core.setdefault(w, []).append(p)
        for p, w in word_of.items():
            if w in core and core[w][0] <= p <= core[w][-1]:
                lo[i, p], hi[i, p] = core[w][0], core[w][-1]
    return lo, hi


def pred_pieces(texts: list[str], offsets: torch.Tensor, content: torch.Tensor) -> list[list[list[int]]]:
    """Word-l2r prediction pieces: per sample, per whitespace word, the ascending token positions of its *predicted
    pieces* = the tokens inside its core span (core_spans) that contain an alphanumeric character.

    Punctuation tokens inside the core ("boar ' s" -> the ') are not pieces: they stay visible and are never a row.
    Words without any alphanumeric token (punctuation-only) are dropped. Same rule as playground/words.py word_spans,
    so the Natural Stories pieces table and the training cache rows are defined identically.

    Returns: pieces[i] = [[p_1, ..., p_m] for each word with m >= 1 pieces, in word order].
    """
    out = []
    for i, text in enumerate(texts):
        c2w = char_to_word(text)
        pred = {}
        for p in content[i].nonzero().flatten().tolist():
            s, e = offsets[i, p].tolist()
            if e <= s:
                continue
            while s < e and c2w[s] == -1:
                s += 1
            if s >= e:  # whitespace-only token
                continue
            w = c2w[s]
            assert w >= 0 and c2w[e - 1] == w, f"token {p} spans words: {text[s:e]!r}"
            if any(ch.isalnum() for ch in text[s:e]):
                pred.setdefault(w, []).append(p)
        out.append([pred[w] for w in sorted(pred)])
    return out


def flush(buf: dict, out: Path, chunk: int):
    data = {k: torch.cat(v, dim=0) for k, v in buf.items()}
    torch.save(data, out / f"chunk_{chunk:06d}.pt")
    for v in buf.values():
        v.clear()


def save_meta(out: Path, records: list[dict], backbone: str, family: str, h_dim: int, vocab: int, masking: str):
    with open(out / "records.jsonl", "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps({k: v for k, v in rec.items() if not k.startswith("ctx_")}, ensure_ascii=False) + "\n")  # ctx_* (문맥 창 원문)은 크기 때문에 뺀다

    meta = {
        "backbone": backbone,
        "family": family,
        "masking": masking,  # how collate_* hides the target: whole_word_core (collate_mlm) / word_l2r (collate_l2r) / none_causal (collate_ntp)
        "h_dim": h_dim,
        "vocab_size": vocab,
        "n_records": len(records),
    }
    with open(out / "metadata.yaml", "w") as f:
        yaml.dump(meta, f)
