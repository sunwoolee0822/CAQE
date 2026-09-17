"""Reading-time (RT) join for the Natural Stories eval -- the downstream side of the entropy pipeline.

Boundary: entropy/hidden extraction (data/hidden.py, playground/exp2_*) is our deliverable and stops at one
row per token keyed by (sample_id, token_pos). Everything on the RT side lives here:
    1. load_rt:     processed_RTs.tsv -> per-(item, zone) RT statistics (aggregated directly, per Dataset.md)
    2. token_words: (sample_id, token_pos) -> the whitespace word (hence zone) each token belongs to
    3. join_rt:     token-level table -> word-level table with (item, zone, pos, punct) and RT attached

RT is deliberately absent from naturalstories.jsonl (see data/Dataset.md): it is joined at experiment time on
(item, zone). The join relies on words[i] <-> text.split(" ")[i], which NaturalStories.record() guarantees
(text = " ".join(surfaces) + clean_text) and load_records() asserts.

Usage (from an experiment script):
    records = load_records(cache_dir / "records.jsonl")      # sample_id-tagged, same ids as the hidden cache
    tok_df = pd.read_csv(exp2_csv)                            # sample_id, token_pos, target_id, H_*, ...
    word_df = join_rt(tok_df, records, load_rt(), tokenizer, max_length, agg={"H_word": "sum"})

Coverage check (jsonl zones vs RT zones):
    python -m data.rt
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

_DATA = Path(__file__).resolve().parent
RT_PATH = _DATA / "raw" / "natural_stories" / "naturalstories_RTS" / "processed_RTs.tsv"
JSONL_PATH = _DATA / "jsonl" / "naturalstories.jsonl"

KEY_COLS = ("sample_id", "token_pos", "target_id")  # token-table id columns, never aggregated


# records --------------------------------------------------


def load_records(path: str | Path = JSONL_PATH) -> list[dict]:
    """Load naturalstories records and assert the word/zone alignment the join depends on.

    records.jsonl from a hidden cache dir already carries sample_id (use that one to match the cache);
    the raw jsonl does not, so line order becomes sample_id (same rule as hidden_utils.load_records with n_sample=None).
    """
    with open(path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    for i, rec in enumerate(records):
        rec.setdefault("sample_id", i)
        n_split, n_words = len(rec["text"].split(" ")), len(rec["words"])
        assert n_split == n_words, f"sample {rec['sample_id']}: {n_split} whitespace words vs {n_words} zones"
    return records


def word_table(records: list[dict]) -> pd.DataFrame:
    """One row per (sample_id, word_idx): item, zone, word (surface), pos, punct."""
    rows = []
    for rec in records:
        surfaces = rec["text"].split(" ")
        for i, (w, surface) in enumerate(zip(rec["words"], surfaces)):
            rows.append((rec["sample_id"], i, rec["item"], w["zone"], surface, w["pos"], w["punct"]))
    return pd.DataFrame(rows, columns=["sample_id", "word_idx", "item", "zone", "word", "pos", "punct"])


# RT --------------------------------------------------


def load_rt(path: str | Path = RT_PATH) -> pd.DataFrame:
    """Aggregate processed_RTs.tsv over participants -> one row per (item, zone), indexed by (item, zone).

    Columns: word, n_subj, rt_mean, rt_sd, rt_gmean, rt_gsd (sd with ddof=1, matching R's sd()).
    Aggregated directly rather than trusting the per-row meanItemRT columns (see Dataset.md note on the
    2025-05-12 realignment). No per-subject trimming here: downstream decides its own RT exclusion rule.
    """
    df = pd.read_csv(path, sep="\t", usecols=["item", "zone", "RT", "word"])
    df["log_rt"] = np.log(df["RT"])
    g = df.groupby(["item", "zone"], sort=True)
    return pd.DataFrame(
        {
            "word": g["word"].first(),
            "n_subj": g["RT"].size(),
            "rt_mean": g["RT"].mean(),
            "rt_sd": g["RT"].std(),
            "rt_gmean": np.exp(g["log_rt"].mean()),
            "rt_gsd": np.exp(g["log_rt"].std()),
        }
    )


# token -> word --------------------------------------------------


def _char_to_word(text: str) -> list[int]:
    """Per character, the index of the whitespace word it belongs to (-1 on the separating spaces)."""
    c2w = []
    for i, w in enumerate(text.split(" ")):
        c2w.extend([i] * len(w))
        c2w.append(-1)  # the space after this word (one extra at the very end, harmless)
    return c2w


def token_words(records: list[dict], tokenizer, max_length: int) -> pd.DataFrame:
    """Map every content token to its whitespace word: columns sample_id, token_pos, word_idx.

    Tokenizes with the same settings as data.hidden.collate_* (max_length, truncation, no padding needed for
    offsets), so token_pos matches the hidden cache / exp2 rows. Tokens never cross a space (every backbone
    pre-tokenizes on whitespace), which is asserted per token.
    """
    rows = []
    for rec in records:
        enc = tokenizer(
            rec["text"],
            max_length=max_length,
            truncation=True,
            return_special_tokens_mask=True,
            return_offsets_mapping=True,
        )
        c2w = _char_to_word(rec["text"])
        for pos, ((s, e), special) in enumerate(zip(enc["offset_mapping"], enc["special_tokens_mask"])):
            if special or e <= s:
                continue
            while s < e and c2w[s] == -1:  # defensive: tokenizer without trim_offsets keeps the leading space
                s += 1
            w = c2w[s]
            assert w >= 0 and c2w[e - 1] == w, f"sample {rec['sample_id']} token {pos} spans words: {rec['text'][s:e]!r}"
            rows.append((rec["sample_id"], pos, w))
    return pd.DataFrame(rows, columns=["sample_id", "token_pos", "word_idx"])


# join --------------------------------------------------


def join_rt(
    tok_df: pd.DataFrame,
    records: list[dict],
    rt: pd.DataFrame,
    tokenizer,
    max_length: int,
    agg: str | dict = "sum",
) -> pd.DataFrame:
    """Token-level measures -> word-level table with zone metadata and RT.

    Args:
        tok_df: one row per token with sample_id, token_pos (+ target_id) and measure columns (e.g. exp2 CSV)
        records: the records tok_df was computed on (records.jsonl of the same cache dir)
        rt: output of load_rt()
        agg: how to collapse a word's subword tokens. A pandas agg name applied to every numeric measure column
            ("sum", "mean", "first", "max", ...), or a {column: agg} dict for per-column control.
            Tokens within a word are in token_pos order, so "first" = first subword.

    Returns one row per (sample_id, word_idx) sorted by (item, zone), with columns
        sample_id, word_idx, item, zone, word, pos, punct, n_tok, <measures>, n_subj, rt_mean, rt_sd, rt_gmean, rt_gsd
    Every token must resolve to a word, and every word must have RT (both asserted).
    """
    tw = token_words(records, tokenizer, max_length)
    df = tok_df.merge(tw, on=["sample_id", "token_pos"], how="left", validate="one_to_one")
    lost = df["word_idx"].isna()
    assert not lost.any(), f"{int(lost.sum())} token rows have no word (token grid differs from records?)"
    df = df.sort_values(["sample_id", "token_pos"])

    if isinstance(agg, str):
        measures = [c for c in tok_df.columns if c not in KEY_COLS and pd.api.types.is_numeric_dtype(tok_df[c])]
        agg = {c: agg for c in measures}
    grp = df.groupby(["sample_id", "word_idx"], sort=True)
    word_df = grp.agg(agg)
    word_df.insert(0, "n_tok", grp.size())
    word_df = word_df.reset_index()

    word_df = word_table(records).merge(word_df, on=["sample_id", "word_idx"], how="inner", validate="one_to_one")
    word_df = word_df.merge(rt.reset_index(), on=["item", "zone"], how="left", suffixes=("", "_rt"), validate="many_to_one")
    no_rt = word_df["rt_mean"].isna()
    assert not no_rt.any(), f"{int(no_rt.sum())} words have no RT: {word_df.loc[no_rt, ['item', 'zone', 'word']].values[:5].tolist()}"
    mismatch = word_df["word"] != word_df["word_rt"]
    assert not mismatch.any(), f"surface != RT word at {word_df.loc[mismatch, ['item', 'zone']].values[:5].tolist()}"

    return word_df.drop(columns="word_rt").sort_values(["item", "zone"]).reset_index(drop=True)


def add_sentence_means(word_df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """Append per-sentence means of measure columns as <col>_sent_mean (sentence = sample_id).

    cols defaults to H_word and every H_cluster_k* column. Each word row gets the mean over all words of its
    sentence (including itself), so the word table stays one row per zone with a sentence-level covariate beside it.
    """
    if cols is None:
        cols = [c for c in word_df.columns if c == "H_word" or c.startswith("H_cluster_k")]
    out = word_df.copy()
    for c in cols:
        out[f"{c}_sent_mean"] = out.groupby("sample_id")[c].transform("mean")
    return out


# coverage --------------------------------------------------


def coverage(records: list[dict], rt: pd.DataFrame) -> dict:
    """Compare jsonl (item, zone) keys against RT keys. Every jsonl zone must have RT; the reverse gap is reported.

    RT zones absent from the jsonl were, before the hyphen fix in NaturalStories._LEAF, exactly the 34
    hyphenated words the penn parse tags as `surface/item.zone.word`; after regenerating the jsonl this must be 0.
    """
    jsonl_keys = {(rec["item"], w["zone"]) for rec in records for w in rec["words"]}
    rt_keys = set(rt.index)
    missing_rt = sorted(jsonl_keys - rt_keys)
    missing_jsonl = sorted(rt_keys - jsonl_keys)
    return {
        "n_jsonl": len(jsonl_keys),
        "n_rt": len(rt_keys),
        "missing_rt": missing_rt,
        "missing_jsonl": [(k, rt.loc[k, "word"]) for k in missing_jsonl],
    }


if __name__ == "__main__":
    records = load_records()
    rt = load_rt()
    cov = coverage(records, rt)
    print(f"jsonl (item, zone): {cov['n_jsonl']:,}   RT (item, zone): {cov['n_rt']:,}")
    print(f"jsonl zones without RT: {len(cov['missing_rt'])}  {cov['missing_rt'][:10]}")
    print(f"RT zones not in jsonl:  {len(cov['missing_jsonl'])}  (expected 0 after the hyphen regex fix + read_data)")
    for k, w in cov["missing_jsonl"]:
        print(f"  {k}  {w}")
    assert not cov["missing_rt"], "every jsonl zone must have RT"
