"""Reading-time (RT) join for the Natural Stories eval -- the downstream side of the entropy pipeline.

    load_records: naturalstories.jsonl -> records, asserting the word/zone alignment the join depends on
    word_table:   records -> one row per (sample_id, word_idx) with item, zone, word, pos, punct
    load_rt:      processed_RTs.tsv -> per-(item, zone) RT statistics (aggregated directly, per Dataset.md)

RT is deliberately absent from naturalstories.jsonl (see data/Dataset.md): it is joined at experiment time on
(item, zone). The join relies on words[i] <-> text.split(" ")[i], which NaturalStories.record() guarantees
(text = " ".join(surfaces) + clean_text) and load_records() asserts.

Usage: playground/words.py merges word_table(records) with load_rt() on (item, zone) -> words.csv.
The LMM scripts (playground/lmm_*.py) read per-participant rows from RT_PATH directly and join words.csv on (item, zone).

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
