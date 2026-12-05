"""
    s_freq : 토큰 빈도 surprisal. G+OS 100만 문장의 토큰 빈도로 S_freq(w) = Σ_j −log P(t_j) (add-α) 를 만든다.
    입력 : data/hidden/{gutenberg,opensubtitles}/<캐시>/records.jsonl (센트로이드를 만든 문장), outputs/<bb>/words.csv, pieces.csv
    출력 : outputs/<bb>/s_freq.csv, s_freq_counts.pt
"""

import json
import math
import time

import numpy as np
import pandas as pd
import torch

import common as cm
from words import MAX_LENGTH, load_pieces, load_words, tokenizer  # noqa: E402

CORPORA = ["gutenberg", "opensubtitles"]
SRC = cm.cache_name()  # 센트로이드를 만든 히든 캐시 디렉터리 (문장 목록 records.jsonl). bb= 로 고른 backbone 의 것
BATCH = 20_000  # 토크나이저에 한 번에 넣는 문장 수
ALPHAS = [a for a in (0.01, 0.1, 1.0) if a != cm.ALPHA]  # 민감도 열 S_freq_a{α} (주 열 S_freq 는 α = cm.ALPHA). s_cluster.py ALPHA_GRID 와 같은 값
OUT_PATH = cm.OUT_DIR / "s_freq.csv"
COUNTS_PATH = cm.OUT_DIR / "s_freq_counts.pt"


def count_corpus(tok, name):
    """records.jsonl의 content 토큰 빈도 (VOCAB,) int64 와 문장 수."""
    path = cm.ROOT / "data" / "hidden" / name / SRC / "records.jsonl"
    texts = [json.loads(l)["text"] for l in path.open(encoding="utf-8")]
    counts, t0 = np.zeros(cm.VOCAB, dtype=np.int64), time.time()
    for s in range(0, len(texts), BATCH):
        enc = tok(texts[s : s + BATCH], max_length=MAX_LENGTH, truncation=True, return_special_tokens_mask=True)
        ids = np.fromiter((i for ids, sp in zip(enc["input_ids"], enc["special_tokens_mask"]) for i, m in zip(ids, sp) if not m), dtype=np.int64)
        counts += np.bincount(ids, minlength=cm.VOCAB)
    print(f"{name}: 문장 {len(texts):,}  content 토큰 {int(counts.sum()):,}  타입 {int((counts > 0).sum()):,}  [{time.time() - t0:.0f}s]  <- {path}", flush=True)
    return counts, len(texts)


if __name__ == "__main__":
    tok = tokenizer()
    if COUNTS_PATH.exists():
        d = torch.load(COUNTS_PATH, weights_only=True)
        counts, n_sent = d["counts"].numpy(), d["n_sent"]
        print(f"counts <- {COUNTS_PATH}  N {int(counts.sum()):,}  문장 {n_sent}")
    else:
        per = {name: count_corpus(tok, name) for name in CORPORA}
        counts = sum(c for c, _ in per.values())
        n_sent = {name: n for name, (_, n) in per.items()}
        torch.save({"counts": torch.from_numpy(counts), "n_sent": n_sent, "corpora": CORPORA, "source": SRC}, COUNTS_PATH)
        print(f"counts -> {COUNTS_PATH}")
    N, V = int(counts.sum()), cm.VOCAB
    logP = np.log(counts + cm.ALPHA) - math.log(N + cm.ALPHA * V)  # add-α (주 열)
    print(f"α = {cm.ALPHA}   N = {N:,} content 토큰 (문장 {sum(n_sent.values()):,}), |V| = {V:,}, 타입(c>0) {int((counts > 0).sum()):,}   "
          f"−log P 범위: 최빈 {-logP.max():.2f} ~ c=0 {-logP[counts == 0][0] if (counts == 0).any() else float('nan'):.2f} nat")

    pieces = load_pieces()
    tid = pieces["token_id"].values
    pieces["S"] = -logP[tid]
    for a in ALPHAS:
        pieces[f"S_a{a}"] = -(np.log(counts[tid] + a) - math.log(N + a * V))
    with np.errstate(divide="ignore"):
        pieces["S_raw"] = -(np.log(counts[tid].astype(float)) - math.log(N))  # c=0 -> inf
    pieces["zero"] = counts[tid] == 0
    df = pieces.groupby(["sample_id", "word_idx"], as_index=False).agg(S_freq=("S", "sum"), n_zero=("zero", "sum"), S_freq_raw=("S_raw", "sum"),
                                                                       **{f"S_freq_a{a}": (f"S_a{a}", "sum") for a in ALPHAS})
    df.loc[df["n_zero"] > 0, "S_freq_raw"] = np.nan
    df = df[["sample_id", "word_idx", "S_freq"] + [f"S_freq_a{a}" for a in ALPHAS] + ["S_freq_raw", "n_zero"]]
    words = load_words()
    assert len(df) == len(words) and df[["sample_id", "word_idx"]].equals(words[["sample_id", "word_idx"]]), "단어 표와 행이 다름"
    cm.OUT_DIR.mkdir(exist_ok=True)
    df.to_csv(OUT_PATH, index=False)

    z = pieces[pieces["zero"]]
    print(f"\nS_freq -> {OUT_PATH}  단어 {len(df):,}   평균 {df['S_freq'].mean():.3f}  중앙값 {df['S_freq'].median():.3f}  최대 {df['S_freq'].max():.2f}")
    print(f"NS 예측 자리 {len(pieces):,} 중 코퍼스에 없는(c=0) 토큰: {len(z):,}자리 / 종류 {z['token'].nunique()}  -> 단어 {int((df['n_zero'] > 0).sum()):,}개")
    if len(z):
        print("  c=0 토큰 예:", z["token"].value_counts().head(20).to_dict())
    print(f"corr(S_freq, length) {df.merge(words, on=['sample_id', 'word_idx'])[['S_freq', 'length']].corr().iloc[0, 1]:.3f}")
    print("α 열 차이 (|S_freq − S_freq_aα| 최대, c=0 없는 단어만):", {a: round(float((df["S_freq"] - df[f"S_freq_a{a}"]).abs()[df["n_zero"] == 0].max()), 4) for a in ALPHAS},
          f"  S_freq_raw NaN 단어 {int(df['S_freq_raw'].isna().sum())}")
