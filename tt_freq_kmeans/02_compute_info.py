"""
02. 단어 정보량 계산 (Frequency / K-means)

[Frequency] 단어 빈도:   I(w) = -log2 P(word)
[K-means]   벡터 군집:   I(w) = -log2 P(cluster(w))
    - 각 단어의 문맥 임베딩 = 발화 전체를 backbone 에 넣고, 해당 단어의 subword 벡터 평균 (마지막 층)
    - L2 정규화 후 MiniBatchKMeans(K) -> 단어마다 클러스터 ID
    - 클러스터 빈도로 정보량 계산 (단어 빈도와 같은 방식, 단위만 '단어' -> '클러스터')

빈도와 K-means 는 모두 데이터 전체(질문자 + 증인) 단어로 추정.

출력
- data/info_word.pkl       : 단어별 정보량
- data/info_utterance.pkl  : 발화별 평균(_mean) / 합(_sum)
- data/cache/emb_*.npy, labels_*.npy : 재계산 방지용 캐시

실행 예
    python 02_compute_info.py                        # 기본 (BERT, RoBERTa / K=100,1000,8000)
    python 02_compute_info.py --backbones BERT --k 500
"""
import os
import argparse

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from sklearn.cluster import MiniBatchKMeans

from common import (BACKBONES, K_LIST, SEED, CACHE_DIR, INFO_FP, WORD_INFO_FP,
                    load_utterances, load_words)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def info_from_counts(keys):
    """-log2 P(key), P 는 keys 전체에서의 상대빈도. 결측(-1/NaN)은 NaN."""
    keys = pd.Series(keys)
    valid = keys.notna() & (keys != -1)
    p = keys[valid].map(keys[valid].value_counts(normalize=True))
    out = pd.Series(np.nan, index=keys.index)
    out[valid] = -np.log2(p.astype(float))
    return out.values


# =============================================================================
# 임베딩
# =============================================================================
@torch.no_grad()
def word_embeddings(utt, hf_id, batch_size=64, max_length=512):
    """발화별 단어 임베딩 (subword 평균). 반환: (총 단어 수, hidden), utt/word 순서와 동일"""
    from transformers import AutoTokenizer, AutoModel

    kw = {"add_prefix_space": True} if "roberta" in hf_id.lower() else {}
    tokenizer = AutoTokenizer.from_pretrained(hf_id, **kw)
    model = AutoModel.from_pretrained(hf_id).to(device).eval()

    word_lists = utt["words"].tolist()
    offsets = np.concatenate([[0], np.cumsum([len(w) for w in word_lists])])
    out = np.full((offsets[-1], model.config.hidden_size), np.nan, dtype=np.float32)

    for b in tqdm(range(0, len(word_lists), batch_size), desc=f"Embedding {hf_id}"):
        batch = word_lists[b:b + batch_size]
        enc = tokenizer(batch, is_split_into_words=True, truncation=True,
                        max_length=max_length, padding=True, return_tensors="pt")
        hidden = model(**{k: v.to(device) for k, v in enc.items()}).last_hidden_state.float().cpu().numpy()

        for i in range(len(batch)):
            wids = np.array([-1 if w is None else w for w in enc.word_ids(i)])
            base = offsets[b + i]
            for w in np.unique(wids[wids >= 0]):   # 잘린 단어는 NaN 으로 남음
                out[base + w] = hidden[i, wids == w].mean(0)

    del model
    torch.cuda.empty_cache()
    return out


def get_embeddings(name, hf_id, utt):
    fp = os.path.join(CACHE_DIR, f"emb_{name}.npy")
    if os.path.exists(fp):
        return np.load(fp).astype(np.float32)
    emb = word_embeddings(utt, hf_id)
    np.save(fp, emb.astype(np.float16))
    return emb


def get_kmeans_labels(name, emb, k):
    fp = os.path.join(CACHE_DIR, f"labels_{name}_K{k}.npy")
    if os.path.exists(fp):
        return np.load(fp)

    valid = ~np.isnan(emb).any(1)
    x = emb[valid]
    x = x / np.linalg.norm(x, axis=1, keepdims=True)

    km = MiniBatchKMeans(n_clusters=k, random_state=SEED, batch_size=8192, n_init=3)
    labels = np.full(len(emb), -1, dtype=np.int64)
    labels[valid] = km.fit_predict(x)
    np.save(fp, labels)
    print(f"    K={k}: used clusters {len(np.unique(labels[valid]))}/{k}")
    return labels


# =============================================================================
# 메인
# =============================================================================
def main(backbones, k_list):
    os.makedirs(CACHE_DIR, exist_ok=True)
    utt = load_utterances()
    words = load_words()
    assert len(words) == utt["n_words"].sum()

    # ----- Frequency -----
    words["freq"] = info_from_counts(words["word_lower"])
    info_cols = ["freq"]

    # ----- K-means -----
    for name in backbones:
        print(f"\n[{name}]")
        try:
            emb = get_embeddings(name, BACKBONES[name], utt)
        except Exception as e:
            print(f"  SKIP {name}: {str(e).splitlines()[0][:150]}")
            continue
        print(f"  embeddings {emb.shape}, missing(truncated) words: {np.isnan(emb).any(1).sum()}")
        for k in k_list:
            col = f"kmeans_{name}_K{k}"
            words[f"{col}_cluster"] = get_kmeans_labels(name, emb, k)
            words[col] = info_from_counts(words[f"{col}_cluster"])
            info_cols.append(col)

    words.to_pickle(WORD_INFO_FP)

    # ----- 발화 단위 집계 -----
    agg = words.groupby("utt_id")[info_cols].agg(["mean", "sum"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    info = utt.drop(columns="words").merge(agg, left_on="utt_id", right_index=True)
    info.to_pickle(INFO_FP)

    print(f"\nSaved: {WORD_INFO_FP}\n       {INFO_FP}")
    print(info[info["role"] == "witness"].groupby("source")[[f"{c}_mean" for c in info_cols]].mean().round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", default=["BERT", "RoBERTa"], choices=list(BACKBONES))
    ap.add_argument("--k", nargs="+", type=int, default=K_LIST)
    args = ap.parse_args()
    main(args.backbones, args.k)
