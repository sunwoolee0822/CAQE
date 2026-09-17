"""EXP1: CoinCo same-cluster 비율(pair_rate/neg_rate, top-1)을 재고, random permutation
baseline(클러스터별 개수는 유지, 어느 key가 어느 클러스터인지만 셔플)과 비교한다.

원래 우연 기준선으로 쓰던 collision_prob(코퍼스 토큰 두 개가 같은 클러스터일 확률)은 CoinCo
단어들이 특정 클러스터에 쏠려 있는 걸 반영 못 해서 permutation으로 대체했다 (K=500 기준
0.003 vs permuted pair_rate 0.08). top-N 그리드와 any_rate는 top-1이면 충분해서 뺐다.

size 통계는 그 쏠림 정도를 보여주는 근거라 남겼다. K별 캐시(centroids_.pt, sizes_.pt)가
있어서 죽었다 재시작해도 이어서 돈다.
"""

import csv
import random

import numpy as np
import torch
from tqdm import tqdm

import common as cm

K_GRID = [500, 1000, 2000, 4000, 8000, 16000]
N = 1  # substitute/negative top-1만 (top-N 그리드는 불필요하다는 판단)
N_PERM = 20  # permutation 시행 횟수 (평균+표준편차로 노이즈 완화)
SEED = 1234

records, resolved, keys, W = cm.coinco_setup(masked=False)
negs, neg_keys, neg_W = cm.coinco_negatives(records, resolved, masked=False)
valid_records = [(rec, res, ns) for rec, res, ns in zip(records, resolved, negs) if res["status"] is None]
print(f"CoinCo: record {len(records):,} / 유효(해석 성공) {len(valid_records):,}\n")

cm.OUT_DIR.mkdir(exist_ok=True)
out_path = cm.OUT_DIR / f"grid_{cm.BACKBONE}_{cm.TAG}.csv"
cols = [
    "k", "n_perm",
    "pair_rate", "pair_rate_perm_mean", "pair_rate_perm_std",
    "neg_rate", "neg_rate_perm_mean", "neg_rate_perm_std",
    "pair_lift", "neg_lift", "pair_over_neg",
    "size_mean", "size_median", "size_max", "n_empty", "tar_cluster_size_median",
    "n_pairs", "n_neg_pairs", "n_records",
]


def cluster_sizes(k, centroids):
    """K개 cluster 각각의 전체 코퍼스 배정 행 수, (k,). 캐시 있으면 로드."""
    cache = cm.OUT_DIR / f"sizes_{cm.BACKBONE}_k{k}_{cm.TAG}.pt"
    if cache.exists():
        print(f"sizes <- {cache}")
        return torch.load(cache, weights_only=True)

    sizes = torch.zeros(k, dtype=torch.long)
    for h in tqdm(cm.stream_batches(), total=cm.n_stream_batches(), desc=f"cluster sizes (K={k})"):
        ids = cm.assign(h, centroids)
        sizes += torch.bincount(ids, minlength=k)
    torch.save(sizes, cache)
    print(f"sizes -> {cache}")
    return sizes


def permute_values(mapping, rng):
    """key는 그대로, value(cluster id) 리스트만 셔플 -- 클러스터별 개수 분포는 보존."""
    keys_ = list(mapping.keys())
    vals = list(mapping.values())
    rng.shuffle(vals)
    return dict(zip(keys_, vals))


rows = []
for k in K_GRID:
    centroid_cache = cm.OUT_DIR / f"centroids_{cm.BACKBONE}_k{k}_{cm.TAG}.pt"
    centroids = cm.cached_fit(centroid_cache, k=k)

    ids = cm.assign(W, centroids)
    cluster_of = {key: int(c) for key, c in zip(keys, ids)}

    neg_ids = cm.assign(neg_W, centroids)
    neg_cluster_of = {key: int(c) for key, c in zip(neg_keys, neg_ids)}

    pair_rate, _, neg_rate, n_pairs, n_neg_pairs, n_records = cm.topn_rates(
        valid_records, cluster_of, neg_cluster_of, N
    )

    sizes = cluster_sizes(k, centroids)
    size_mean = sizes.float().mean().item()
    size_median = float(np.median(sizes.numpy()))
    size_max = sizes.max().item()
    n_empty = int((sizes == 0).sum().item())

    tar_sizes = [int(sizes[cluster_of[(rec["text"], res["tok_pos"])]]) for rec, res, ns in valid_records]
    tar_cluster_size_median = float(np.median(tar_sizes)) if tar_sizes else float("nan")

    rng = random.Random(SEED + k)
    perm_pair, perm_neg = [], []
    for _ in range(N_PERM):
        cluster_of_perm = permute_values(cluster_of, rng)
        neg_cluster_of_perm = permute_values(neg_cluster_of, rng)
        pr, _, nr, _, _, _ = cm.topn_rates(valid_records, cluster_of_perm, neg_cluster_of_perm, N)
        perm_pair.append(pr)
        perm_neg.append(nr)

    # ratio: 절대값은 K 커질수록 떨어지지만 우연(permuted) 대비 lift로 봐야 방향이 제대로 읽힌다.
    pair_lift = pair_rate / float(np.mean(perm_pair))
    neg_lift = neg_rate / float(np.mean(perm_neg))
    pair_over_neg = pair_rate / neg_rate if neg_rate > 0 else float("nan")

    row = {
        "k": k,
        "n_perm": N_PERM,
        "pair_rate": pair_rate,
        "pair_rate_perm_mean": float(np.mean(perm_pair)),
        "pair_rate_perm_std": float(np.std(perm_pair)),
        "neg_rate": neg_rate,
        "neg_rate_perm_mean": float(np.mean(perm_neg)),
        "neg_rate_perm_std": float(np.std(perm_neg)),
        "pair_lift": pair_lift,
        "neg_lift": neg_lift,
        "pair_over_neg": pair_over_neg,
        "size_mean": size_mean,
        "size_median": size_median,
        "size_max": size_max,
        "n_empty": n_empty,
        "tar_cluster_size_median": tar_cluster_size_median,
        "n_pairs": n_pairs,
        "n_neg_pairs": n_neg_pairs,
        "n_records": n_records,
    }
    rows.append(row)

    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    print(
        f"K={k:>6}  pair_rate={pair_rate:.4f} -> perm {row['pair_rate_perm_mean']:.4f}"
        f"±{row['pair_rate_perm_std']:.4f}   "
        f"neg_rate={neg_rate:.4f} -> perm {row['neg_rate_perm_mean']:.4f}±{row['neg_rate_perm_std']:.4f}   "
        f"lift pair/neg={pair_lift:.2f}/{neg_lift:.2f}  pair/neg={pair_over_neg:.2f}   "
        f"size mean/median/max={size_mean:.1f}/{size_median:.1f}/{size_max}  empty={n_empty}  "
        f"tar_size_median={tar_cluster_size_median:.1f}"
    )

print(f"\nCSV -> {out_path}")
print(f"행 {len(rows)}개 (K {len(K_GRID)}개, top-{N}, permutation {N_PERM}회 평균)")
