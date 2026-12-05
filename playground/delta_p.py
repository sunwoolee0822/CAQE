"""
    delta_p : CoinCo ΔP 실험. 문맥 클러스터에서 대체어가 negative 보다 확률이 높은지를 permutation 기준선과 비교한다.
    실행 : python delta_p.py masked [seed=N] [bb=bert]   (논문에 쓰는 버전. MLM 은 타겟 자리를 가린 히든, NTP 는 타겟 직전 자리의 히든)
           python delta_p.py                   (옛 비마스크 same-cluster 비율)
    입력 : data/jsonl/coinco.jsonl + masked 는 outputs/<bb>/cluster{_sN}/ (센트로이드, 카운트 표), 비마스크는 data/hidden/<ds>/bert_unmasked/
    출력 : outputs/<bb>/coinco_deltap/pair_rate_masked{_sN}.csv (masked), centroids_pair_rate.csv (비마스크)
"""

import csv
import random
import sys

import numpy as np
import torch
from tqdm import tqdm

import common as cm

K_GRID = [500, 1000, 2000, 4000, 8000, 16000]
N = 1  # substitute/negative top-1만 (top-N 그리드는 불필요하다는 판단)
N_PERM = 20  # permutation 시행 횟수 (평균+표준편차로 노이즈 완화)
SEED = 1234
MASKED = "masked" in sys.argv[1:]
SEED_ARG = next((int(a[5:]) for a in sys.argv[1:] if a.startswith("seed=")), None)  # masked seed=N: cluster_sN/ 센트로이드 (시드 안정성 검사)
SEED_TAG = f"_s{SEED_ARG}" if SEED_ARG is not None else ""
CL_DIR = cm.OUT_DIR / f"cluster{SEED_TAG}"  # masked: word-l2r h_mask 센트로이드 + counts 표 (cluster_centroids.py)
if MASKED:
    K_GRID = [k for k in K_GRID if (CL_DIR / f"counts_k{k}.pt").exists()]  # 시드 폴더는 일부 K만
ALPHA = cm.ALPHA  # add-α (s_cluster.py와 같은 값)

records, resolved, keys, W = cm.coinco_setup(masked=MASKED)
negs, neg_keys, neg_W = cm.coinco_negatives(records, resolved, masked=MASKED)
valid_records = [(rec, res, ns) for rec, res, ns in zip(records, resolved, negs) if res["status"] is None]
print(f"CoinCo: record {len(records):,} / 유효(해석 성공) {len(valid_records):,}\n")

PAIR_DIR = cm.OUT_DIR / "coinco_deltap"  # CoinCo ΔP(pair_rate/neg_rate lift) 실험 결과 폴더 (centroids_k*.pt, sizes_k*.pt 캐시는 outputs/<bb>/ 바로 아래)
PAIR_DIR.mkdir(parents=True, exist_ok=True)
out_path = PAIR_DIR / "centroids_pair_rate.csv"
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
    cache = cm.OUT_DIR / f"sizes_k{k}.pt"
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


def masked_deltap():
    """마스크 ΔP: 문맥 클러스터 c의 P̂(w|c)로 substitute vs negative 로그확률 비교 (모듈 docstring 참조)."""
    out_path = PAIR_DIR / f"pair_rate_masked{SEED_TAG}.csv"
    V = cm.VOCAB
    key_row = {key: i for i, key in enumerate(keys)}

    # 레코드별 (타겟 h_mask 행, tar_id, sub_id(top-1), neg_id(top-1)); 유효 substitute·negative 둘 다 있는 레코드만
    rows_idx, tar_ids, sub_ids, neg_ids = [], [], [], []
    for rec, res, ns in valid_records:
        subs = [s for s in res["subs"][:N] if s["sub_id"] is not None]
        if not subs or not ns[:N]:
            continue
        rows_idx.append(key_row[(rec["text"], res["tok_pos"])])
        tar_ids.append(res["tar_id"])
        sub_ids.append(subs[0]["sub_id"])
        neg_ids.append(ns[0]["neg_id"])
    H = W[torch.tensor(rows_idx)]
    tar_ids, sub_ids, neg_ids = (torch.tensor(x, dtype=torch.long) for x in (tar_ids, sub_ids, neg_ids))
    n_rec = len(rows_idx)
    print(f"masked ΔP: 레코드 {n_rec:,} (타겟·substitute·negative 모두 유효)\n")

    cols_m = [
        "k", "n_perm", "n_records",
        "delta", "delta_perm_mean", "delta_perm_std", "delta_unigram",
        "win_rate", "win_perm_mean", "win_perm_std", "tie_rate",
        "lp_tar", "lp_sub", "lp_neg", "lp_tar_unigram",
        "unseen_sub", "unseen_neg",
        "size_mean", "size_median", "size_max", "n_empty", "tar_cluster_size_median",
    ]
    out_rows = []
    for k in K_GRID:
        centroids = torch.load(CL_DIR / f"centroids_k{k}.pt", weights_only=True)
        canon, cnt = cm.dedup(centroids, torch.load(CL_DIR / f"counts_k{k}.pt", weights_only=True), V, CL_DIR / f"canon_k{k}.pt")  # 구별 안 되는 센트로이드는 한 클러스터로
        n_c = cnt["n_c"].double()
        # sparse (c, t, n) -> 정렬된 복합 키로 lookup
        flat = cnt["c"].long() * V + cnt["t"].long()
        order = torch.argsort(flat)
        flat_sorted, n_sorted = flat[order], cnt["n"][order].double()
        n_w = torch.zeros(V, dtype=torch.float64).index_add_(0, cnt["t"].long(), cnt["n"].double())  # unigram
        n_total = n_w.sum()

        def logp(c, w):
            q = c * V + w
            pos = torch.searchsorted(flat_sorted, q)
            hit = (pos < len(flat_sorted)) & (flat_sorted[pos.clamp_max(len(flat_sorted) - 1)] == q)
            n = torch.where(hit, n_sorted[pos.clamp_max(len(flat_sorted) - 1)], torch.zeros_like(q, dtype=torch.float64))
            return torch.log((n + ALPHA) / (n_c[c] + ALPHA * V)), hit

        def logp_uni(w):
            return torch.log((n_w[w] + ALPHA) / (n_total + ALPHA * V))

        c = canon[cm.assign(H, centroids).long()]
        lp_tar, _ = logp(c, tar_ids)
        lp_sub, hit_sub = logp(c, sub_ids)
        lp_neg, hit_neg = logp(c, neg_ids)
        d = lp_sub - lp_neg
        delta = d.mean().item()
        win_rate = (d > 0).double().mean().item()
        tie_rate = (d == 0).double().mean().item()
        delta_uni = (logp_uni(sub_ids) - logp_uni(neg_ids)).mean().item()

        g = torch.Generator().manual_seed(SEED + k)
        perm_delta, perm_win = [], []
        for _ in range(N_PERM):
            cp = c[torch.randperm(n_rec, generator=g)]
            dp = logp(cp, sub_ids)[0] - logp(cp, neg_ids)[0]
            perm_delta.append(dp.mean().item())
            perm_win.append((dp > 0).double().mean().item())

        sizes = cnt["n_c"]
        row = {
            "k": k, "n_perm": N_PERM, "n_records": n_rec,
            "delta": delta, "delta_perm_mean": float(np.mean(perm_delta)), "delta_perm_std": float(np.std(perm_delta)),
            "delta_unigram": delta_uni,
            "win_rate": win_rate, "win_perm_mean": float(np.mean(perm_win)), "win_perm_std": float(np.std(perm_win)),
            "tie_rate": tie_rate,
            "lp_tar": lp_tar.mean().item(), "lp_sub": lp_sub.mean().item(), "lp_neg": lp_neg.mean().item(),
            "lp_tar_unigram": logp_uni(tar_ids).mean().item(),
            "unseen_sub": 1 - hit_sub.double().mean().item(), "unseen_neg": 1 - hit_neg.double().mean().item(),
            "size_mean": sizes.double().mean().item(), "size_median": float(np.median(sizes.numpy())),
            "size_max": int(sizes.max()), "n_empty": int((sizes == 0).sum()),
            "tar_cluster_size_median": float(np.median(sizes[c].numpy())),
        }
        out_rows.append(row)
        with out_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols_m)
            w.writeheader()
            w.writerows(out_rows)
        print(
            f"K={k:>6}  delta={delta:+.3f} (perm {row['delta_perm_mean']:+.3f}±{row['delta_perm_std']:.3f}, unigram {delta_uni:+.3f})   "
            f"win={win_rate:.3f} (perm {row['win_perm_mean']:.3f}±{row['win_perm_std']:.3f}) tie={tie_rate:.3f}   "
            f"lp tar/sub/neg={row['lp_tar']:.2f}/{row['lp_sub']:.2f}/{row['lp_neg']:.2f}   "
            f"unseen sub/neg={row['unseen_sub']:.2f}/{row['unseen_neg']:.2f}   tar_size_median={row['tar_cluster_size_median']:.0f}"
        )
    print(f"\nCSV -> {out_path}")


if MASKED:
    masked_deltap()
    sys.exit()

rows = []
for k in K_GRID:
    centroid_cache = cm.OUT_DIR / f"centroids_k{k}.pt"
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
