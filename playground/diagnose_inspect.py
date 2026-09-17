"""클러스터 내부 검사 (K는 argv[1], 기본 4000): 거대 클러스터 top 단어, 일반 클러스터 top 단어, CoinCo 타겟 예시/쏠림.

counts[c, w] = cluster c에 배정된 (masked 위치) hidden들 중 정답이 w였던 횟수, (4000, VOCAB) long
텐서로 train split 전량을 스트리밍하며 센다 (data/hidden.py: target_id = masking 전 원래 토큰 ID).
counts 표는 train 전량 기준 참고용이라 CoinCo 개별 배정과는 출처가 다르다 -- cluster 배정은
반드시 cm.assign(W, centroids)로 직접 구한다.

"""

import random
import sys
from collections import Counter

import torch
from tqdm import tqdm
from transformers import AutoTokenizer

import common as cm

K = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
TAG = cm.TAG  # "full" (SUBSAMPLE=None 기준)
N_BIG = 5  # 거대 클러스터 검사 개수
N_MID = 10  # 중간 크기 클러스터 랜덤 샘플 개수
N_COINCO = 5  # CoinCo 예시 개수
MID_BAND = 0.2  # 중간의 기준 : median ±20%
SEED = 42  # 샘플링 재현성

gib = K * cm.VOCAB * 8 / 2**30
print(f"counts 텐서: {K} x {cm.VOCAB} long = {gib:.2f} GiB")

CENTROID_CACHE = cm.OUT_DIR / f"centroids_{cm.BACKBONE}_k{K}_{TAG}.pt"
COUNTS_CACHE = cm.OUT_DIR / f"counts_{cm.BACKBONE}_k{K}_{TAG}.pt"

centroids = torch.load(CENTROID_CACHE, weights_only=True)
print(f"centroids <- {CENTROID_CACHE}  {tuple(centroids.shape)}")

tokenizer = AutoTokenizer.from_pretrained(cm.CONFIG["backbones"][cm.HF_BACKBONE]["hf_id"])


def top_words(counts, c, n):
    """cluster c의 top-n (token, count) 리스트."""
    vals, idx = counts[c].topk(n)
    toks = tokenizer.convert_ids_to_tokens(idx.tolist())
    return list(zip(toks, vals.tolist()))


def print_cluster(counts, sizes, c, n):
    print(f"\ncluster {c}  size={sizes[c].item():,}")
    for tok, cnt in top_words(counts, c, n):
        print(f"  {tok:<20} {cnt:,}")


# counts 스트리밍(전량, 제일 오래 걸림)보다 먼저: forward 중 에러가 나면 빨리 알 수 있게
records, resolved, keys, W = cm.coinco_setup(masked=False) # 언패킹
valid = [(rec, res) for rec, res in zip(records, resolved) if res["status"] is None] # 성공한 record만 추리기
print(f"CoinCo: record {len(records):,} / 유효(해석 성공) {len(valid):,}") # 지금 43% 가 word not found -> 15488개 중 8902개만 사용가능


# counts 표 만들기 (첫 토큰만 -- '##' continuation piece 제외, cm.build_counts 참고)
counts = cm.build_counts(K, centroids, COUNTS_CACHE)

sizes = counts.sum(dim=1)
print(f"\ncluster 크기   평균 {sizes.float().mean():.0f}  중앙값 {sizes.float().median():.0f}  최소 {sizes.min()}")

# A -- 거대 클러스터 ------------------------------------------------

print(f"\n=== A. 거대 클러스터 top-{N_BIG} (top-30 단어) ===")
big = torch.argsort(sizes, descending=True)[:N_BIG] 
for c in big.tolist():
    print_cluster(counts, sizes, c, 30)

# B -- 일반 클러스터 (median 근처) ------------------------------------------------

median = sizes.float().median().item()
lo, hi = median * (1 - MID_BAND), median * (1 + MID_BAND)
mid_candidates = [c for c in range(K) if lo <= sizes[c].item() <= hi]
print(f"\n=== B. 일반 클러스터 (size {lo:.0f}~{hi:.0f}, median={median:.0f}) 후보 {len(mid_candidates)}개 중 랜덤 {N_MID} ===")
random.seed(SEED)
mid_sample = sorted(random.sample(mid_candidates, min(N_MID, len(mid_candidates))))
for c in mid_sample:
    print_cluster(counts, sizes, c, 15)

# C -- CoinCo : 타겟 예시 + 쏠림 통계 ------------------------------------------------

print(f"\n=== C. CoinCo (unmasked): 타겟 예시 {N_COINCO}개 + 쏠림 통계 ===")
cluster_of = {k: int(c) for k, c in zip(keys, cm.assign(W, centroids))}

random.seed(SEED)
sample = random.sample(valid, min(N_COINCO, len(valid)))
for rec, res in sample:
    tar_key = (rec["text"], res["tok_pos"])
    tar_c = cluster_of[tar_key]
    print(f"\ntarget = {rec['lemma']!r}  -> cluster {tar_c}  (size={sizes[tar_c].item():,})")
    print(f"  cluster {tar_c} top-15: {top_words(counts, tar_c, 15)}")


def cluster_dist(cluster_ids, label):
    """cluster_ids 배정 분포: 상위 10개 cluster의 점유율 + counts 기준 크기."""
    total = len(cluster_ids)
    ctr = Counter(cluster_ids)
    print(f"\n{label}: {total:,}개 배정, unique cluster {len(ctr)}개")
    cum = 0
    for c, n in ctr.most_common(10):
        cum += n
        print(f"  cluster {c:<6} {n:>6,}개 ({n / total:.1%})   size(counts 기준)={sizes[c].item():,}")
    print(f"  상위 10개 누적 {cum:,}개 ({cum / total:.1%})")


tar_clusters = [cluster_of[(rec["text"], res["tok_pos"])] for rec, res in valid]
cluster_dist(tar_clusters, "타겟")
