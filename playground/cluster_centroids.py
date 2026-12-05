"""
    cluster_centroids : G+OS h_mask 캐시로 K-means 센트로이드와 클러스터별 정답 토큰 카운트 표를 만든다.
    실행 : python cluster_centroids.py [l2r|m1|ctx256|ctx512] [seed=N] [k=500,1000] [counts] [bb=bert]
    입력 : data/hidden/{gutenberg,opensubtitles}/<캐시>/chunk_*.pt   (<캐시> = <bb>_mlm_l2r[_ctxN] 또는 <bb>[_ntp_ctxN])
    출력 : outputs/<bb>/cluster{_변형}{_sN}/ (centroids_k{K}.pt, counts_k{K}.pt, summary.json)
"""

import json
import random
import sys
import time

import numpy as np
import torch

import common as cm

K_GRID = [500, 1000, 2000, 4000, 8000, 16000]
K_GRID = next(([int(x) for x in a[2:].split(",")] for a in sys.argv[1:] if a.startswith("k=")), K_GRID)  # k=500,1000,2000: 일부 K만 (시드 검사용)
# 변형 -> (캐시 폴더, 행 필터 (필드, 값)). ctx*: 문맥 창 캐시 (data/hidden/<ds>/<bb>_mlm_l2r_ctx{N} 또는 <bb>_ntp_ctx{N}, playground/ctx_records.py + hidden.py ctx family)
VARIANTS = {"l2r": (cm.cache_name(), None), "m1": (cm.cache_name(), ("m", 1)),
            "ctx256": (cm.cache_name(256), None), "ctx512": (cm.cache_name(512), None)}  # 문맥 창 센트로이드
VARIANT = next((a for a in sys.argv[1:] if a in VARIANTS), "l2r")
CACHE, ROW_FILTER = VARIANTS[VARIANT]
DATASETS = list(cm.CONFIG["n_sample"])  # gutenberg, opensubtitles
SEED_ARG = next((int(a[5:]) for a in sys.argv[1:] if a.startswith("seed=")), None)  # seed=N: K-means 셔플·init 시드 교체 -> 폴더 cluster{_변형}_sN/ (시드 안정성 검사)
SEED_TAG = f"_s{SEED_ARG}" if SEED_ARG is not None else ""
OUT_DIR = cm.OUT_DIR / (("cluster" if VARIANT == "l2r" else f"cluster_{VARIANT}") + SEED_TAG)
ALPHA = cm.ALPHA  # 화면 교차엔트로피용 add-α (s_cluster.py와 같은 값)
COUNTS_ONLY = "counts" in sys.argv[1:]
tcfg = cm.CONFIG["train"]
BS, SEED = tcfg["km_batch_size"], (tcfg["km_seed"] if SEED_ARG is None else SEED_ARG)


def chunk_paths():
    paths = []
    for ds in DATASETS:
        d = cm.ROOT / "data" / "hidden" / ds / CACHE
        ps = sorted(d.glob("chunk_*.pt"))
        assert ps, f"캐시 없음: {d}"
        paths += ps
    return paths


def stream(shuffle):
    """chunk 단위로 읽어 (hidden, target_id, j) 배치를 yield. shuffle이면 chunk 순서·행 순서를 SEED로 섞는다."""
    paths = chunk_paths()
    rng = random.Random(SEED)
    if shuffle:
        rng.shuffle(paths)
    g = torch.Generator().manual_seed(SEED)
    for p in paths:
        d = torch.load(p, weights_only=True)
        h, t, j = d["hidden"], d["target_id"], d["j"]
        if ROW_FILTER is not None:  # m1: m == 1
            keep = d[ROW_FILTER[0]] == ROW_FILTER[1]
            h, t, j = h[keep], t[keep], j[keep]
        idx = torch.randperm(len(h), generator=g) if shuffle else torch.arange(len(h))
        for s in range(0, len(idx), BS):
            sl = idx[s : s + BS]
            yield h[sl], t[sl], j[sl]


class GpuMiniBatchKMeans:
    """sklearn MiniBatchKMeans의 partial_fit 갱신식을 GPU에서: 배치 배정 -> 센터별 평균 -> c += (mean - c) * n_b / (n_c + n_b). 랜덤 init."""

    def __init__(self, k, seed):
        self.k, self.cent, self.count, self.inertia = k, None, None, float("nan")
        self.g = torch.Generator(device=cm.DEVICE).manual_seed(seed)
        self._init_rows = []

    def partial_fit(self, x):
        if self.cent is None:  # 첫 배치들을 모아 K행 랜덤 init
            self._init_rows.append(x)
            pool = torch.cat(self._init_rows)
            if len(pool) < self.k:
                return
            self.cent = pool[torch.randperm(len(pool), generator=self.g, device=cm.DEVICE)[: self.k]].clone()
            self.count = torch.zeros(self.k, dtype=torch.float64, device=cm.DEVICE)
            x = pool
            self._init_rows = []
        d = (self.cent * self.cent).sum(1)[None] - 2 * x @ self.cent.T  # (B, K) − ||x||²
        a = d.argmin(1)
        self.inertia = float((d.gather(1, a[:, None]).squeeze(1) + (x * x).sum(1)).clamp_min(0).sum())
        n_b = torch.bincount(a, minlength=self.k).double()
        s = torch.zeros_like(self.cent, dtype=torch.float64).index_add_(0, a, x.double())
        upd = n_b > 0
        mean = s[upd] / n_b[upd, None]
        lr = (n_b[upd] / (self.count[upd] + n_b[upd]))[:, None]
        self.cent[upd] = (self.cent[upd].double() + (mean - self.cent[upd].double()) * lr).float()
        self.count += n_b


def fit():
    kms = {k: GpuMiniBatchKMeans(k, SEED) for k in K_GRID}
    seen, t0 = 0, time.time()
    for i, (h, _, _) in enumerate(stream(shuffle=True)):
        x = h.to(cm.DEVICE)
        for km in kms.values():
            km.partial_fit(x)
        seen += len(h)
        if i % 50 == 0:
            print(f"  fit {seen:,} 행  inertia " + " ".join(f"K{k} {km.inertia:.0f}" for k, km in kms.items()) + f"  [{time.time() - t0:.0f}s]", flush=True)
    print(f"K-Means fit: {seen:,} 행  [{time.time() - t0:.0f}s]")
    for k, km in kms.items():
        assert km.cent is not None
        torch.save(km.cent.cpu(), OUT_DIR / f"centroids_k{k}.pt")
    return seen


@torch.no_grad()
def assign(h, cent, cent_sq):
    """h (B, D) -> 최근접 센트로이드 index (B,). ||h−c||² = ||h||² − 2h·c + ||c||², ||h||²은 argmin에 무관."""
    return (cent_sq[None] - 2 * h @ cent.T).argmin(1)


@torch.no_grad()
def counts(is_tail):
    cents = {k: torch.load(OUT_DIR / f"centroids_k{k}.pt", weights_only=True).to(cm.DEVICE) for k in K_GRID}
    cent_sq = {k: (c * c).sum(1) for k, c in cents.items()}
    V = cm.VOCAB
    flat = {k: torch.zeros(k * V, dtype=torch.int64, device=cm.DEVICE) for k in K_GRID}  # (c * V + t) 빈도. K=16000: 488M × 8B = 3.9GB
    n_tail = {k: torch.zeros(k, dtype=torch.int64, device=cm.DEVICE) for k in K_GRID}
    seen, t0 = 0, time.time()
    for i, (h, t, j) in enumerate(stream(shuffle=False)):
        h, t = h.to(cm.DEVICE), t.to(cm.DEVICE)
        tail = is_tail[t] if is_tail is not None else (j > 1).to(cm.DEVICE)  # BPE: 꼬리 표기가 없어 자리 j ≥ 2 를 꼬리로 본다
        for k in K_GRID:
            c = assign(h, cents[k], cent_sq[k])
            flat[k].index_add_(0, c * V + t, torch.ones_like(c))
            n_tail[k].index_add_(0, c, tail.long())
        seen += len(h)
        if i % 100 == 0:
            print(f"  counts {seen:,} 행  [{time.time() - t0:.0f}s]", flush=True)
    summary = {"variant": VARIANT, "n_rows": seen, "alpha": ALPHA, "K_GRID": K_GRID, "per_k": {}}
    print(f"\n{'K':>6} {'빈 클러스터':>10} {'크기 중앙값':>10} {'최소':>6} {'최대':>8} {'혼합(head·tail 둘 다 ≥5%)':>24} {'평균 −log P̂(t|c)':>16}")
    for k in K_GRID:
        nz = flat[k].nonzero().squeeze(1)
        n = flat[k][nz]
        c, t = nz // V, nz % V
        n_c = torch.zeros(k, dtype=torch.int64, device=cm.DEVICE).index_add_(0, c, n)
        # 학습 데이터 자체의 add-α 교차엔트로피 (행 가중 평균)
        logp = ((n.double() + ALPHA) / (n_c[c].double() + ALPHA * V)).log()
        xent = float(-(n.double() * logp).sum() / seen)
        frac_tail = n_tail[k].double() / n_c.clamp_min(1).double()
        mixed = int(((frac_tail >= 0.05) & (frac_tail <= 0.95) & (n_c > 0)).sum())
        empty = int((n_c == 0).sum())
        sizes = n_c[n_c > 0].float()
        print(f"{k:>6} {empty:>10} {sizes.median():>10.0f} {sizes.min():>6.0f} {sizes.max():>8.0f} {mixed:>24} {xent:>16.3f}")
        torch.save({"K": k, "c": c.int().cpu(), "t": t.int().cpu(), "n": n.int().cpu(), "n_c": n_c.cpu(), "n_tail_c": n_tail[k].cpu(), "V": V, "n_rows": seen,
                    "variant": VARIANT, "cache": CACHE, "note": f"G+OS {CACHE} (변형 {VARIANT}) 행마다 최근접 센트로이드 c, 정답 t. sparse (c, t, n)."}, OUT_DIR / f"counts_k{k}.pt")
        summary["per_k"][k] = {"empty": empty, "size_median": float(sizes.median()), "size_min": float(sizes.min()), "size_max": float(sizes.max()),
                               "mixed_head_tail": mixed, "train_xent_alpha": xent, "nnz": int(len(n))}
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"\ncounts -> {OUT_DIR}/counts_k*.pt  ({seen:,} 행)  summary.json")


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"변형 {VARIANT} (행 필터 {ROW_FILTER})  캐시: {len(chunk_paths())} chunk ({', '.join(DATASETS)} / {CACHE})  K {K_GRID}  batch {BS}  seed {SEED}  -> {OUT_DIR}")
    if not COUNTS_ONLY:
        fit()
    is_tail = torch.tensor([t.startswith("##") for t in cm._TOK.convert_ids_to_tokens(range(cm.VOCAB))], device=cm.DEVICE) if cm.WORDPIECE else None
    counts(is_tail)
