"""
    alpha_select : 스무딩 α 를 RT 와 무관하게 고른다. G+OS 를 학습/검증 문장으로 나눠 검증 평균 −log P̂ 가 최소인 α 를 S_freq, S_cluster 각각 찾는다.
    실행 : python alpha_select.py [k=500,2000] [bb=bert]     (분할 방식: 히든을 다시 배정한다. GPU 권장, K·어휘가 크면 메모리가 많이 든다)
           python alpha_select.py loo [bb=bert]              (leave-one-out: 저장된 카운트 표만 쓴다. CPU 로 몇 초, K 여섯 개 전부)
    입력 : data/hidden/{gutenberg,opensubtitles}/<캐시>/ (records.jsonl, chunk_*.pt), outputs/<bb>/cluster/, cluster_m1/ (센트로이드)
           loo 는 outputs/<bb>/cluster/, cluster_m1/ 의 counts_k{K}.pt 와 s_freq_counts.pt 만 읽는다
    출력 : outputs/<bb>/alpha_select.json  (loo 는 alpha_select_loo.json)
"""

import json
import math
import sys
import time

import numpy as np
import torch

import common as cm
from words import MAX_LENGTH, tokenizer  # noqa: E402

K_GRID = [500, 1000, 2000]
K_GRID = next(([int(x) for x in a[2:].split(",")] for a in sys.argv[1:] if a.startswith("k=")), K_GRID)
ALPHA_GRID = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
VAL_MOD = 10  # sample_id % 10 == 0 -> 검증
CORPORA = ["gutenberg", "opensubtitles"]
VARIANTS = {"l2r": (cm.OUT_DIR / "cluster", None), "m1": (cm.OUT_DIR / "cluster_m1", ("m", 1))}  # 변형 -> (센트로이드 폴더, 행 필터)
BATCH_TOK = 20_000
OUT_PATH = cm.OUT_DIR / "alpha_select.json"
V = cm.VOCAB


def freq_select(tok):
    """S_freq: 학습 문장 토큰 빈도 -> 검증 토큰 교차엔트로피."""
    c_tr = np.zeros(V, dtype=np.int64)
    c_val = np.zeros(V, dtype=np.int64)
    n_sent = {"train": 0, "val": 0}
    t0 = time.time()
    for name in CORPORA:
        path = cm.ROOT / "data" / "hidden" / name / cm.cache_name() / "records.jsonl"
        texts = [json.loads(l)["text"] for l in path.open(encoding="utf-8")]
        is_val = np.arange(len(texts)) % VAL_MOD == 0  # sample_id = 줄 순서
        for part, counts, mask in (("train", c_tr, ~is_val), ("val", c_val, is_val)):
            sub = [t for t, m in zip(texts, mask) if m]
            n_sent[part] += len(sub)
            for s in range(0, len(sub), BATCH_TOK):
                enc = tok(sub[s : s + BATCH_TOK], max_length=MAX_LENGTH, truncation=True, return_special_tokens_mask=True)
                ids = np.fromiter((i for ids, sp in zip(enc["input_ids"], enc["special_tokens_mask"]) for i, m in zip(ids, sp) if not m), dtype=np.int64)
                counts += np.bincount(ids, minlength=V)
        print(f"  {name}: 문장 {len(texts):,}  [{time.time() - t0:.0f}s]", flush=True)
    N_tr, N_val = int(c_tr.sum()), int(c_val.sum())
    unseen = int(c_val[c_tr == 0].sum())
    xent = {a: float(-(c_val * (np.log(c_tr + a) - math.log(N_tr + a * V))).sum() / N_val) for a in ALPHA_GRID}
    print(f"S_freq: 학습 문장 {n_sent['train']:,} 토큰 {N_tr:,} / 검증 문장 {n_sent['val']:,} 토큰 {N_val:,}  검증 토큰 중 학습에 없는 것 {unseen:,} ({unseen / N_val:.5%})")
    return {"n_train_tokens": N_tr, "n_val_tokens": N_val, "val_unseen_tokens": unseen, "xent": xent}


def chunk_paths():
    paths = []
    for ds in CORPORA:
        d = cm.ROOT / "data" / "hidden" / ds / cm.cache_name()
        ps = sorted(d.glob("chunk_*.pt"))
        assert ps, f"캐시 없음: {d}"
        paths += ps
    return paths


@torch.no_grad()
def cluster_select():
    """S_cluster: 학습 행으로 n[c,t] -> 검증 행 교차엔트로피. 변형·K 마다."""
    cents = {(v, k): torch.load(d / f"centroids_k{k}.pt", weights_only=True).to(cm.DEVICE) for v, (d, _) in VARIANTS.items() for k in K_GRID}
    cent_sq = {key: (c * c).sum(1) for key, c in cents.items()}
    flat = {key: torch.zeros(k * V, dtype=torch.int64, device=cm.DEVICE) for key in cents for k in [key[1]]}
    val_keys = {key: [] for key in cents}  # 검증 행의 c*V+t
    n_rows = {v: {"train": 0, "val": 0} for v in VARIANTS}
    t0 = time.time()
    for i, p in enumerate(chunk_paths()):
        d = torch.load(p, weights_only=True)
        is_val = (d["sample_id"] % VAL_MOD == 0)
        for v, (_, filt) in VARIANTS.items():
            keep = torch.ones(len(is_val), dtype=torch.bool) if filt is None else (d[filt[0]] == filt[1])
            h = d["hidden"][keep].to(cm.DEVICE)
            t = d["target_id"][keep].to(cm.DEVICE)
            vmask = is_val[keep].to(cm.DEVICE)
            n_rows[v]["train"] += int((~vmask).sum())
            n_rows[v]["val"] += int(vmask.sum())
            for k in K_GRID:
                key = (v, k)
                c = (cent_sq[key][None] - 2 * h @ cents[key].T).argmin(1)
                ck = c * V + t
                flat[key].index_add_(0, ck[~vmask], torch.ones(int((~vmask).sum()), dtype=torch.int64, device=cm.DEVICE))
                val_keys[key].append(ck[vmask].cpu())
        if i % 10 == 0:
            print(f"  chunk {i + 1}/{len(chunk_paths())}  l2r 학습 {n_rows['l2r']['train']:,} 검증 {n_rows['l2r']['val']:,}  [{time.time() - t0:.0f}s]", flush=True)
    res = {}
    for key in cents:
        v, k = key
        table = flat[key]
        n_c = table.view(k, V).sum(1)
        vk = torch.cat(val_keys[key]).to(cm.DEVICE)
        c_val = vk // V
        n_ct = table[vk].double()
        xent = {a: float(-((n_ct + a) / (n_c[c_val].double() + a * V)).log().mean()) for a in ALPHA_GRID}
        unseen = float((n_ct == 0).double().mean())
        sizes = n_c[n_c > 0].double()
        res[f"{v}_k{k}"] = {"variant": v, "K": k, "n_train": n_rows[v]["train"], "n_val": n_rows[v]["val"], "val_unseen_rate": unseen,
                            "cluster_size_mean": float(sizes.mean()), "cluster_size_median": float(sizes.median()), "xent": xent}
        del table
    return res


def loo_select():
    """leave-one-out: 표에서 행 하나를 뺀 뒤 그 행의 −log P̂ 를 잰 평균. 히든을 다시 읽지 않는다.

    xent(α) = −(1/N) Σ_{c,t} n(c,t) · log((n(c,t) − 1 + α) / (n(c) − 1 + αV))
    분할 방식(문장 10% 검증)과 절차가 다르지만 bert 에서 K = 500, 1000, 2000 의 최적 α 가 전체·m1 모두 같았다.
    """
    res = {}
    for v, (d, _) in VARIANTS.items():
        for p in sorted(d.glob("counts_k*.pt"), key=lambda q: int(q.stem.split("_k")[1])):
            c = torch.load(p, weights_only=True)
            n, n_c = c["n"].double(), c["n_c"].double()[c["c"].long()]
            N = n.sum()
            res[f"{v}_k{c['K']}"] = {"variant": v, "K": c["K"], "n_rows": int(N), "singleton_rate": float(n[n == 1].sum() / N),
                                     "xent": {a: float(-(n * torch.log((n - 1 + a) / (n_c - 1 + a * V))).sum() / N) for a in ALPHA_GRID}}
    f = torch.load(cm.OUT_DIR / "s_freq_counts.pt", weights_only=True)["counts"].double()
    f = f[f > 0]
    N = f.sum()
    freq = {"n_tokens": int(N), "xent": {a: float(-(f * torch.log((f - 1 + a) / (N - 1 + a * V))).sum() / N) for a in ALPHA_GRID}}
    return freq, res


def unified(clus, ks=None):
    """α 하나를 모든 K 에 쓸 때의 손해: K 별 최적 대비 xent 증가의 평균 (nat). α -> 손해."""
    rows = [r["xent"] for r in clus.values() if ks is None or r["K"] in ks]
    return {a: sum(x[a] - min(x.values()) for x in rows) / len(rows) for a in ALPHA_GRID}


if __name__ == "__main__":
    if "loo" in sys.argv[1:]:
        freq, clus = loo_select()
        out_path = cm.OUT_DIR / "alpha_select_loo.json"
        out_path.write_text(json.dumps({"method": "leave-one-out", "alpha_grid": ALPHA_GRID, "V": V, "S_freq": freq, "S_cluster": clus,
                                        "unified_loss_all_K": unified(clus), "unified_loss_K_le_2000": unified(clus, (500, 1000, 2000))}, indent=1))
        best = lambda x: min(x, key=x.get)  # noqa: E731
        print(f"[{cm.HF_BACKBONE}] leave-one-out 평균 −log P̂ (nat/자리), 열 = α.  * = 최소   |V| = {V:,}")
        print(f"{'지표':<16} " + " ".join(f"{a:>7g}" for a in ALPHA_GRID))
        for name, x in [("S_freq", freq["xent"])] + [(f"S_cluster {k}", r["xent"]) for k, r in clus.items()]:
            print(f"{name:<16} " + " ".join(f"{x[a]:>6.3f}{'*' if a == best(x) else ' '}" for a in ALPHA_GRID))
        for label, u in (("K 전부", unified(clus)), ("K <= 2000", unified(clus, (500, 1000, 2000)))):
            print(f"통일 α 손해 ({label}): " + "  ".join(f"{a:g}: {u[a]:.3f}" for a in ALPHA_GRID if 0.0003 <= a <= 0.1) + f"   -> 최소 {best(u):g}")
        print(f"-> {out_path}")
        sys.exit()
    tok = tokenizer()
    print(f"분할: sample_id % {VAL_MOD} == 0 검증.  α 격자 {ALPHA_GRID}  K {K_GRID}")
    print("\n== S_freq ==")
    freq = freq_select(tok)
    print("\n== S_cluster ==")
    clus = cluster_select()
    out = {"val_mod": VAL_MOD, "alpha_grid": ALPHA_GRID, "V": V, "S_freq": freq, "S_cluster": clus}
    OUT_PATH.write_text(json.dumps(out, indent=1))

    def best(x):
        return min(x, key=x.get)

    print(f"\n검증 평균 −log P̂ (nat/자리), 열 = α.  * = 최소")
    head = f"{'지표':<14} {'학습 행':>11} {'검증 unseen':>11} " + " ".join(f"{a:>7g}" for a in ALPHA_GRID)
    print(head)

    def line(name, n_tr, unseen, x):
        b = best(x)
        return f"{name:<14} {n_tr:>11,} {unseen:>11.4%} " + " ".join(f"{x[a]:>6.3f}{'*' if a == b else ' '}" for a in ALPHA_GRID)

    print(line("S_freq", freq["n_train_tokens"], freq["val_unseen_tokens"] / freq["n_val_tokens"], freq["xent"]))
    for name, r in clus.items():
        print(line(f"S_cluster {name}", r["n_train"], r["val_unseen_rate"], r["xent"]))
    print(f"\n최적 α:  S_freq {best(freq['xent'])}   " + "  ".join(f"{name} {best(r['xent'])}" for name, r in clus.items()))
    print(f"가짜 횟수 αV 비율 (α=최적): S_freq {best(freq['xent']) * V / freq['n_train_tokens']:.2%}   "
          + "  ".join(f"{name} {best(r['xent']) * V / r['cluster_size_mean']:.1%}" for name, r in clus.items()) + "   (클러스터 평균 크기 기준)")
    print(f"-> {OUT_PATH}")
