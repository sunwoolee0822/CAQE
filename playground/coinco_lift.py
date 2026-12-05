"""
    coinco_lift : 논문 3.2 그림 2. CoinCo 항목의 문맥 클러스터에서 대체어·negative 의 log P̂ 를 구해 permutation 대비 lift 를 K 별로 낸다.
    실행 : python coinco_lift.py [a=0.1] [bb=bert]   (a= 를 안 주면 common.ALPHA)
           python coinco_lift.py plot [bb=bert]    (계산 없이, 있는 표로 그림만 다시 그린다. 시드 표가 있으면 평균 ± 표준편차)
    입력 : data/jsonl/coinco.jsonl (h_mask 는 outputs/<bb>/coinco_hidden_<bb>_masked{,_neg}.pt 에 캐시), outputs/<bb>/cluster/ (센트로이드, 카운트 표)
    출력 : outputs/<bb>/coinco/lift_masked{_a0.1}.csv, fig_lift{_a0.1}.png/.pdf
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import common as cm

K_GRID = [500, 1000, 2000, 4000, 8000, 16000]
N_PERM = 20
SEED = 1234  # delta_p.py와 같은 permutation 시드
ALPHA = float(next((a[2:] for a in sys.argv[1:] if a.startswith("a=")), cm.ALPHA))  # add-α. 기본은 cm.ALPHA (s_cluster.py / delta_p.py와 같은 값), `a=0.1` 처럼 바꾸면 출력 파일에 _a0.1 이 붙는다
SEED_ARG = next((int(a[5:]) for a in sys.argv[1:] if a.startswith("seed=")), None)  # seed=N: cluster_sN/ 센트로이드, 출력 파일에 _sN
SFX = ("" if ALPHA == cm.ALPHA else f"_a{ALPHA:g}") + ("" if SEED_ARG is None else f"_s{SEED_ARG}")
CL_DIR = cm.OUT_DIR / ("cluster" if SEED_ARG is None else f"cluster_s{SEED_ARG}")  # 논문 2.1 마스크 l2r 센트로이드 + counts 표
OUT_DIR = cm.OUT_DIR / "coinco"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ATAG = "" if ALPHA == cm.ALPHA else f"_a{ALPHA:g}"

# 그림 2: permutation 대비 배율 --------------------------------------------------
BB_COL = cm.PAL.BACKBONE  # 프로젝트 공용 색 (common.py): MLM = 파랑 계열, NTP = 금색 계열


def draw():
    """lift_masked{,_s1,_s2,_s3}.csv 를 읽어 그린다. 시드 파일이 여럿이면 평균 ± 표준편차, 하나면 그 값."""
    fs = [pd.read_csv(q).set_index("K")[["lift_sub", "lift_neg"]] for q in [OUT_DIR / f"lift_masked{ATAG}{t}.csv" for t in ("", "_s1", "_s2", "_s3")] if q.exists()]
    a = np.stack([f.values for f in fs])
    m, sd, ks = a.mean(0), a.std(0), list(fs[0].index)
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
                         "legend.fontsize": 8, "axes.grid": True, "grid.alpha": 0.3, "pdf.fonttype": 42})
    col = BB_COL.get(cm.HF_BACKBONE, "#1f4e79")
    fig, ax = plt.subplots(figsize=(3.3, 2.4), dpi=300)
    x = np.arange(len(ks))  # K 범주형 등간격
    ax.axhline(1.0, color="gray", lw=0.8, ls=":", label="chance (permuted / permuted = 1)")
    ax.errorbar(x, m[:, 0], yerr=sd[:, 0], marker="o", ms=4, lw=1.6, ls="-", capsize=2, color=col, label="substitute / permuted")
    ax.errorbar(x, m[:, 1], yerr=sd[:, 1], marker="s", ms=3.5, lw=1.4, ls="--", capsize=2, color=col, label="negative / permuted")
    ax.set_yscale("log")
    ax.set_ylim(0.9, 34)  # 8개 backbone 이 같은 축을 쓴다
    ax.set_yticks([1, 2, 3, 5, 10, 20, 30])
    ax.set_yticklabels(["1", "2", "3", "5", "10", "20", "30"])
    ax.minorticks_off()
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k:,}" for k in ks])
    ax.set_xlabel("K")
    ax.set_title(f"{cm.HF_BACKBONE}  ({'MLM' if cm.HF_BACKBONE in ('bert', 'roberta', 'modernbert') else 'NTP'})", fontsize=9)
    h, lab = ax.get_legend_handles_labels()
    order = [lab.index(t) for t in ("substitute / permuted", "negative / permuted", "chance (permuted / permuted = 1)")]
    leg = ax.legend([h[i] for i in order], [lab[i] for i in order], loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, handlelength=3.2)  # 범례는 그림 밖
    for ext in ("png", "pdf"):
        q = OUT_DIR / f"fig_lift{ATAG}.{ext}"
        fig.savefig(q, dpi=300, bbox_inches="tight", bbox_extra_artists=(leg,))
        print(f"-> {q}")



if "plot" in sys.argv[1:]:  # 계산 없이 있는 표로 그림만 다시 그린다
    draw()
    sys.exit()


# CoinCo h_mask·negative (캐시) --------------------------------------------------
records, resolved, keys, W = cm.coinco_setup(masked=True)
negs, neg_keys, neg_W = cm.coinco_negatives(records, resolved, masked=True)
key_row = {key: i for i, key in enumerate(keys)}

rows_idx, sub_ids, neg_ids = [], [], []
for rec, res, ns in zip(records, resolved, negs):
    if res["status"] is not None:
        continue
    subs = [s for s in res["subs"][:1] if s["sub_id"] is not None]  # top-1 대체어
    if not subs or not ns[:1]:
        continue
    rows_idx.append(key_row[(rec["text"], res["tok_pos"])])
    sub_ids.append(subs[0]["sub_id"])
    neg_ids.append(ns[0]["neg_id"])
H = W[torch.tensor(rows_idx)]
sub_ids = torch.tensor(sub_ids, dtype=torch.long)
neg_ids = torch.tensor(neg_ids, dtype=torch.long)
n_items = len(rows_idx)
V = cm.VOCAB
print(f"CoinCo 항목 {n_items:,} (타겟·substitute·negative 모두 유효)\n")

# K별 lift --------------------------------------------------
out = []
for k in K_GRID:
    centroids = torch.load(CL_DIR / f"centroids_k{k}.pt", weights_only=True)
    canon, cnt = cm.dedup(centroids, torch.load(CL_DIR / f"counts_k{k}.pt", weights_only=True), V, CL_DIR / f"canon_k{k}.pt")  # 구별 안 되는 센트로이드는 한 클러스터로
    n_c = cnt["n_c"].double()
    flat = cnt["c"].long() * V + cnt["t"].long()  # sparse (c, t, n) -> 정렬된 복합 키로 lookup
    order = torch.argsort(flat)
    flat_sorted, n_sorted = flat[order], cnt["n"][order].double()

    def logp(c, w):
        q = c * V + w
        pos = torch.searchsorted(flat_sorted, q).clamp_max(len(flat_sorted) - 1)
        n = torch.where(flat_sorted[pos] == q, n_sorted[pos], torch.zeros_like(q, dtype=torch.float64))
        return torch.log((n + ALPHA) / (n_c[c] + ALPHA * V))

    c = canon[cm.assign(H, centroids).long()]
    lp_sub = logp(c, sub_ids).mean().item()
    lp_neg = logp(c, neg_ids).mean().item()

    g = torch.Generator().manual_seed(SEED + k)
    lift_sub, lift_neg = [], []
    for _ in range(N_PERM):
        cp = c[torch.randperm(n_items, generator=g)]  # 항목 간 c 섞기
        lift_sub.append(np.exp(lp_sub - logp(cp, sub_ids).mean().item()))
        lift_neg.append(np.exp(lp_neg - logp(cp, neg_ids).mean().item()))
    row = {"K": k, "lift_sub": float(np.mean(lift_sub)), "lift_neg": float(np.mean(lift_neg)),
           "lift_sub_sd": float(np.std(lift_sub)), "lift_neg_sd": float(np.std(lift_neg)), "n_items": n_items}
    out.append(row)
    print(f"K={k:>6}  lift_sub={row['lift_sub']:.3f}±{row['lift_sub_sd']:.3f}   lift_neg={row['lift_neg']:.3f}±{row['lift_neg_sd']:.3f}   "
          f"(mean log P̂: sub {lp_sub:.3f}, neg {lp_neg:.3f})", flush=True)

tab = pd.DataFrame(out)
csv_path = OUT_DIR / f"lift_masked{SFX}.csv"
tab.to_csv(csv_path, index=False)
print(f"\n-> {csv_path}\n")
print(tab.round(3).to_string(index=False))

if SEED_ARG is None:  # 시드 변형은 표만 남긴다 (그림은 backbone 당 fig_lift 하나)
    draw()
