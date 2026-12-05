"""
03. 결과 분석: 인간 vs AI 정보량 분포 비교를 한 번에 확인

입력 : data/info_utterance.pkl (02 결과) -> 증인(W) 발화만 사용 (source = 'human' 또는 AI 이름)
출력 : results/
  - describe_<stat>.csv           : 출처별 정보량 평균 / 표준편차
  - summary_<stat>.csv            : AI 모델 x 방법별 KL / JSD / EMD (vs 인간 증인)
  - correlation_<stat>.csv        : 승률 vs 거리 상관 (Spearman / Pearson, n = AI 모델 수)
  - distributions_<stat>.png      : 방법(행) x AI(열) 분포, 파랑 = 인간 / 주황 = AI
  - winrate_lines_<metric>_<stat>.png, winrate_bars_<metric>_<stat>.png
  - all_metrics_grid_<stat>.png   : KL / JSD / EMD x backbone

거리 계산은 기존 코드(code_old/main_vqvae_truingtest.calculate_metrics)와 동일
  두 집단을 합친 min~max 를 N_BINS 등분 -> 히스토그램 + SMOOTH 스무딩
  KL = scipy entropy(human, ai) (nat), JSD = scipy jensenshannon, EMD = wasserstein_distance

실행 예
    python 03_analyze.py              # 발화별 평균(_mean) 기준
    python 03_analyze.py --stat sum   # 발화별 합(_sum) 기준
    python 03_analyze.py --bins 50
"""
import os
import re
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns
from scipy.stats import entropy, wasserstein_distance, spearmanr, pearsonr
from scipy.spatial.distance import jensenshannon

from common import (RESULT_DIR, BACKBONES, N_BINS, SMOOTH,
                    load_info, info_columns, win_rates, ai_sources_sorted)

METRICS = ["KL", "JSD", "EMD"]
C_HUMAN, C_AI = "#2a78d6", "#eb6834"      # 분포 플롯: 인간 / AI
C_FREQ = "#7a7976"                        # 방법 플롯: Frequency 는 회색, K-means 는 K 가 클수록 진한 파랑
MARKERS = ["s", "o", "^", "D", "v", "P"]

METHOD_RE = re.compile(r"^kmeans_(?P<bb>.+)_K(?P<k>\d+)$")


# =============================================================================
# 컬럼 해석
# =============================================================================
def parse_method(col, stat):
    """'kmeans_BERT_K1000_mean' -> ('BERT', 1000, 'K-means K=1,000') / 'freq_mean' -> ('-', nan, 'Frequency')"""
    base = col[: -len(f"_{stat}")]
    m = METHOD_RE.match(base)
    if m:
        return m["bb"], int(m["k"]), f"K-means K={int(m['k']):,}"
    return "-", np.nan, "Frequency"


def sort_cols(cols, stat):
    """Frequency -> backbone(BACKBONES 순) -> K 오름차순"""
    bb_order = {b: i for i, b in enumerate(BACKBONES)}
    def key(c):
        bb, k, _ = parse_method(c, stat)
        return (0, 0, 0) if bb == "-" else (1, bb_order.get(bb, 99), k)
    return sorted(cols, key=key)


def row_label(col, stat):
    bb, k, label = parse_method(col, stat)
    return label if bb == "-" else f"{bb}\nK={k:,}"


# =============================================================================
# 거리 / 통계
# =============================================================================
def distances(p, q, n_bins=N_BINS, smooth=SMOOTH):
    """Human(p) vs AI(q) 분포 거리. 기존 calculate_metrics 와 동일."""
    p, q = pd.Series(p).dropna().values, pd.Series(q).dropna().values
    if len(p) < 5 or len(q) < 5:
        return dict(KL=np.nan, JSD=np.nan, EMD=np.nan)
    emd = wasserstein_distance(p, q)
    lo, hi = min(p.min(), q.min()), max(p.max(), q.max())
    if lo == hi:
        return dict(KL=0.0, JSD=0.0, EMD=emd)
    bins = np.linspace(lo, hi, n_bins + 1)
    pc, _ = np.histogram(p, bins=bins)
    qc, _ = np.histogram(q, bins=bins)
    pp = (pc + smooth) / (pc + smooth).sum()
    qq = (qc + smooth) / (qc + smooth).sum()
    return dict(KL=entropy(pp, qq), JSD=jensenshannon(pp, qq), EMD=emd)


def describe(df, cols):
    order = ["human"] + ai_sources_sorted()
    d = df.groupby("source")[cols].agg(["mean", "std"]).reindex(order)
    d.insert(0, ("n", ""), df.groupby("source").size().reindex(order))
    return d


def summarize(df, cols, stat, n_bins):
    """long 포맷: 한 행 = (AI 모델, 방법) 의 KL / JSD / EMD"""
    wr = win_rates()
    human = df[df["source"] == "human"]
    rows = []
    for ai in ai_sources_sorted():
        sub = df[df["source"] == ai]
        for col in cols:
            bb, k, label = parse_method(col, stat)
            rows.append(dict(ai=ai, win_rate=wr[ai], column=col, backbone=bb, K=k,
                             method=label, n_human=len(human), n_ai=len(sub),
                             **distances(human[col], sub[col], n_bins)))
    return pd.DataFrame(rows)


def to_wide(long, stat):
    """기존 summary_statistics_turing_test.csv 와 같은 형태 (ai x '<방법>_<지표>')"""
    w = long.pivot_table(index=["ai", "win_rate"], columns="column", values=METRICS)
    w.columns = [f"{c[: -len(f'_{stat}')]}_{m}" for m, c in w.columns]
    cols = [f"{c[: -len(f'_{stat}')]}_{m}" for c in sort_cols(long["column"].unique(), stat) for m in METRICS]
    return w[cols].sort_index(level="win_rate", ascending=False).reset_index()


def correlations(long):
    """방법 x 지표별: 승률과 거리의 상관 (AI 모델이 관측 단위)"""
    rows = []
    for (col, bb, method), g in long.groupby(["column", "backbone", "method"], sort=False):
        for m in METRICS:
            g2 = g.dropna(subset=[m])
            if len(g2) < 3:
                continue
            rho, p_s = spearmanr(g2["win_rate"], g2[m])
            r, p_p = pearsonr(g2["win_rate"], g2[m])
            rows.append(dict(column=col, backbone=bb, method=method, metric=m, n=len(g2),
                             spearman_rho=rho, spearman_p=p_s, pearson_r=r, pearson_p=p_p))
    return pd.DataFrame(rows)


# =============================================================================
# 시각화
# =============================================================================
def method_styles(long):
    ks = sorted(long["K"].dropna().unique())
    cmap = plt.get_cmap("Blues")
    styles = {"Frequency": dict(color=C_FREQ, marker=MARKERS[0])}
    for i, k in enumerate(ks):
        shade = 0.45 + 0.5 * i / max(1, len(ks) - 1)
        styles[f"K-means K={int(k):,}"] = dict(color=cmap(shade), marker=MARKERS[(i + 1) % len(MARKERS)])
    return styles


def panels(long):
    """backbone 별 패널 데이터: Frequency(기준선) + 그 backbone 의 K-means 들"""
    freq = long[long["method"] == "Frequency"]
    bbs = [b for b in BACKBONES if b in set(long["backbone"])]
    if not bbs:
        return [("Frequency", freq)]
    out = []
    for bb in bbs:
        p = pd.concat([freq, long[long["backbone"] == bb]])
        out.append((bb, p.sort_values(["K", "win_rate"], na_position="first")))
    return out


def _lines(ax, panel, metric, styles, xticks, xlabels):
    for method, g in panel.groupby("method", sort=False):
        g = g.sort_values("win_rate")
        ax.plot(g["win_rate"], g[metric], lw=2, ms=7, label=method, **styles[method])
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels, fontsize=7, rotation=60, ha="right")
    ax.set_xlim(min(xticks) - 0.04, max(xticks) + 0.04)
    ax.grid(alpha=0.3)


def xtick_info(long):
    wr = long.drop_duplicates("ai").sort_values("win_rate")
    return wr["win_rate"].tolist(), [f"{a} ({w:.2f})" for a, w in zip(wr["ai"], wr["win_rate"])]


def plot_distributions(df, cols, stat, long, n_bins, out):
    human = df[df["source"] == "human"]
    ais = ai_sources_sorted()
    wr = win_rates()
    nr, nc = len(cols), len(ais)
    fig, axes = plt.subplots(nr, nc, figsize=(3.0 * nc, 2.2 * nr), squeeze=False)
    for r, col in enumerate(cols):
        lo, hi = df[col].dropna().quantile([0.005, 0.995])
        hv = human[col].dropna()
        for c, ai in enumerate(ais):
            ax = axes[r, c]
            av = df.loc[df["source"] == ai, col].dropna()
            sns.kdeplot(hv, ax=ax, fill=True, color=C_HUMAN, alpha=0.35, lw=1.2, clip=(lo, hi))
            sns.kdeplot(av, ax=ax, fill=True, color=C_AI, alpha=0.35, lw=1.2, clip=(lo, hi))
            ax.axvline(hv.mean(), color=C_HUMAN, ls="--", lw=1)
            ax.axvline(av.mean(), color=C_AI, ls="--", lw=1)
            kl = long.loc[(long["ai"] == ai) & (long["column"] == col), "KL"].iloc[0]
            ax.set_title((f"{ai} (win {wr[ai]:.0%})\n" if r == 0 else "") + f"KL={kl:.3f}", fontsize=8)
            ax.set_xlim(lo, hi)
            ax.set_yticks([])
            ax.set_ylabel(row_label(col, stat) if c == 0 else "", fontsize=8, fontweight="bold")
            ax.set_xlabel(f"info per utterance ({stat}, bits)" if r == nr - 1 else "", fontsize=8)
            ax.tick_params(axis="x", labelsize=7)
        ymax = max(ax.get_ylim()[1] for ax in axes[r])
        for ax in axes[r]:
            ax.set_ylim(0, ymax)
    fig.legend(handles=[Patch(color=C_HUMAN, alpha=0.5, label="Human witness"),
                        Patch(color=C_AI, alpha=0.5, label="AI witness")],
               loc="upper right", ncol=2, fontsize=9, frameon=False, bbox_to_anchor=(1, 1.01))
    fig.suptitle(f"Human vs AI utterance information ({stat}); KL with {n_bins} bins", x=0.01, y=1.015, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_winrate_lines(long, metric, stat, out):
    styles, pans = method_styles(long), panels(long)
    xt, xl = xtick_info(long)
    ymax = long[metric].max() * 1.15
    fig, axes = plt.subplots(1, len(pans), figsize=(5.0 * len(pans), 4.3), sharey=True, squeeze=False)
    for ax, (bb, panel) in zip(axes[0], pans):
        _lines(ax, panel, metric, styles, xt, xl)
        ax.set_title(f"Backbone: {bb}", fontsize=11, fontweight="bold")
        ax.set_xlabel("AI model (win rate)")
        ax.set_ylim(0, ymax)
    axes[0, 0].set_ylabel(f"{metric} vs human (lower = closer)")
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"Win rate vs {metric} ({stat})", fontsize=13)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_winrate_bars(long, metric, stat, out):
    styles, pans = method_styles(long), panels(long)
    ais = ai_sources_sorted()
    wr = win_rates()
    ymax = long[metric].max() * 1.15
    fig, axes = plt.subplots(1, len(pans), figsize=(5.0 * len(pans), 4.3), sharey=True, squeeze=False)
    for ax, (bb, panel) in zip(axes[0], pans):
        methods = list(dict.fromkeys(panel["method"]))
        width = 0.8 / len(methods)
        x = np.arange(len(ais))
        for i, method in enumerate(methods):
            g = panel[panel["method"] == method].set_index("ai").reindex(ais)
            ax.bar(x + (i - (len(methods) - 1) / 2) * width, g[metric], width * 0.95,
                   color=styles[method]["color"], label=method)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{a.replace('_', chr(10))}\n({wr[a]:.0%})" for a in ais], fontsize=7)
        ax.set_title(f"Backbone: {bb}", fontsize=11, fontweight="bold")
        ax.set_xlabel("AI model (win rate), high -> low")
        ax.set_ylim(0, ymax)
        ax.grid(axis="y", alpha=0.3)
    axes[0, 0].set_ylabel(f"{metric} vs human (lower = closer)")
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"{metric} by AI model ({stat})", fontsize=13)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_all_metrics_grid(long, stat, out):
    styles, pans = method_styles(long), panels(long)
    xt, xl = xtick_info(long)
    fig, axes = plt.subplots(len(METRICS), len(pans), figsize=(5.0 * len(pans), 3.6 * len(METRICS)), squeeze=False)
    for r, metric in enumerate(METRICS):
        ymax = long[metric].max() * 1.15
        for c, (bb, panel) in enumerate(pans):
            ax = axes[r, c]
            _lines(ax, panel, metric, styles, xt, xl if r == len(METRICS) - 1 else [""] * len(xt))
            ax.set_ylim(0, ymax)
            if r == 0:
                ax.set_title(f"Backbone: {bb}", fontsize=11, fontweight="bold")
            ax.set_ylabel(f"{metric} (lower = closer)" if c == 0 else "")
            ax.set_xlabel("AI model (win rate)" if r == len(METRICS) - 1 else "")
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"Win rate vs distance to human (KL / JSD / EMD), {stat}", fontsize=13)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 메인
# =============================================================================
def main(stat="mean", n_bins=N_BINS):
    os.makedirs(RESULT_DIR, exist_ok=True)
    df = load_info(witness_only=True)
    cols = sort_cols(info_columns(df, stat), stat)
    if not cols:
        raise SystemExit(f"'{stat}' 정보량 컬럼이 없습니다. 02_compute_info.py 를 먼저 실행하세요.")
    ais = ai_sources_sorted()
    wr = win_rates()
    out = lambda name: os.path.join(RESULT_DIR, name)

    print("=" * 70)
    print(f"Witness utterances: {len(df)} | stat = {stat} | bins = {n_bins}")
    print("Methods:", ", ".join(c[: -len(f'_{stat}')] for c in cols))
    print("AI win rate (judged human):", {a: round(wr[a], 2) for a in ais})

    # 1. 출처별 기술통계
    desc = describe(df, cols)
    desc.to_csv(out(f"describe_{stat}.csv"))
    print("\n[1] Mean information per utterance by source")
    print(desc.xs("mean", axis=1, level=1).round(2).to_string())

    # 2. 분포 거리 (Human vs AI)
    long = summarize(df, cols, stat, n_bins)
    wide = to_wide(long, stat)
    wide.to_csv(out(f"summary_{stat}.csv"), index=False)
    for m in METRICS:
        t = long.pivot_table(index=["backbone", "method"], columns="ai", values=m, sort=False).reindex(columns=ais)
        print(f"\n[2] {m}(human || ai)  rows = method, columns = AI model (win rate high -> low)")
        print(t.round(3).to_string())

    # 3. 승률 vs 거리 상관
    corr = correlations(long)
    corr.to_csv(out(f"correlation_{stat}.csv"), index=False)
    print(f"\n[3] Correlation of win rate with distance (n = {len(ais)} AI models); negative = closer to human wins more")
    for val, name in [("spearman_rho", "Spearman rho"), ("spearman_p", "Spearman p")]:
        t = corr.pivot_table(index=["backbone", "method"], columns="metric", values=val, sort=False)[METRICS]
        print(f"  -- {name}")
        print(t.round(3).to_string())

    # 4. 그림
    plot_distributions(df, cols, stat, long, n_bins, out(f"distributions_{stat}.png"))
    for m in METRICS:
        plot_winrate_lines(long, m, stat, out(f"winrate_lines_{m}_{stat}.png"))
        plot_winrate_bars(long, m, stat, out(f"winrate_bars_{m}_{stat}.png"))
    plot_all_metrics_grid(long, stat, out(f"all_metrics_grid_{stat}.png"))

    print(f"\nSaved to {RESULT_DIR}/")
    for f in sorted(os.listdir(RESULT_DIR)):
        if f.endswith(f"_{stat}.csv") or f.endswith(f"_{stat}.png"):
            print("  ", f)
    return long, corr


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stat", default="mean", choices=["mean", "sum"], help="발화별 평균 / 합 중 어느 정보량을 비교할지")
    ap.add_argument("--bins", type=int, default=N_BINS, help="히스토그램 bin 수 (KL / JSD 용)")
    args = ap.parse_args()
    main(args.stat, args.bins)
