"""
    03_analyze : 인간 증인과 AI 증인의 발화 surprisal 분포 거리(KL / JSD / EMD)를 구하고 AI 승률과의 관계를 낸다.
    실행 : python 03_analyze.py [bb=bert] [ctx=256|512] [stat=sum] [bins=50] [k=1000,8000]
    입력 : outputs/<bb>/utt_scores{_ctxN}.csv, data/raw/tt_transcripts.csv (승률)
    출력 : results/<bb>/ 의 표 (describe_, summary_, correlation_) 와 그림 (distributions_, winrate_lines_, all_metrics_grid_)
    backbone · 문맥 · 시드를 모아 시드 평균을 낸 표는 results/all/ 에 있다 (2026-12-02 에 한 번 만든 것. 만드는 코드는 두지 않았다).
"""

import re
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns
from scipy.stats import entropy, wasserstein_distance, spearmanr, pearsonr
from scipy.spatial.distance import jensenshannon

import common as tt

cm = tt.cm
STAT = next((a[5:] for a in sys.argv[1:] if a.startswith("stat=")), "mean")
assert STAT in ("mean", "sum")
N_BINS = next((int(a[5:]) for a in sys.argv[1:] if a.startswith("bins=")), 30)
SHOW_K = next(([int(x) for x in a[2:].split(",")] for a in sys.argv[1:] if a.startswith("k=")), [1000, 8000])  # 분포 그림에 넣을 K
SMOOTH = 1e-10
RESULT_DIR = tt.TT_DIR / "results" / cm.HF_BACKBONE
FILE_TAG = f"{STAT}{tt.TAG}"

DISTS = ["KL", "JSD", "EMD"]
pal = tt.pal  # 프로젝트 공용 색: S_freq 회색, S_llm 초록, S_cluster 빨강 (K 가 클수록 진함), 증인마다 고정 색, 인간 검정
C_HUMAN = pal.AI["human"]
BASE_STYLE = {m: pal.MEASURE_STYLE[m] for m in ("S_freq", "S_llm")}
MARKERS = ["o", "^", "D", "v", "P", "*"]
METRIC_RE = re.compile(r"^(?P<group>S_cluster(?:_m1)?)_k(?P<k>\d+)$")


def parse_metric(m):
    """'S_cluster_m1_k1000' -> ('S_cluster_m1', 1000, 'K=1,000') / 'S_llm' -> ('-', nan, 'S_llm')"""
    r = METRIC_RE.match(m)
    return (r["group"], int(r["k"]), f"K={int(r['k']):,}") if r else ("-", np.nan, m)


def metrics_in(df):
    """utt_scores 의 지표 이름: S_freq, S_llm, S_cluster_k* (K 오름차순), S_cluster_m1_k*"""
    have = {c[: -len(f"_{STAT}")] for c in df.columns if c.endswith(f"_{STAT}")}
    out = [m for m in ("S_freq", "S_llm") if m in have]
    for g in ("S_cluster", "S_cluster_m1"):
        out += sorted((m for m in have if parse_metric(m)[0] == g), key=lambda m: parse_metric(m)[1])
    return out


# 거리 / 통계 --------------------------------------------------


def distances(p, q):
    """Human(p) vs AI(q) 분포 거리."""
    p, q = pd.Series(p).dropna().values, pd.Series(q).dropna().values
    if len(p) < 5 or len(q) < 5:
        return dict(KL=np.nan, JSD=np.nan, EMD=np.nan)
    emd = wasserstein_distance(p, q)
    lo, hi = min(p.min(), q.min()), max(p.max(), q.max())
    if lo == hi:
        return dict(KL=0.0, JSD=0.0, EMD=emd)
    bins = np.linspace(lo, hi, N_BINS + 1)
    pc, _ = np.histogram(p, bins=bins)
    qc, _ = np.histogram(q, bins=bins)
    pp = (pc + SMOOTH) / (pc + SMOOTH).sum()
    qq = (qc + SMOOTH) / (qc + SMOOTH).sum()
    return dict(KL=entropy(pp, qq), JSD=jensenshannon(pp, qq), EMD=emd)


def summarize(df, metrics, ais, wr):
    """long 포맷: 한 행 = (AI 모델, 지표) 의 KL / JSD / EMD"""
    human = df[df["source"] == "human"]
    rows = []
    for ai in ais:
        sub = df[df["source"] == ai]
        for m in metrics:
            group, k, label = parse_metric(m)
            col = f"{m}_{STAT}"
            rows.append(dict(ai=ai, win_rate=wr[ai], metric=m, group=group, K=k, label=label, n_human=int(human[col].notna().sum()), n_ai=int(sub[col].notna().sum()),
                             mean_human=human[col].mean(), mean_ai=sub[col].mean(), **distances(human[col], sub[col])))
    return pd.DataFrame(rows)


def correlations(long):
    """지표 x 거리별: 승률과 거리의 상관 (AI 모델이 관측 단위). + 승률과 AI 평균값 자체의 상관 (dist = 'mean')."""
    rows = []
    for m, g in long.groupby("metric", sort=False):
        for dist in DISTS + ["mean_ai"]:
            g2 = g.dropna(subset=[dist])
            if len(g2) < 3:
                continue
            rho, p_s = spearmanr(g2["win_rate"], g2[dist])
            r, p_p = pearsonr(g2["win_rate"], g2[dist])
            rows.append(dict(metric=m, dist=dist, n=len(g2), spearman_rho=rho, spearman_p=p_s, pearson_r=r, pearson_p=p_p))
    return pd.DataFrame(rows)


# 그림 --------------------------------------------------


def panels(long):
    """패널 = S_cluster 변형 하나. 그 변형의 K 별 선 + 기준선(S_freq, S_llm)."""
    base = long[long["group"] == "-"]
    groups = [g for g in ("S_cluster", "S_cluster_m1") if g in set(long["group"])]
    return [(g, pd.concat([base, long[long["group"] == g]])) for g in groups] or [("S_freq / S_llm", base)]


def line_styles(long):
    ks = sorted(long["K"].dropna().unique())
    cmap = plt.get_cmap(pal.K_CMAP)
    styles = dict(BASE_STYLE)
    for i, k in enumerate(ks):
        styles[f"K={int(k):,}"] = dict(color=cmap(0.35 + 0.6 * i / max(1, len(ks) - 1)), marker=MARKERS[i % len(MARKERS)], ls="-")
    return styles


def draw_lines(ax, panel, dist, styles, xticks, xlabels):
    for label, g in panel.groupby("label", sort=False):
        g = g.sort_values("win_rate")
        ax.plot(g["win_rate"], g[dist], lw=1.8, ms=6, label=label, **styles[label])
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels, fontsize=7, rotation=60, ha="right")
    ax.set_xlim(min(xticks) - 0.04, max(xticks) + 0.04)
    ax.grid(alpha=0.3)


def plot_winrate(long, dists, out):
    styles, pans = line_styles(long), panels(long)
    wr = long.drop_duplicates("ai").sort_values("win_rate")
    xt, xl = wr["win_rate"].tolist(), [f"{a} ({w:.2f})" for a, w in zip(wr["ai"], wr["win_rate"])]
    fig, axes = plt.subplots(len(dists), len(pans), figsize=(5.4 * len(pans), 3.9 * len(dists)), squeeze=False)
    for r, dist in enumerate(dists):
        ymax = long[dist].max() * 1.15
        for c, (name, panel) in enumerate(pans):
            ax = axes[r, c]
            draw_lines(ax, panel, dist, styles, xt, xl if r == len(dists) - 1 else [""] * len(xt))
            ax.set_ylim(0, ymax)
            if r == 0:
                ax.set_title(name, fontsize=11, fontweight="bold")
            ax.set_ylabel(f"{dist} vs human (lower = closer)" if c == 0 else "")
            ax.set_xlabel("AI model (win rate)" if r == len(dists) - 1 else "")
    axes[0, -1].legend(*axes[0, 0].get_legend_handles_labels(), fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0)  # 범례는 그래프 밖 (오른쪽)
    fig.suptitle(f"Win rate vs distance to human ({' / '.join(dists)}); {cm.HF_BACKBONE}, {FILE_TAG}", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_distributions(df, metrics, long, ais, wr, out):
    human = df[df["source"] == "human"]
    nr, nc = len(metrics), len(ais)
    fig, axes = plt.subplots(nr, nc, figsize=(3.0 * nc, 2.2 * nr), squeeze=False)
    for r, m in enumerate(metrics):
        col = f"{m}_{STAT}"
        lo, hi = df[col].dropna().quantile([0.005, 0.995])
        hv = human[col].dropna()
        for c, ai in enumerate(ais):
            ax = axes[r, c]
            av = df.loc[df["source"] == ai, col].dropna()
            sns.kdeplot(hv, ax=ax, fill=True, color=C_HUMAN, alpha=0.35, lw=1.2, clip=(lo, hi))
            C_AI = pal.AI.get(ai, "#eb6834")
            sns.kdeplot(av, ax=ax, fill=True, color=C_AI, alpha=0.35, lw=1.2, clip=(lo, hi))
            ax.axvline(hv.mean(), color=C_HUMAN, ls="--", lw=1)
            ax.axvline(av.mean(), color=C_AI, ls="--", lw=1)
            kl = long.loc[(long["ai"] == ai) & (long["metric"] == m), "KL"].iloc[0]
            ax.set_title((f"{ai} (win {wr[ai]:.0%})\n" if r == 0 else "") + f"KL={kl:.3f}", fontsize=8)
            ax.set_xlim(lo, hi)
            ax.set_yticks([])
            ax.set_ylabel(m.replace("_k", "\nK=") if c == 0 else "", fontsize=8, fontweight="bold")
            ax.set_xlabel(f"surprisal per utterance ({STAT}, nats)" if r == nr - 1 else "", fontsize=8)
            ax.tick_params(axis="x", labelsize=7)
        ymax = max(ax.get_ylim()[1] for ax in axes[r])
        for ax in axes[r]:
            ax.set_ylim(0, ymax)
    fig.legend(handles=[Patch(color=C_HUMAN, alpha=0.5, label="Human witness")] + [Patch(color=pal.AI.get(a, "#eb6834"), alpha=0.5, label=a) for a in ais],
               loc="upper right", ncol=len(ais) + 1, fontsize=8, frameon=False, bbox_to_anchor=(1, 1.01))
    fig.suptitle(f"Human vs AI utterance surprisal ({cm.HF_BACKBONE}, {FILE_TAG}); KL with {N_BINS} bins", x=0.01, y=1.015, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


# 메인 --------------------------------------------------

if __name__ == "__main__":
    assert tt.UTT_SCORES_PATH.exists(), f"{tt.UTT_SCORES_PATH} 없음: 먼저 python 02_compute.py"
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(tt.UTT_SCORES_PATH)
    df = df[df["role"] == "witness"].reset_index(drop=True)
    metrics = metrics_in(df)
    wr = tt.win_rates()
    ais = [a for a in tt.ai_sources_sorted() if a in set(df["source"])]
    out = lambda name: RESULT_DIR / name.replace("<tag>", FILE_TAG)
    pd.set_option("display.width", 250)

    print("=" * 70)
    print(f"{tt.UTT_SCORES_PATH.name}: 증인 발화 {len(df):,} | stat = {STAT} | bins = {N_BINS} | 지표 {len(metrics)}개")
    print("AI 승률 (인간으로 판정된 비율):", {a: round(wr[a], 2) for a in ais})

    # 1. 출처별 기술통계
    cols = [f"{m}_{STAT}" for m in metrics]
    order = ["human"] + ais
    desc = df.groupby("source")[cols].agg(["mean", "std"]).reindex(order)
    desc.insert(0, ("n", ""), df.groupby("source").size().reindex(order))
    desc.to_csv(out("describe_<tag>.csv"))
    print(f"\n[1] 출처별 평균 (발화별 {STAT}, nat)")
    print(desc.xs("mean", axis=1, level=1).rename(columns=lambda c: c[: -len(f"_{STAT}")]).round(2).to_string())

    # 2. 분포 거리 (Human vs AI)
    long = summarize(df, metrics, ais, wr)
    wide = long.pivot_table(index=["ai", "win_rate"], columns="metric", values=DISTS)
    wide.columns = [f"{m}_{d}" for d, m in wide.columns]
    wide = wide[[f"{m}_{d}" for m in metrics for d in DISTS]].sort_index(level="win_rate", ascending=False).reset_index()
    wide.to_csv(out("summary_<tag>.csv"), index=False)
    for d in DISTS:
        t = long.pivot_table(index="metric", columns="ai", values=d, sort=False).reindex(columns=ais)
        print(f"\n[2] {d}(human || ai)   행 = 지표, 열 = AI (승률 높은 순)")
        print(t.round(3).to_string())

    # 3. 승률 vs 거리 상관
    corr = correlations(long)
    corr.to_csv(out("correlation_<tag>.csv"), index=False)
    print(f"\n[3] 승률과의 Spearman 상관 (n = {len(ais)} AI). KL/JSD/EMD 열: 음수 = 인간 분포에 가까울수록 승률 높음. mean_ai 열: 양수 = surprisal 이 클수록 승률 높음")
    for val in ("spearman_rho", "spearman_p"):
        print(f"  -- {val}")
        print(corr.pivot_table(index="metric", columns="dist", values=val, sort=False)[DISTS + ["mean_ai"]].round(3).to_string())

    # 4. 그림
    shown = [m for m in metrics if parse_metric(m)[0] == "-" or parse_metric(m)[1] in SHOW_K]
    if tt.SEED is None:  # seed=N 은 표만 낸다 (그림은 기본 시드 것만 둔다. 시드 평균은 results/all/)
        plot_distributions(df, shown, long, ais, wr, out("distributions_<tag>.png"))
        for d in DISTS:
            plot_winrate(long, [d], out(f"winrate_lines_{d}_<tag>.png"))
        plot_winrate(long, DISTS, out("all_metrics_grid_<tag>.png"))
    print(f"\nSaved to {RESULT_DIR}/: " + ", ".join(sorted(p.name for p in RESULT_DIR.iterdir() if FILE_TAG in p.name and (tt.TAG or "_ctx" not in p.name))))
