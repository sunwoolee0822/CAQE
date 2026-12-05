"""
    build_summary : 세 실험의 결과를 backbone 8개 × K-means 시드 4개(42, 1, 2, 3)로 모아 표(CSV)와 그림을 만든다. 새로 계산하는 것은 없다.
    실행 : python summary_figs/build_summary.py
    입력 : playground/outputs/<bb>/coinco/, lmm/ (swap_m1.csv, seed_m1.csv, seed_m1_ctx.csv), turing_test/results/<bb>/
    출력 : summary_figs/tables/*.csv, summary_figs/*.png   색은 playground/common.py 의 PAL (프로젝트 공용)
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "playground"))
import common as _cm  # noqa: E402

pal = _cm.PAL  # 프로젝트 공용 색
P, T = ROOT / "playground" / "outputs", ROOT / "turing_test" / "results"
OUT = Path(__file__).parent
TAB = OUT / "tables"
TAB.mkdir(parents=True, exist_ok=True)
BBS, MLM = pal.BACKBONES, pal.MLM
STAGS = ["", "_s1", "_s2", "_s3"]  # 시드 42, 1, 2, 3
KS = [500, 1000, 2000, 4000, 8000, 16000]
AIS = pal.AIS  # 승률 내림차순
CEN = {"l2r": "cluster", "m1": "cluster_m1", "ctx256": "ctx256", "ctx512": "ctx512"}
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})


def stack(frames):
    a = np.stack([f.values for f in frames])
    return (pd.DataFrame(a.mean(0), index=frames[0].index, columns=frames[0].columns), pd.DataFrame(a.std(0), index=frames[0].index, columns=frames[0].columns))


# 1. CoinCo --------------------------------------------------
rows = []
for bb in BBS:
    w = pd.read_csv(P / bb / "coinco" / "win_rate_masked.csv").set_index("K")
    fs = [pd.read_csv(P / bb / "coinco" / f"lift_masked{t}.csv").set_index("K")[["lift_sub", "lift_neg"]] for t in STAGS if (P / bb / "coinco" / f"lift_masked{t}.csv").exists()]
    m, s = stack(fs)
    for k in KS:
        rows.append({"backbone": bb, "K": k, "n_items": int(w.at[k, "n_items"]), "n_seeds": len(fs), "win_rate": w.at[k, "win_rate"], "win_rate_seed_sd": w.at[k, "win_rate_seed_sd"],
                     "shuffle": w.at[k, "shuffle_mean"], "lift_win": w.at[k, "lift_win"], "lift_dp": w.at[k, "lift_dp"],
                     "lift_sub": m.at[k, "lift_sub"], "lift_sub_sd": s.at[k, "lift_sub"], "lift_neg": m.at[k, "lift_neg"], "lift_neg_sd": s.at[k, "lift_neg"]})
coinco = pd.DataFrame(rows)
coinco.to_csv(TAB / "coinco.csv", index=False)

from matplotlib.lines import Line2D  # noqa: E402

# 한 그림에 8개 backbone. MLM = 파랑 계열, NTP = 금색 계열. 실선 = 대체어, 점선 = negative. 범례는 그림 밖.
BB_COL = pal.BACKBONE
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
for ax, group, title in ((axes[0], MLM, "MLM"), (axes[1], BBS[3:], "NTP")):
    for bb in group:
        d = coinco[coinco.backbone == bb]
        ax.errorbar(range(6), d.lift_sub, yerr=d.lift_sub_sd, marker="o", ms=4, lw=1.6, ls="-", capsize=2, color=BB_COL[bb])
        ax.errorbar(range(6), d.lift_neg, yerr=d.lift_neg_sd, marker="s", ms=3.5, lw=1.4, ls="--", capsize=2, color=BB_COL[bb])
    ax.axhline(1, color="gray", lw=0.8, ls=":")
    ax.set_yscale("log"); ax.set_ylim(0.9, 34)
    ax.set_yticks([1, 2, 3, 5, 10, 20, 30]); ax.set_yticklabels(["1", "2", "3", "5", "10", "20", "30"]); ax.minorticks_off()
    ax.set_xticks(range(6)); ax.set_xticklabels(KS); ax.set_xlabel("K"); ax.set_title(title)
axes[1].tick_params(labelleft=True)
style = [Line2D([], [], color="black", lw=1.6, ls="-", marker="o", ms=4, label="substitute / permuted"), Line2D([], [], color="black", lw=1.4, ls="--", marker="s", ms=3.5, label="negative / permuted")]
leg1 = axes[1].legend(handles=style, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, handlelength=3.2, fontsize=9)
axes[1].add_artist(leg1)
leg2 = axes[1].legend(handles=[Line2D([], [], color=BB_COL[bb], lw=2.2, label=bb) for bb in MLM], title="MLM", alignment="left",
                      loc="upper left", bbox_to_anchor=(1.02, 0.80), frameon=False, handlelength=1.6, fontsize=9)
axes[1].add_artist(leg2)
axes[1].legend(handles=[Line2D([], [], color=BB_COL[bb], lw=2.2, label=bb) for bb in BBS[3:]], title="NTP", alignment="left",
               loc="upper left", bbox_to_anchor=(1.02, 0.52), frameon=False, handlelength=1.6, fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "coinco_lift_all.png", dpi=160, bbox_inches="tight", bbox_extra_artists=(leg1, leg2)); plt.close(fig)

fig, axes = plt.subplots(2, 4, figsize=(15, 6.4), sharex=True, sharey=True)  # backbone 마다 한 칸
for ax, bb in zip(axes.flat, BBS):
    d = coinco[coinco.backbone == bb]
    ax.errorbar(range(6), d.lift_sub, yerr=d.lift_sub_sd, marker="o", ms=4, lw=1.6, ls="-", capsize=2, color=BB_COL[bb])
    ax.errorbar(range(6), d.lift_neg, yerr=d.lift_neg_sd, marker="s", ms=3.5, lw=1.4, ls="--", capsize=2, color=BB_COL[bb])
    ax.axhline(1, color="gray", lw=0.8, ls=":")
    ax.set_yscale("log"); ax.set_ylim(0.9, 34)
    ax.set_yticks([1, 2, 3, 5, 10, 20, 30]); ax.set_yticklabels(["1", "2", "3", "5", "10", "20", "30"]); ax.minorticks_off()
    ax.set_xticks(range(6)); ax.set_xticklabels(KS); ax.set_title(bb)
for ax in axes[1]:
    ax.set_xlabel("K")
fig.legend(handles=style, loc="upper center", ncol=2, frameon=False, handlelength=3.2, bbox_to_anchor=(0.5, 1.03))
fig.tight_layout(); fig.savefig(OUT / "coinco_lift_per_backbone.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# 2. Reading time --------------------------------------------------
swap, seed = [], []
for bb in BBS:
    d = pd.read_csv(P / bb / "lmm" / "swap_m1.csv")
    d = d[d.structure == "mstar"]
    for _, r in d.iterrows():
        row = {"backbone": bb, "K": int(r.K), "n": int(r.n), "S_llm": r.dBIC_Sllm_vs_freq, "S_llm_ctx256": r.get("dBIC_Sllm_ctx256_vs_freq"), "S_llm_ctx512": r.get("dBIC_Sllm_ctx512_vs_freq")}
        for tag in ("cluster", "cluster_m1", "cluster_ctx256", "cluster_ctx512"):
            row[tag.replace("cluster_ctx", "ctx")] = r.get(f"dBIC_{tag}_vs_freq")
        swap.append(row)
    for f in ("seed_m1.csv", "seed_m1_ctx.csv"):
        p = P / bb / "lmm" / f
        if not p.exists():
            continue
        g = pd.read_csv(p)
        g = g[g.structure == "mstar"]
        for (cen, k), x in g.groupby(["centroids", "K"]):
            v = x.dBIC_cluster_vs_freq
            seed.append({"backbone": bb, "centroids": CEN[cen], "K": int(k), "n_seeds": len(v), "mean": v.mean(), "sd": v.std(ddof=0), "min": v.min(), "max": v.max(), "n_better_than_freq": int((v < 0).sum())})
swap, seed = pd.DataFrame(swap), pd.DataFrame(seed)
swap.to_csv(TAB / "rt_swap_m1_seed42.csv", index=False)
seed.to_csv(TAB / "rt_seed.csv", index=False)
wins = seed.groupby(["backbone", "centroids"]).agg(better=("n_better_than_freq", "sum"), cells=("n_seeds", "sum")).reset_index()
wins["frac"] = wins.better.astype(str) + "/" + wins.cells.astype(str)
wins_tab = wins.pivot(index="backbone", columns="centroids", values="frac").reindex(BBS)[[c for c in CEN.values() if c in set(wins.centroids)]]
wins_tab.to_csv(TAB / "rt_seed_wins.csv")

# reading time 은 표만 낸다 (그림 없음)

# 3. Turing test --------------------------------------------------
DISTS = ["KL", "JSD", "EMD"]
tt = []
for bb in BBS:
    for ctx in ("", "_ctx256", "_ctx512"):
        fs = [pd.read_csv(T / bb / f"summary_mean{ctx}{t}.csv").set_index("ai").reindex(AIS) for t in STAGS if (T / bb / f"summary_mean{ctx}{t}.csv").exists()]
        if not fs:
            continue
        for dist in DISTS:
            cols = [c for c in [f"S_cluster_k{k}_{dist}" for k in KS] if c in fs[0].columns]
            m, s = stack([f[cols] for f in fs])
            for ai in AIS:
                row = {"backbone": bb, "context": ctx[1:] or "none", "dist": dist, "ai": ai, "win_rate": fs[0].at[ai, "win_rate"], "n_seeds": len(fs),
                       "S_freq": fs[0].at[ai, f"S_freq_{dist}"], "S_llm": fs[0].at[ai, f"S_llm_{dist}"]}
                for c in cols:
                    name = c[: -len(dist) - 1]
                    row[name] = m.at[ai, c]; row[name + "_sd"] = s.at[ai, c]
                tt.append(row)
tt = pd.DataFrame(tt)
tt.to_csv(TAB / "tt_distance.csv", index=False)

# IB: 시드 평균, 턴별
fs = []
for bb in BBS:
    for t in STAGS:
        p = T / bb / f"ib_trajectory{t}.csv"
        if p.exists():
            fs.append(pd.read_csv(p)[["method", "source", "turn", "X", "Y_Actual", "Y_Judge"]].assign(backbone=bb, seed=t or "_s42"))
g = pd.concat(fs).groupby(["method", "backbone", "source", "turn"], sort=False)
ibt = g[["X", "Y_Actual", "Y_Judge"]].agg(["mean", "std"])
ibt.columns = [f"{v}{'_sd' if st == 'std' else ''}" for v, st in ibt.columns]
ibt = ibt.join(g["seed"].nunique().rename("n_seeds")).reset_index()
ibt.to_csv(TAB / "ib_turns.csv", index=False)
ib = ibt[(ibt.method == "cluster_m1_k1000") & (ibt.turn <= 4) & (ibt.source != "human")].groupby(["backbone", "source"], sort=False)[["X", "Y_Actual", "Y_Judge"]].mean().reset_index().rename(columns={"source": "ai"})
ib.to_csv(TAB / "ib.csv", index=False)

wr = tt[(tt.backbone == "bert") & (tt.context == "none") & (tt.dist == "KL")].set_index("ai").win_rate.reindex(AIS)
XT = [f"{a}\n({wr[a]:.2f})" for a in AIS]

# 그림: 거리(KL) 와 AI. backbone 마다 한 칸. 가로 = AI (승률 높은 순), 세로 = KL(human || AI). 선 = 정보량.
fig, axes = plt.subplots(2, 4, figsize=(17, 7.6), sharey=True)
for ax, bb in zip(axes.flat, BBS):
    g = tt[(tt.backbone == bb) & (tt.context == "none") & (tt.dist == "KL")].set_index("ai").reindex(AIS)
    ax.plot(range(6), g.S_freq, lw=1.6, ms=5, label="S_freq", **pal.MEASURE_STYLE["S_freq"])
    ax.plot(range(6), g.S_llm, lw=1.6, ms=5, label="S_llm", **pal.MEASURE_STYLE["S_llm"])
    ax.errorbar(range(6), g.S_cluster_k1000, yerr=g.S_cluster_k1000_sd, lw=1.8, ms=5, capsize=2, label="S_cluster (K = 1000, mean ± sd of 4 seeds)", **pal.MEASURE_STYLE["S_cluster"])
    ax.set_title(bb, fontsize=11); ax.set_xticks(range(6)); ax.set_xticklabels(XT, rotation=40, ha="right", fontsize=7.5)
for ax in axes[:, 0]:
    ax.set_ylabel("KL(human || AI)   lower = closer to human")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.965), fontsize=10)
fig.suptitle("Turing test: how far each AI witness is from human witnesses (utterance-mean surprisal, no context).  AI ordered by win rate (in parentheses)", y=1.0, fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(OUT / "tt_kl_winrate.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# 그림: IB 궤적. backbone 마다 한 칸, 턴 2 -> 6. 색 = AI 증인.
from matplotlib.lines import Line2D as L2  # noqa: E402
for ycol, yname, fname in (("Y_Actual", "Y_Actual = I(symbol ; human vs AI)   higher = easier to tell from human", "ib_trajectory_Y_Actual.png"),
                           ("Y_Judge", "Y_Judge = I(symbol ; interrogator's verdict)", "ib_trajectory_Y_Judge.png")):
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.2), sharex=True, sharey=True)
    for ax, bb in zip(axes.flat, BBS):
        d = ibt[(ibt.method == "cluster_m1_k1000") & (ibt.backbone == bb) & ibt.turn.between(2, 6)]
        for ai in AIS:
            q = d[d.source == ai].sort_values("turn").dropna(subset=["X", ycol]); c = pal.AI[ai]
            xy = q[["X", ycol]].to_numpy()
            for i in range(len(xy) - 1):
                ax.annotate("", xy=xy[i + 1], xytext=xy[i], arrowprops=dict(arrowstyle="->", color=c, lw=1.8, shrinkA=4, shrinkB=4))
            ax.plot(xy[:, 0], xy[:, 1], "o", ms=6, color=c, zorder=3)
            for (x, y), t in zip(xy, q.turn):
                ax.text(x, y, f"  {t}", fontsize=8, color=c, va="center")
        ax.axhline(0, color="#aaaaaa", lw=0.8, ls=":"); ax.axvline(0, color="#aaaaaa", lw=0.8, ls=":"); ax.set_title(bb, fontsize=11)
    fig.supxlabel("X = I(turn-1 symbol ; turn-n symbol)   higher = more of the first turn carried over", fontsize=11)
    fig.supylabel(yname, fontsize=11)
    fig.legend(handles=[L2([], [], color=pal.AI[a], marker="o", lw=1.8, label=f"{a} ({wr[a]:.2f})") for a in AIS], loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.965), fontsize=10)
    fig.suptitle("IB trajectory per backbone: each AI witness from turn 2 to turn 6 (numbers = turn).  cluster_m1, K = 1000, mean of 4 seeds, shuffle-corrected bits", y=1.0, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(OUT / fname, dpi=140, bbox_inches="tight"); plt.close(fig)

pd.set_option("display.width", 200)
print("reading time: (시드 × K) 칸 중 S_cluster 가 S_freq 보다 나은 칸\n", wins_tab.to_string())
print("\nsaved:", ", ".join(sorted(p.name for p in OUT.glob("*.png"))), "| tables:", ", ".join(sorted(p.name for p in TAB.glob("*.csv"))))
