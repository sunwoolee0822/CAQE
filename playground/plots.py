"""모든 시각화를 한 파일로: 함수 하나 = 그림 하나. 이 파일을 그냥 실행하면 입력 CSV가 있는 것만 전부 그린다.

    plot_pair_neg_rate() <- grid_{BACKBONE}_{TAG}.csv    -> (EXP1: lift over permutation + cluster size)
    plot_grid_pwc()   <- grid_pwc_{BACKBONE}_{TAG}.csv   -> (P(w|c))

"""

import csv
import matplotlib
import matplotlib.pyplot as plt
import common as cm

matplotlib.rcParams["font.family"] = "Noto Sans CJK JP"  # matplotlib은 이 ttc를 JP 이름으로만 등록하지만 한글 글리프 포함
matplotlib.rcParams["axes.unicode_minus"] = False


BLUE = "#2F4B7C"
GRAY = "#C9CDD4"
GREEN = "#4E7A51"
AMBER = "#B5651D"

"""EXP1 (2단): 우연(permuted) 대비 lift(ratio) vs K, cluster 크기(쏠림) vs K.

절대 rate는 K 커질수록 떨어져서 오독되기 쉬워서 안 그리고, permuted로 나눈 lift만 본다."""
def plot_pair_neg_rate():
    csv_path = cm.OUT_DIR / f"grid_{cm.BACKBONE}_{cm.TAG}.csv"
    png_path = cm.OUT_DIR / f"pair_neg_rate_{cm.BACKBONE}_{cm.TAG}.png"

    rows = list(csv.DictReader(csv_path.open()))
    ks = [int(r["k"]) for r in rows] 
    print(f"CSV <- {csv_path}  (K {len(ks)}개: {ks})")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))

    ax = axes[0]
    pair_lift = [float(r["pair_lift"]) for r in rows]
    neg_lift = [float(r["neg_lift"]) for r in rows]
    pair_over_neg = [float(r["pair_over_neg"]) for r in rows]
    ax.plot(ks, pair_lift, marker="o", ms=5, color=BLUE, label="pair_rate / permuted")
    ax.plot(ks, neg_lift, marker="s", ms=5, color=GRAY, markeredgecolor="#9AA0A8", label="neg_rate / permuted")
    ax.plot(ks, pair_over_neg, marker="^", ms=5, color=AMBER, label="pair_rate / neg_rate")
    # permuted / permuted = 1 이 baseline 자체. 이 선 위면 우연보다 더 자주 같은 클러스터.
    ax.axhline(1.0, color="#555", linestyle="--", linewidth=0.9, zorder=1,
               label="permuted / permuted = 1 (chance)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_yticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
    ax.set_xlabel("K")
    ax.set_ylabel("ratio")
    ax.set_title("lift over permutation baseline", fontsize=11, pad=10)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    ax.grid(alpha=0.25, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    size_median = [float(r["size_median"]) for r in rows]
    tar_size_median = [float(r["tar_cluster_size_median"]) for r in rows]
    ax.plot(ks, size_median, marker="o", ms=5, color=GREEN, label="all clusters")
    ax.plot(ks, tar_size_median, marker="s", ms=5, color=AMBER, label="CoinCo target clusters")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_xlabel("K")
    ax.set_ylabel("cluster size, median (rows)")
    ax.set_title("cluster size skew", fontsize=11, pad=10)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    ax.grid(alpha=0.25, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    print(f"PNG -> {png_path}")


"""K x P(w|c) 그리드 결과 (3단): sub_mass vs K, mrr vs K, zero_frac + tar_rank vs K."""
def plot_grid_pwc():
    csv_path = cm.OUT_DIR / f"grid_pwc_{cm.BACKBONE}_{cm.TAG}.csv"
    png_path = cm.OUT_DIR / f"grid_pwc_{cm.BACKBONE}_{cm.TAG}.png"

    rows = list(csv.DictReader(csv_path.open()))
    ks = sorted({int(r["k"]) for r in rows})
    conditions = []  # CSV 등장 순서 유지 (cluster, unigram, random_c)
    for r in rows:
        if r["condition"] not in conditions:
            conditions.append(r["condition"])
    print(f"CSV <- {csv_path}  (K {len(ks)}개: {ks}, condition: {conditions})")

    def series(condition, col):
        by_k = {int(r["k"]): float(r[col]) for r in rows if r["condition"] == condition and r["n"] == "all"}
        return [by_k[k] for k in ks]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    ax = axes[0]
    for c in conditions:
        ax.plot(ks, series(c, "sub_mass"), marker="o", label=c)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_xlabel("K")
    ax.set_ylabel("sub_mass")
    ax.set_title("substitute probability mass (n=all)")
    ax.legend(bbox_to_anchor=(0.5, -0.15), loc="upper center", ncol=len(conditions))
    ax.grid(alpha=0.3)

    ax = axes[1]
    for c in conditions:
        ax.plot(ks, series(c, "mrr"), marker="o", label=c)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_xlabel("K")
    ax.set_ylabel("MRR")
    ax.set_title("mean reciprocal rank (n=all)")
    ax.legend(bbox_to_anchor=(0.5, -0.15), loc="upper center", ncol=len(conditions))
    ax.grid(alpha=0.3)

    # tar_rank는 K 전 구간에서 47~137 (3배 미만)이라 log scale이면 tick만 어색해짐 -> linear로 고정.
    ax = axes[0]
    zero_frac = series("cluster", "zero_frac")
    tar_rank = series("cluster", "tar_rank")

    l1 = ax.plot(ks, zero_frac, marker="o", color="tab:red", label="zero_frac")
    ax.set_xscale("log")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_xlabel("K")
    ax.set_ylabel("zero_frac", color="tab:red")
    ax.tick_params(axis="y", labelcolor="tab:red")
    ax.set_title("cluster: zero_frac vs target rank")
    ax.grid(alpha=0.3)

    ax2 = ax.twinx()
    l2 = ax2.plot(ks, tar_rank, marker="s", color="tab:purple", label="tar_rank (median)")
    ax2.set_ylabel("target rank (median)", color="tab:purple")
    ax2.tick_params(axis="y", labelcolor="tab:purple")

    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], bbox_to_anchor=(0.5, -0.15), loc="upper center", ncol=2)

    fig.suptitle(f"K x P(w|c) grid  ({cm.BACKBONE}, {cm.TAG}, masked)")
    fig.tight_layout()
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    print(f"PNG -> {png_path}")


"""EXP3: held-out ΔLogLik per token vs K. 왼쪽: baseline(B, surprisal 포함) 너머의 이득 -- H_word(K 무관, 수평선),
H_cluster, H_within, random partition. 오른쪽: B+H_word 너머 H_cluster의 *추가* 이득 vs random partition (핵심 비교).
y = log(rt_gmean). 0선 위 = held-out 예측 개선. 오차막대 = 토큰별 ΔLL의 표준오차."""
def plot_exp3_dll(yname="log_gmean"):
    csv_path = cm.OUT_DIR / f"exp3_dll_{cm.BACKBONE}_{cm.TAG}.csv"
    png_path = cm.OUT_DIR / f"exp3_dll_{cm.BACKBONE}_{cm.TAG}_{yname}.png"
    rows = [r for r in csv.DictReader(csv_path.open()) if r["y"] == yname]
    ks = sorted({int(r["k"]) for r in rows})
    print(f"CSV <- {csv_path}  (K {len(ks)}개: {ks}, y={yname})")

    def series(comp):
        by_k = {int(r["k"]): r for r in rows if r["comparison"] == comp}
        return [float(by_k[k]["dll_mean"]) * 1e3 for k in ks], [float(by_k[k]["dll_se"]) * 1e3 for k in ks]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    panels = [
        ("beyond baseline B", [("Hw|B", "H_word", GREEN, "^"), ("Hc|B", "H_cluster", BLUE, "o"),
                               ("Hwi|B", "H_within", AMBER, "s"), ("Hr|B", "random partition", GRAY, "D")]),
        ("beyond B + H_word", [("Hc|B+Hw", "H_cluster", BLUE, "o"), ("Hr|B+Hw", "random partition", GRAY, "D")]),
    ]
    for ax, (title, lines) in zip(axes, panels):
        for comp, label, color, marker in lines:
            m, se = series(comp)
            ax.errorbar(ks, m, yerr=se, marker=marker, ms=5, color=color, linewidth=1.5, capsize=2, label=label,
                        markeredgecolor="#9AA0A8" if color == GRAY else color)
        ax.axhline(0.0, color="#555", linestyle="--", linewidth=0.9, zorder=1)
        ax.set_xscale("log")
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.set_xlabel("K")
        ax.set_title(title, fontsize=11, pad=10)
        ax.legend(fontsize=8, frameon=False)
        ax.grid(axis="y", color="#E5E7EB", linewidth=0.6)
    axes[0].set_ylabel("held-out ΔLogLik per token (×1e3)")
    fig.suptitle(f"EXP3  y = {yname}, 10-fold CV by sentence", fontsize=11)
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    print(f"PNG -> {png_path}")


ALL_PLOTS = [plot_pair_neg_rate, plot_exp3_dll]

if __name__ == "__main__":
    for fn in ALL_PLOTS:
        print(f"--- {fn.__name__} ---")
        try:
            fn()
        except FileNotFoundError as e:
            print(f"  skip (입력 CSV 없음): {e}")
