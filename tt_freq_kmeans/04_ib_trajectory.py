"""
04. IB 궤적 (Information Bottleneck 식 경로)
    턴 n 이 진행될수록  x = 문맥 유지 (1턴과의 상호정보량),  y = 인간과의 구별 가능성 (라벨과의 상호정보량) 이
    어떻게 움직이는지 AI 모델별로 그립니다. (code_old/utils_info.py 의 run_ib_experiment / plot_ib_trajectory 에 대응)

단어를 이산 기호 s(w) 로 바꾼 뒤 Shannon 상호정보량(bit)으로 계산합니다.
  기호      : kmeans_<backbone>_K<k> 의 클러스터 ID (02 결과) 또는 freq = 단어 자체
  X         : I(S_T1 ; S_Wn)   같은 대화 안에서 1턴 단어(질문자 + 증인, --t1 로 변경)의 기호와
                               n턴 증인 단어의 기호 사이의 MI. 대화마다 (1턴 단어, n턴 단어) 쌍을 모두 만들고
                               대화별 가중치를 같게 둠                           -> "context retention"
  Y_Actual  : I(S_Wn ; Actual) n턴 증인 단어 기호와 {인간 증인, 이 AI} 라벨 사이의 MI   -> "discriminability (actual)"
  Y_Judge   : I(S_Wn ; Vote)   이 증인의 n턴 단어 기호와 판정자 판정 {human, ai} 사이의 MI -> "discriminability (judge)"

plug-in 추정치는 표본이 작을수록 과대평가되므로, 라벨(발화 단위) / 대화 짝을 섞은 기준선의 평균을 빼서
보정합니다 (--n-shuffle). csv 에는 보정 전(raw) / 기준선(null) / 보정 후 값을 모두 저장합니다.

출력 (results/)
  ib_trajectory.csv                  : method, source, turn, X, Y_Actual, Y_Judge (+ raw/null, 표본 수)
  ib_trajectory_<method>_<Y>.png     : 옛 IB_Trajectory_*.png 형식 (n >= 2, 화살표 = 턴 진행, 숫자 = 턴)
  ib_trajectory_grid.png             : 방법(행) x (Y_Actual, Y_Judge)(열)

실행 예
    python 04_ib_trajectory.py                                   # kmeans K<=1000 전부
    python 04_ib_trajectory.py --methods kmeans_BERT_K100 freq    # 방법 지정 (freq, kmeans_BERT_K8000 도 가능)
    python 04_ib_trajectory.py --t1 witness                       # 1턴 문맥을 증인 발화만으로
    python 04_ib_trajectory.py --methods freq --tag freq          # 결과 파일 이름에 _freq 를 붙여 따로 저장
"""
import os
import re
import argparse

import numpy as np
import pandas as pd
from scipy import sparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULT_DIR, RAW_CSV, SEED, load_utterances, load_word_info, win_rates, ai_sources_sorted

MAX_TURN = 6
MIN_UTT = 5                       # 이보다 발화가 적은 (source, turn) 은 NaN
C_HUMAN = "#333333"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
METHOD_RE = re.compile(r"^kmeans_(?P<bb>.+)_K(?P<k>\d+)_cluster$")


# =============================================================================
# 상호정보량
# =============================================================================
def entropy_bits(counts):
    tot = counts.sum()
    if tot <= 0:
        return 0.0
    p = counts[counts > 0] / tot
    return float(-(p * np.log2(p)).sum())


def mi_label(sym, utt_ids, label, K, n_shuffle, rng):
    """I(S ; label). label 은 발화 안에서 일정. 기준선 = 발화 단위로 라벨을 섞은 MI 의 평균."""
    total = np.bincount(sym, minlength=K).astype(float)

    def mi(lab):
        c1 = np.bincount(sym[lab == 1], minlength=K).astype(float)
        p1 = c1.sum() / total.sum()
        return entropy_bits(total) - p1 * entropy_bits(c1) - (1 - p1) * entropy_bits(total - c1)

    _, first, inv = np.unique(utt_ids, return_index=True, return_inverse=True)
    lab_u = label[first]                                     # 발화별 라벨
    raw = mi(label)
    nulls = np.array([mi(rng.permutation(lab_u)[inv]) for _ in range(n_shuffle)])
    return raw, float(nulls.mean()), float(nulls.std())


def mi_pairs(sym1, dlg1, symn, dlgn, K, n_shuffle, rng):
    """I(S1 ; Sn): 같은 대화의 (1턴 단어, n턴 단어) 쌍. 대화별 가중치 동일.
    기준선 = n턴 쪽 대화 짝을 섞은 MI 의 평균. 반환: raw, null, 대화 수"""
    def dist(sym, dlg):
        ids, inv = np.unique(dlg, return_inverse=True)
        M = sparse.csr_matrix((np.ones(len(sym)), (inv, sym)), shape=(len(ids), K))
        M = sparse.diags(1.0 / np.asarray(M.sum(1)).ravel()) @ M     # 대화별 기호 분포
        return ids, M.tocsr()

    d1, M1 = dist(sym1, dlg1)
    dn, Mn = dist(symn, dlgn)
    _, i1, i_n = np.intersect1d(d1, dn, return_indices=True)
    D = len(i1)
    if D < MIN_UTT:
        return np.nan, np.nan, np.nan, D
    M1, Mn = M1[i1], Mn[i_n]
    p = np.asarray(M1.sum(0)).ravel() / D
    q = np.asarray(Mn.sum(0)).ravel() / D

    def mi(Mn_):
        J = ((M1.T @ Mn_) / D).tocoo()
        v = J.data
        return float((v * np.log2(v / (p[J.row] * q[J.col]))).sum())

    raw = mi(Mn)
    nulls = np.array([mi(Mn[rng.permutation(D)]) for _ in range(n_shuffle)])
    return raw, float(nulls.mean()), float(nulls.std()), D


# =============================================================================
# 데이터
# =============================================================================
def available_methods(words, max_k=1000):
    out = []
    for c in words.columns:
        m = METHOD_RE.match(c)
        if m and int(m["k"]) <= max_k:
            out.append(c[: -len("_cluster")])
    return out


def symbols(words, method):
    if method == "freq":
        s = pd.factorize(words["word_lower"])[0]
    else:
        col = f"{method}_cluster"
        if col not in words.columns:
            raise SystemExit(f"{col} 없음. 02_compute_info.py 에서 해당 backbone/K 를 먼저 계산하세요.")
        s = words[col].to_numpy()
    return s.astype(int), int(s.max()) + 1


def load_words_with_meta():
    utt = load_utterances()
    words = load_word_info().merge(utt[["utt_id", "game_id", "witness", "turn"]], on="utt_id")
    words["dlg"] = words.groupby(["game_id", "witness"]).ngroup()
    raw = pd.read_csv(RAW_CSV)
    raw["witness"] = raw["witness"].str.lower()
    raw = raw.drop_duplicates(["game_id", "witness"], keep=False)          # 모호한 중복 대화 제외
    raw["vote_human"] = (raw["is_human"] == raw["is_correct"])               # 판정자가 '인간'이라고 한 대화
    return words.merge(raw[["game_id", "witness", "vote_human"]], on=["game_id", "witness"], how="left")


# =============================================================================
# 계산
# =============================================================================
def compute(words, methods, t1_roles, n_shuffle, max_turn):
    rng = np.random.default_rng(SEED)
    wr = win_rates()
    sources = ["human"] + ai_sources_sorted()
    rows = []
    for method in methods:
        print(f"[{method}]")
        sym, K = symbols(words, method)
        W = words[sym >= 0].assign(sym=sym[sym >= 0])
        wit = W[W["role"] == "witness"]
        t1 = W[(W["turn"] == 1) & W["role"].isin(t1_roles)]
        for n in range(1, max_turn + 1):
            wn = wit[wit["turn"] == n]
            hum = wn[wn["source"] == "human"]
            for src in sources:
                s_n = wn[wn["source"] == src]
                row = dict(method=method, source=src, turn=n, win_rate=wr.get(src, np.nan),
                           n_utt=s_n["utt_id"].nunique(), n_words=len(s_n), n_dlg_pairs=0,
                           X_raw=np.nan, X_null=np.nan, X_null_sd=np.nan, YA_raw=np.nan, YA_null=np.nan, YA_null_sd=np.nan,
                           YJ_raw=np.nan, YJ_null=np.nan, YJ_null_sd=np.nan)
                if row["n_utt"] >= MIN_UTT:
                    # X : 1턴 문맥 vs n턴 증인 발화 (같은 대화끼리)
                    if n >= 2:
                        t1s = t1[t1["witness"] == src]
                        row["X_raw"], row["X_null"], row["X_null_sd"], row["n_dlg_pairs"] = mi_pairs(
                            t1s["sym"].to_numpy(), t1s["dlg"].to_numpy(),
                            s_n["sym"].to_numpy(), s_n["dlg"].to_numpy(), K, n_shuffle, rng)
                    # Y_Actual : 인간 증인 vs 이 AI
                    if src != "human" and hum["utt_id"].nunique() >= MIN_UTT:
                        both = pd.concat([hum, s_n])
                        row["YA_raw"], row["YA_null"], row["YA_null_sd"] = mi_label(
                            both["sym"].to_numpy(), both["utt_id"].to_numpy(),
                            (both["source"] == src).to_numpy().astype(int), K, n_shuffle, rng)
                    # Y_Judge : 이 증인의 발화를 판정 결과로 나눔
                    v = s_n[s_n["vote_human"].notna()]
                    lab = v["vote_human"].to_numpy().astype(int)
                    if len(v) and 0 < lab.mean() < 1 and v["utt_id"].nunique() >= MIN_UTT:
                        row["YJ_raw"], row["YJ_null"], row["YJ_null_sd"] = mi_label(v["sym"].to_numpy(), v["utt_id"].to_numpy(), lab, K, n_shuffle, rng)
                rows.append(row)
    df = pd.DataFrame(rows)
    df["X"] = df["X_raw"] - df["X_null"]
    df["Y_Actual"] = df["YA_raw"] - df["YA_null"]
    df["Y_Judge"] = df["YJ_raw"] - df["YJ_null"]
    return df


# =============================================================================
# 그림
# =============================================================================
def source_colors():
    cols = {"human": C_HUMAN}
    for i, src in enumerate(ai_sources_sorted()):
        cols[src] = COLORS[i % len(COLORS)]
    return cols


def plot_trajectory(ax, df_m, y_col, colors, label_turns=True):
    wr = win_rates()
    d = df_m[(df_m["turn"] >= 2) & df_m["X"].notna() & df_m[y_col].notna()]
    for src in ["human"] + ai_sources_sorted():
        g = d[d["source"] == src].sort_values("turn")
        if g.empty:
            continue
        c = colors[src]
        name = src if src == "human" else f"{src} ({wr[src]:.2f})"
        ax.plot(g["X"], g[y_col], color=c, lw=1.6 if src != "human" else 2.2, alpha=0.75,
                marker="o", ms=6, label=name, zorder=3)
        xy = g[["X", y_col]].to_numpy()
        for (x0, y0), (x1, y1) in zip(xy[:-1], xy[1:]):
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="->", color=c, lw=1.2, alpha=0.75, shrinkA=4, shrinkB=4))
        if label_turns:
            for _, r in g.iterrows():
                ax.text(r["X"], r[y_col], f"  {int(r['turn'])}", fontsize=7, color=c, va="center", ha="left")
    ax.axhline(0, color="#aaaaaa", lw=0.8, ls=":")
    ax.axvline(0, color="#aaaaaa", lw=0.8, ls=":")
    ax.grid(alpha=0.25)
    ax.set_xlabel("I(S_T1 ; S_Wn)  context retention (bits)")
    ax.set_ylabel(("I(S_Wn ; Actual)" if y_col == "Y_Actual" else "I(S_Wn ; Vote)") + "  discriminability (bits)")


def save_figures(df, methods, out):
    colors = source_colors()
    for method in methods:
        for y_col in ["Y_Actual", "Y_Judge"]:
            fig, ax = plt.subplots(figsize=(7.5, 5.5))
            plot_trajectory(ax, df[df["method"] == method], y_col, colors)
            ax.set_title(f"IB trajectory (turn 2 -> {MAX_TURN}) : {method}, {y_col}", fontsize=11)
            ax.legend(fontsize=8, frameon=False, title="source (win rate)", title_fontsize=8)
            fig.tight_layout()
            fig.savefig(out(f"ib_trajectory_{method}_{y_col}.png"), dpi=150, bbox_inches="tight")
            plt.close(fig)

    fig, axes = plt.subplots(len(methods), 2, figsize=(13, 4.6 * len(methods)), squeeze=False)
    for r, method in enumerate(methods):
        for c, y_col in enumerate(["Y_Actual", "Y_Judge"]):
            ax = axes[r, c]
            plot_trajectory(ax, df[df["method"] == method], y_col, colors)
            ax.set_title(f"{method}  |  {y_col}", fontsize=11, fontweight="bold")
    axes[0, 1].legend(fontsize=8, frameon=False, title="source (win rate)", title_fontsize=8)
    fig.suptitle("IB trajectories: x = context retention, y = discriminability (numbers = turn)", fontsize=13, y=1.005)
    fig.tight_layout()
    fig.savefig(out("ib_trajectory_grid.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 메인
# =============================================================================
def main(methods=None, t1="both", n_shuffle=20, max_turn=MAX_TURN, tag=""):
    os.makedirs(RESULT_DIR, exist_ok=True)
    suffix = f"_{tag}" if tag else ""
    out = lambda name: os.path.join(RESULT_DIR, name.replace(".csv", f"{suffix}.csv").replace(".png", f"{suffix}.png"))
    words = load_words_with_meta()
    methods = methods or available_methods(words)
    if not methods:
        raise SystemExit("kmeans_*_cluster 컬럼이 없습니다. 02_compute_info.py 를 먼저 실행하세요.")
    t1_roles = ["interrogator", "witness"] if t1 == "both" else ["witness"]
    print(f"methods = {methods} | T1 = {t1_roles} | shuffles = {n_shuffle} | turns 1..{max_turn}")

    df = compute(words, methods, t1_roles, n_shuffle, max_turn)
    cols = ["method", "source", "turn", "win_rate", "n_utt", "n_words", "n_dlg_pairs",
            "X", "Y_Actual", "Y_Judge", "X_raw", "X_null", "X_null_sd", "YA_raw", "YA_null", "YA_null_sd",
            "YJ_raw", "YJ_null", "YJ_null_sd"]
    df[cols].to_csv(out("ib_trajectory.csv"), index=False)

    for method in methods:
        d = df[df["method"] == method]
        for v in ["X", "Y_Actual", "Y_Judge"]:
            print(f"\n[{method}] {v} (bits, shuffle-corrected)  rows = source, columns = turn")
            print(d.pivot_table(index="source", columns="turn", values=v, sort=False).round(3).to_string())

    save_figures(df, methods, out)
    print(f"\nSaved to {RESULT_DIR}/: {os.path.basename(out('ib_trajectory.csv'))}, {os.path.basename(out('ib_trajectory_grid.png'))}, ib_trajectory_<method>_<Y>{suffix}.png")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=None,
                    help="예: kmeans_BERT_K100 kmeans_RoBERTa_K1000 freq (기본: K<=1000 인 kmeans 전부)")
    ap.add_argument("--t1", default="both", choices=["both", "witness"], help="1턴 문맥에 질문자 발화를 포함할지")
    ap.add_argument("--n-shuffle", type=int, default=20, help="편향 보정용 셔플 횟수")
    ap.add_argument("--max-turn", type=int, default=MAX_TURN)
    ap.add_argument("--tag", default="", help="출력 파일 이름 뒤에 붙일 태그 (예: --tag freq -> ib_trajectory_grid_freq.png)")
    args = ap.parse_args()
    MAX_TURN = args.max_turn
    main(args.methods, args.t1, args.n_shuffle, args.max_turn, args.tag)
