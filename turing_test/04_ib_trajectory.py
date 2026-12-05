"""
    04_ib_trajectory : IB 궤적. 턴이 진행될수록 x = 문맥 유지 I(S_T1 ; S_Wn), y = 인간과의 구별 가능성 I(S_Wn ; 라벨) 이 어떻게 움직이는지 AI 별로 낸다.
                       기호 S = 조각이 하나(m = 1)인 단어의 h_mask 를 G+OS m1 센트로이드에 배정한 클러스터 ID. m ≥ 2 단어는 쓰지 않는다.
    실행 : python 04_ib_trajectory.py [bb=bert] [k=500,1000] [t1=both|witness] [shuffle=20] [max_turn=6]
    입력 : outputs/<bb>/words.csv, data/hidden/<캐시>/ (02 가 만든 h_mask), playground/outputs/<bb>/cluster_m1/centroids_k{K}.pt, data/raw/tt_transcripts.csv (판정)
    출력 : outputs/<bb>/cluster_ids_m1.csv (단어별 클러스터 ID 캐시), results/<bb>/ib_trajectory.csv, ib_trajectory_cluster_m1_k{K}_{Y_Actual,Y_Judge}.png, ib_trajectory_grid.png
"""

import sys

import numpy as np
import pandas as pd
import torch
from scipy import sparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common as tt

cm = tt.cm
assert tt.CTX is None, "ctx= 는 지원하지 않는다: m1 센트로이드(cluster_m1/)는 문맥 없는 캐시로만 만든다"
K_GRID = next(([int(x) for x in a[2:].split(",")] for a in sys.argv[1:] if a.startswith("k=")), [500, 1000])  # K 가 크면 뒤쪽 턴(표본 적음)에서 MI 가 불안정하다
T1 = next((a[3:] for a in sys.argv[1:] if a.startswith("t1=")), "both")  # 1턴 문맥: both = 질문자 + 증인, witness = 증인만
assert T1 in ("both", "witness")
N_SHUFFLE = next((int(a[8:]) for a in sys.argv[1:] if a.startswith("shuffle=")), 20)  # 편향 보정용 셔플 횟수
MAX_TURN = next((int(a[9:]) for a in sys.argv[1:] if a.startswith("max_turn=")), 6)
MIN_UTT = 5  # 이보다 발화(또는 대화 짝)가 적은 (source, turn) 은 NaN
SEED = 42
CL_DIR = cm.OUT_DIR / f"cluster_m1{tt.STAG}"  # seed=N 이면 cluster_m1_sN. playground: m = 1 행으로 학습한 G+OS 센트로이드
IDS_PATH = tt.OUT_DIR / f"cluster_ids_m1{tt.STAG}.csv"
RESULT_DIR = tt.TT_DIR / "results" / cm.HF_BACKBONE
pal = tt.pal  # 프로젝트 공용 색: 증인마다 고정 색 (03 의 그림과 같다)


# 기호 (클러스터 ID) --------------------------------------------------


@torch.no_grad()
def cluster_ids(words):
    """m = 1 단어마다 K 별 최근접 m1 센트로이드 번호. 반환 DataFrame (sample_id, word_idx, c_k{K}...). IDS_PATH 에 캐시한다."""
    cols = [f"c_k{k}" for k in K_GRID]
    if IDS_PATH.exists():
        ids = pd.read_csv(IDS_PATH)
        if set(cols) <= set(ids.columns):
            print(f"cluster ids <- {IDS_PATH}  단어 {len(ids):,}")
            return ids[tt.KEY + cols]
    else:
        ids = None

    chunks = sorted(tt.HID_DIR.glob("chunk_*.pt"))
    assert chunks, f"히든 캐시 없음: {tt.HID_DIR} (먼저 python 02_compute.py bb={cm.HF_BACKBONE})"
    d = {k: torch.cat([torch.load(p, weights_only=True)[k] for p in chunks]) for k in ("hidden", "sample_id", "token_pos", "j", "m")}
    order = torch.from_numpy(np.lexsort((d["token_pos"].numpy(), d["sample_id"].numpy())))
    d = {k: v[order] for k, v in d.items()}
    sid, j = d["sample_id"].numpy(), d["j"].numpy()
    word = np.cumsum(j == 1) - 1  # 몇 번째 단어 시작인가 = words.csv 행 번호 (02_compute.load_rows 와 같은 규칙)
    assert j[0] == 1 and word[-1] + 1 == len(words) and (words["sample_id"].values[word] == sid).all(), "캐시 행의 단어 수가 words.csv 와 다름"
    keep = d["m"] == 1
    h, word = d["hidden"][keep].float().to(cm.DEVICE), word[keep.numpy()]
    assert (words["n_pred"].values[word] == 1).all()

    new = words.iloc[word][tt.KEY].reset_index(drop=True)
    for k in K_GRID:
        path = CL_DIR / f"centroids_k{k}.pt"
        assert path.exists(), f"{path} 없음: playground 에서 python cluster_centroids.py m1 bb={cm.HF_BACKBONE}"
        cent = torch.load(path, weights_only=True).float().to(cm.DEVICE)
        canon, _ = cm.dedup(cent, torch.load(CL_DIR / f"counts_k{k}.pt", weights_only=True), cache=CL_DIR / f"canon_k{k}.pt")  # 구별 안 되는 센트로이드는 한 번호로 (playground/common.py)
        new[f"c_k{k}"] = cm.nearest(h, cent, canon).cpu().numpy()
    if ids is not None:  # 이미 있던 다른 K 열은 남긴다
        new = ids.drop(columns=[c for c in cols if c in ids.columns]).merge(new, on=tt.KEY, validate="one_to_one")
    new.to_csv(IDS_PATH, index=False)
    print(f"cluster ids -> {IDS_PATH}  m = 1 단어 {len(new):,} / 전체 {len(words):,}  센트로이드 {CL_DIR}")
    return new[tt.KEY + cols]


def load_words_with_meta():
    """m = 1 단어 표 + 클러스터 ID + 대화 번호(dlg) + 판정자 판정(vote_human)."""
    words = tt.load_words()
    W = words.merge(cluster_ids(words), on=tt.KEY, how="inner", validate="one_to_one")
    W["dlg"] = W.groupby(["game_id", "witness"]).ngroup()  # 대화 = 원본 1행 (게임 × 증인)
    raw = pd.read_csv(tt.RAW_CSV)
    raw["witness"] = raw["witness"].str.lower()
    raw = raw.drop_duplicates(["game_id", "witness"], keep=False)  # 같은 (게임, 증인) 이 두 번 나오는 대화는 판정을 붙이지 않는다
    raw["vote_human"] = raw["is_human"] == raw["is_correct"]  # 판정자가 '인간'이라고 한 대화
    return W.merge(raw[["game_id", "witness", "vote_human"]], on=["game_id", "witness"], how="left"), len(words)


# 상호정보량 (bit) --------------------------------------------------


def entropy_bits(counts):
    tot = counts.sum()
    if tot <= 0:
        return 0.0
    p = counts[counts > 0] / tot
    return float(-(p * np.log2(p)).sum())


def mi_label(sym, utt_ids, label, K, rng):
    """I(S ; label). label 은 발화 안에서 일정. 기준선 = 발화 단위로 라벨을 섞은 MI 의 평균."""
    total = np.bincount(sym, minlength=K).astype(float)

    def mi(lab):
        c1 = np.bincount(sym[lab == 1], minlength=K).astype(float)
        p1 = c1.sum() / total.sum()
        return entropy_bits(total) - p1 * entropy_bits(c1) - (1 - p1) * entropy_bits(total - c1)

    _, first, inv = np.unique(utt_ids, return_index=True, return_inverse=True)
    lab_u = label[first]  # 발화별 라벨
    nulls = np.array([mi(rng.permutation(lab_u)[inv]) for _ in range(N_SHUFFLE)])
    return mi(label), float(nulls.mean()), float(nulls.std())


def mi_pairs(sym1, dlg1, symn, dlgn, K, rng):
    """I(S1 ; Sn): 같은 대화의 (1턴 단어, n턴 단어) 쌍, 대화별 가중치 동일. 기준선 = n턴 쪽 대화 짝을 섞은 MI 의 평균. 반환 (raw, null, null_sd, 대화 수)."""

    def dist(sym, dlg):
        ids, inv = np.unique(dlg, return_inverse=True)
        M = sparse.csr_matrix((np.ones(len(sym)), (inv, sym)), shape=(len(ids), K))
        return ids, (sparse.diags(1.0 / np.asarray(M.sum(1)).ravel()) @ M).tocsr()  # 대화별 기호 분포

    d1, M1 = dist(sym1, dlg1)
    dn, Mn = dist(symn, dlgn)
    _, i1, i_n = np.intersect1d(d1, dn, return_indices=True)
    D = len(i1)
    if D < MIN_UTT:
        return np.nan, np.nan, np.nan, D
    M1, Mn = M1[i1], Mn[i_n]
    p, q = np.asarray(M1.sum(0)).ravel() / D, np.asarray(Mn.sum(0)).ravel() / D

    def mi(Mn_):
        J = ((M1.T @ Mn_) / D).tocoo()
        return float((J.data * np.log2(J.data / (p[J.row] * q[J.col]))).sum())

    nulls = np.array([mi(Mn[rng.permutation(D)]) for _ in range(N_SHUFFLE)])
    return mi(Mn), float(nulls.mean()), float(nulls.std()), D


def compute(W, sources, wr):
    rng = np.random.default_rng(SEED)
    t1_roles = ["interrogator", "witness"] if T1 == "both" else ["witness"]
    rows = []
    for k in K_GRID:
        method = f"cluster_m1_k{k}"
        W = W.assign(sym=W[f"c_k{k}"].to_numpy())
        wit = W[W["role"] == "witness"]
        t1 = W[(W["turn"] == 1) & W["role"].isin(t1_roles)]
        for n in range(1, MAX_TURN + 1):
            wn = wit[wit["turn"] == n]
            hum = wn[wn["source"] == "human"]
            for src in sources:
                s_n = wn[wn["source"] == src]
                row = dict(method=method, source=src, turn=n, win_rate=wr.get(src, np.nan), n_utt=s_n["utt_id"].nunique(), n_words=len(s_n), n_dlg_pairs=0,
                           X_raw=np.nan, X_null=np.nan, X_null_sd=np.nan, YA_raw=np.nan, YA_null=np.nan, YA_null_sd=np.nan, YJ_raw=np.nan, YJ_null=np.nan, YJ_null_sd=np.nan)
                if row["n_utt"] >= MIN_UTT:
                    if n >= 2:  # X: 1턴 문맥 vs n턴 증인 발화 (같은 대화끼리)
                        t1s = t1[t1["witness"] == src]
                        row["X_raw"], row["X_null"], row["X_null_sd"], row["n_dlg_pairs"] = mi_pairs(
                            t1s["sym"].to_numpy(), t1s["dlg"].to_numpy(), s_n["sym"].to_numpy(), s_n["dlg"].to_numpy(), k, rng)
                    if src != "human" and hum["utt_id"].nunique() >= MIN_UTT:  # Y_Actual: 인간 증인 vs 이 AI
                        both = pd.concat([hum, s_n])
                        row["YA_raw"], row["YA_null"], row["YA_null_sd"] = mi_label(
                            both["sym"].to_numpy(), both["utt_id"].to_numpy(), (both["source"] == src).to_numpy().astype(int), k, rng)
                    v = s_n[s_n["vote_human"].notna()]  # Y_Judge: 이 증인의 발화를 판정 결과로 나눔
                    lab = v["vote_human"].to_numpy().astype(int)
                    if len(v) and 0 < lab.mean() < 1 and v["utt_id"].nunique() >= MIN_UTT:
                        row["YJ_raw"], row["YJ_null"], row["YJ_null_sd"] = mi_label(v["sym"].to_numpy(), v["utt_id"].to_numpy(), lab, k, rng)
                rows.append(row)
    df = pd.DataFrame(rows)
    df["X"], df["Y_Actual"], df["Y_Judge"] = df["X_raw"] - df["X_null"], df["YA_raw"] - df["YA_null"], df["YJ_raw"] - df["YJ_null"]  # 셔플 기준선을 뺀 값
    return df


# 그림 --------------------------------------------------


def plot_trajectory(ax, df_m, y_col, sources, colors, wr):
    d = df_m[(df_m["turn"] >= 2) & df_m["X"].notna() & df_m[y_col].notna()]
    for src in sources:
        g = d[d["source"] == src].sort_values("turn")
        if g.empty:
            continue
        c = colors[src]
        ax.plot(g["X"], g[y_col], color=c, lw=2.2 if src == "human" else 1.6, alpha=0.75, marker="o", ms=6, label=src if src == "human" else f"{src} ({wr[src]:.2f})", zorder=3)
        xy = g[["X", y_col]].to_numpy()
        for (x0, y0), (x1, y1) in zip(xy[:-1], xy[1:]):
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color=c, lw=1.2, alpha=0.75, shrinkA=4, shrinkB=4))
        for _, r in g.iterrows():
            ax.text(r["X"], r[y_col], f"  {int(r['turn'])}", fontsize=7, color=c, va="center", ha="left")
    ax.axhline(0, color="#aaaaaa", lw=0.8, ls=":")
    ax.axvline(0, color="#aaaaaa", lw=0.8, ls=":")
    ax.grid(alpha=0.25)
    ax.set_xlabel("I(S_T1 ; S_Wn)  context retention (bits)")
    ax.set_ylabel(("I(S_Wn ; Actual)" if y_col == "Y_Actual" else "I(S_Wn ; Vote)") + "  discriminability (bits)")


def save_figures(df, sources, wr):
    colors = {s: pal.AI.get(s, "#888888") for s in sources}
    methods = list(dict.fromkeys(df["method"]))
    for method in methods:
        for y_col in ("Y_Actual", "Y_Judge"):
            fig, ax = plt.subplots(figsize=(7.5, 5.5))
            plot_trajectory(ax, df[df["method"] == method], y_col, sources, colors, wr)
            ax.set_title(f"IB trajectory (turn 2 -> {MAX_TURN}) : {cm.HF_BACKBONE}, {method}, {y_col}", fontsize=11)
            ax.legend(fontsize=8, frameon=False, title="source (win rate)", title_fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0)  # 범례는 그래프 밖 (오른쪽)
            fig.tight_layout()
            fig.savefig(RESULT_DIR / f"ib_trajectory{tt.STAG}_{method}_{y_col}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
    fig, axes = plt.subplots(len(methods), 2, figsize=(13, 4.6 * len(methods)), squeeze=False)
    for r, method in enumerate(methods):
        for c, y_col in enumerate(("Y_Actual", "Y_Judge")):
            plot_trajectory(axes[r, c], df[df["method"] == method], y_col, sources, colors, wr)
            axes[r, c].set_title(f"{method}  |  {y_col}", fontsize=11, fontweight="bold")
    axes[0, 1].legend(fontsize=8, frameon=False, title="source (win rate)", title_fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0)
    fig.suptitle(f"IB trajectories ({cm.HF_BACKBONE}): x = context retention, y = discriminability (numbers = turn)", fontsize=13, y=1.005)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / f"ib_trajectory{tt.STAG}_grid.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 메인 --------------------------------------------------

if __name__ == "__main__":
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    W, n_all = load_words_with_meta()
    wr = tt.win_rates()
    sources = ["human"] + [s for s in tt.ai_sources_sorted() if s in set(W["source"])]
    print(f"backbone {cm.HF_BACKBONE}  K {K_GRID}  T1 = {T1}  shuffle {N_SHUFFLE}  turn 1..{MAX_TURN}   m = 1 단어 {len(W):,} / 전체 {n_all:,} ({len(W) / n_all:.1%})")

    df = compute(W, sources, wr)
    cols = ["method", "source", "turn", "win_rate", "n_utt", "n_words", "n_dlg_pairs", "X", "Y_Actual", "Y_Judge",
            "X_raw", "X_null", "X_null_sd", "YA_raw", "YA_null", "YA_null_sd", "YJ_raw", "YJ_null", "YJ_null_sd"]
    df[cols].to_csv(RESULT_DIR / f"ib_trajectory{tt.STAG}.csv", index=False)
    for method in dict.fromkeys(df["method"]):
        d = df[df["method"] == method]
        for v in ("X", "Y_Actual", "Y_Judge", "n_utt"):
            print(f"\n[{method}] {v}{'' if v == 'n_utt' else ' (bit, 셔플 기준선 뺀 값)'}   행 = 출처, 열 = 턴")
            print(d.pivot_table(index="source", columns="turn", values=v, sort=False).round(3).to_string())
    if tt.SEED is None:  # seed=N 은 표만 낸다 (그림은 기본 시드 것만 둔다. 시드 평균은 results/all/)
        save_figures(df, sources, wr)
    print(f"\nSaved to {RESULT_DIR}/: ib_trajectory.csv, ib_trajectory_grid.png, ib_trajectory_<method>_<Y>.png")
