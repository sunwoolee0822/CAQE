"""
    s_cluster : NS h_mask 를 cluster_centroids.py 의 센트로이드에 배정해 S_cluster(w) = Σ_j −log P̂(t_j | c_j) 를 만든다.
    입력 : data/hidden/naturalstories/<캐시>/chunk_*.pt, outputs/<bb>/cluster{_변형}{_sN}/ (센트로이드, 카운트 표), words.csv, pieces.csv
    출력 : outputs/<bb>/s_cluster{_변형}{_sN}.csv
"""

import sys

import numpy as np
import pandas as pd
import torch

import common as cm
from words import load_pieces, load_words  # noqa: E402

K_GRID = [500, 1000, 2000, 4000, 8000, 16000]
K_GRID = next(([int(x) for x in a[2:].split(",")] for a in sys.argv[1:] if a.startswith("k=")), K_GRID)  # k=500,1000,2000: 일부 K만
ALPHA = cm.ALPHA  # 주 열의 α. 나머지 ALPHA_GRID 값은 민감도 열 S_cluster{..}_a{α}_k{K}
ALPHA_GRID = [0.01, 0.1, 1.0]
VARIANTS = {"l2r": None, "m1": ("m", 1), "ctx256": None, "ctx512": None}  # 변형 -> NS 자리 필터 (캐시 필드, 값); cluster_centroids.py와 같은 규칙. ctx*: NS 도 같은 창으로 문맥을 붙여 뽑은 캐시, 센트로이드·카운트도 문맥 창
VARIANT = next((a for a in sys.argv[1:] if a in VARIANTS), "l2r")
ROW_FILTER = VARIANTS[VARIANT]
SEED_ARG = next((int(a[5:]) for a in sys.argv[1:] if a.startswith("seed=")), None)  # seed=N: cluster_centroids.py seed=N 폴더(cluster{_변형}_sN/) 사용
TAG = ("" if VARIANT == "l2r" else f"_{VARIANT}") + (f"_s{SEED_ARG}" if SEED_ARG is not None else "")
CL_DIR = cm.OUT_DIR / f"cluster{TAG}"
CTX = int(VARIANT[3:]) if VARIANT.startswith("ctx") else None
NS_DIR = cm.ROOT / "data" / "hidden" / "naturalstories" / cm.cache_name(CTX)  # bb= 로 고른 backbone 의 캐시. 문장 단위 (<bb>_mlm_l2r 또는 <bb>), ctx 변형은 문맥 창 캐시 (main.py run_llm naturalstories <bb> --family ..._ctxN)
OUT_PATH = cm.OUT_DIR / f"s_cluster{TAG}.csv"
COL = f"S_cluster{TAG}"  # 단어 열 접두사


@torch.no_grad()
def main():
    chunks = sorted(NS_DIR.glob("chunk_*.pt"))
    assert chunks, f"NS 캐시 없음: {NS_DIR}"
    d = {k: torch.cat([torch.load(p, weights_only=True)[k] for p in chunks]) for k in ("hidden", "sample_id", "token_pos", "target_id", "j", "m")}
    order = np.lexsort((d["token_pos"].numpy(), d["sample_id"].numpy()))
    d = {k: v[order] for k, v in d.items()}
    if CTX is None:
        pieces = load_pieces().sort_values(["sample_id", "word_idx", "j"]).reset_index(drop=True)
        assert len(pieces) == len(d["j"]), f"행 수 {len(d['j'])} != pieces {len(pieces)}"
        for a, b in (("sample_id", "sample_id"), ("token_pos", "token_pos"), ("target_id", "token_id"), ("j", "j")):
            assert (d[a].numpy() == pieces[b].values).all(), f"캐시와 pieces.csv 불일치 ({a})"
    else:  # 문맥을 붙이면 토큰 자리가 밀리고 (BPE 는 문장 첫 토큰도 달라진다) pieces.csv 와 직접 못 맞춘다 -> 단어 순서로 맞춘다 (turing_test/02_compute 와 같은 규칙)
        w_all = load_words()
        row = np.cumsum(d["j"].numpy() == 1) - 1  # 몇 번째 단어 시작인가 = words.csv 행 번호
        assert d["j"][0] == 1 and row[-1] + 1 == len(w_all) and (w_all["sample_id"].values[row] == d["sample_id"].numpy()).all(), "문맥 창 캐시의 단어 수가 words.csv 와 다름"
        pieces = w_all.iloc[row][["sample_id", "word_idx"]].reset_index(drop=True)
        pieces["j"] = d["j"].numpy()
    if ROW_FILTER is not None:  # m1: m == 1 단어의 자리만 (정렬 검사는 전체 행에서 끝낸 뒤 거른다)
        keep = (d[ROW_FILTER[0]] == ROW_FILTER[1]).numpy()
        d = {k: v[torch.from_numpy(keep)] for k, v in d.items()}
        pieces = pieces[keep].reset_index(drop=True)
    n, V = len(pieces), cm.VOCAB
    h, t = d["hidden"].to(cm.DEVICE), d["target_id"].to(cm.DEVICE)
    print(f"변형 {VARIANT}  NS h_mask {tuple(h.shape)}  자리 {n:,}  센트로이드 {CL_DIR}")

    pos = pieces[["sample_id", "word_idx", "j"]].copy()
    alt = {}  # α 비교용 (K, α) -> 단어 S
    for k in K_GRID:
        cent = torch.load(CL_DIR / f"centroids_k{k}.pt", weights_only=True).to(cm.DEVICE)
        canon, cnt = cm.dedup(cent, torch.load(CL_DIR / f"counts_k{k}.pt", weights_only=True), V, CL_DIR / f"canon_k{k}.pt")  # 구별 안 되는 센트로이드는 한 클러스터로
        c = cm.nearest(h, cent, canon)
        n_c = cnt["n_c"].to(cm.DEVICE).double()
        n_ct = cm.count_lookup(cnt, c, t, V).double()
        for a in ALPHA_GRID:
            term = -((n_ct + a) / (n_c[c] + a * V)).log()
            pos[f"term_k{k}" if a == ALPHA else f"term_a{a}_k{k}"] = term.cpu().numpy()
            alt[(k, a)] = pd.Series(term.cpu().numpy()).groupby([pos["sample_id"], pos["word_idx"]]).sum()
        pos[f"unseen_k{k}"] = (n_ct == 0).cpu().numpy()
        pos[f"size_k{k}"] = n_c[c].cpu().numpy()

    words = load_words()
    if VARIANT == "m1":
        words = words[words["n_pred"] == 1].reset_index(drop=True)
    df = words[["sample_id", "word_idx", "n_pred"]].rename(columns={"n_pred": "m"})
    g = pos.groupby(["sample_id", "word_idx"], sort=True)
    first = pos[pos["j"] == 1].set_index(["sample_id", "word_idx"])
    wkeys = list(zip(df["sample_id"], df["word_idx"]))
    for k in K_GRID:
        df = df.merge(g[f"term_k{k}"].sum().rename(f"{COL}_k{k}").reset_index(), on=["sample_id", "word_idx"], validate="one_to_one")
        df = df.merge(g[f"unseen_k{k}"].sum().rename(f"unseen_k{k}").reset_index(), on=["sample_id", "word_idx"], validate="one_to_one")
        for a in ALPHA_GRID:
            if a != ALPHA:
                df = df.merge(g[f"term_a{a}_k{k}"].sum().rename(f"{COL}_a{a}_k{k}").reset_index(), on=["sample_id", "word_idx"], validate="one_to_one")
        if VARIANT == "l2r":  # m1 은 항이 하나라 S1 열이 S 와 같다
            df[f"S1_cluster_k{k}"] = first.loc[wkeys, f"term_k{k}"].values
    assert len(df) == len(words), f"단어 {len(df)} != {len(words)}"
    df.to_csv(OUT_PATH, index=False)
    print(f"{COL} -> {OUT_PATH}  단어 {len(df):,}  α = {ALPHA}")

    m = df.merge(words[["sample_id", "word_idx", "length"]], on=["sample_id", "word_idx"])
    for name, col in (("s_llm", "S_llm"), ("s_freq", "S_freq")):
        p = cm.OUT_DIR / f"{name}.csv"
        if p.exists():
            m = m.merge(pd.read_csv(p, usecols=["sample_id", "word_idx", col]), on=["sample_id", "word_idx"])
    print(f"\n{'K':>6} {'평균':>7} {'중앙값':>7} {'최대':>6} {'unseen 자리':>11} {'size 중앙값':>10} {'corr len':>8} {'corr S_llm':>10} {'corr S_freq':>11} {'unseen 단어 비율':>14}")
    for k in K_GRID:
        c = m[f"{COL}_k{k}"]
        cl = f"{c.corr(m['S_llm']):10.3f}" if "S_llm" in m else " " * 10
        cf = f"{c.corr(m['S_freq']):11.3f}" if "S_freq" in m else " " * 11
        print(f"{k:>6} {c.mean():7.3f} {c.median():7.3f} {c.max():6.2f} {int(pos[f'unseen_k{k}'].sum()):>11,} {pos[f'size_k{k}'].median():>10.0f} {c.corr(m['length']):8.3f} {cl} {cf} {(m[f'unseen_k{k}'] > 0).mean():14.3f}")
    if "S_llm" in m and "S_freq" in m:
        print("\nα 비교 (corr S_llm / corr S_freq):")
        key = pd.MultiIndex.from_arrays([m["sample_id"], m["word_idx"]])
        for k in K_GRID:
            cells = []
            for a in ALPHA_GRID:
                v = alt[(k, a)].reindex(key).values
                cells.append(f"α={a}: {np.corrcoef(v, m['S_llm'])[0, 1]:.3f}/{np.corrcoef(v, m['S_freq'])[0, 1]:.3f}")
            print(f"  K{k:<6} " + "  ".join(cells))


if __name__ == "__main__":
    main()
