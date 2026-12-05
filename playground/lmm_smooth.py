"""
    lmm_smooth : 스무딩 점검 (m1 단어, swap 비교). S_freq 스무딩 유무와, S_freq·S_cluster 를 같은 α 로 맞췄을 때의 ΔBIC 민감도를 낸다.
    실행 : python lmm_smooth.py [bb=bert]
    입력 : outputs/<bb>/words.csv, s_freq.csv, s_llm.csv, s_cluster.csv, s_cluster_m1.csv, lmm/baseline_mstar.txt, processed_RTs.tsv
    출력 : outputs/<bb>/lmm/smooth_raw.csv, smooth_alpha.csv
"""

import json
import re
import time
import warnings

import numpy as np
import pandas as pd
from pymer4.models import Lmer

warnings.filterwarnings("ignore", category=FutureWarning, module="pymer4")

import common as cm
from data.rt import RT_PATH  # noqa: E402
from words import load_words  # noqa: E402

RT_MIN, RT_MAX = 50, 3000
K_GRID = [500, 1000, 2000]
ALPHAS = {1.0: "a1", 0.1: "a01", 0.01: "a001"}  # α -> 모형 안 접미사
MAIN = cm.ALPHA  # 주 열의 α (s_freq.csv 의 S_freq, s_cluster*.csv 의 접미사 없는 열)
assert MAIN in ALPHAS
CENTROIDS = {"l2r": "S_cluster", "m1": "S_cluster_m1"}  # 센트로이드 세트 -> 파일 열 접두사
COVARS = ["punct", "func", "eos", "sos"]
RANDOM = "(1|WorkerId) + (1|story)"
Y = "log_rt"
OUT = cm.OUT_DIR / "lmm"
CACHE = OUT / "fits.jsonl"
STABLE_K = 2000  # A 표의 S_cluster 참고 칸 (seed_m1.csv 4시드 전부 음수)


def freq_col(a):  # s_freq.csv 열
    return "S_freq" if a == MAIN else f"S_freq_a{a}"


def cluster_col(prefix, a, k):  # s_cluster*.csv 열
    return f"{prefix}_k{k}" if a == MAIN else f"{prefix}_a{a}_k{k}"


def model_name(kind, a, k=None):  # 모형 안 이름 (주 α 의 freq 는 M* 의 'freq', 주 α 의 cluster 는 swap 과 같은 이름 -> 캐시 공유)
    if kind == "freq":
        return "freq" if a == MAIN else f"S_freq_{ALPHAS[a]}"
    prefix = CENTROIDS[kind]
    return f"{prefix}_k{k}" if a == MAIN else f"{prefix}_{ALPHAS[a]}_k{k}"


# 단어 표 --------------------------------------------------
words = load_words()[["sample_id", "word_idx", "item", "zone", "length", "story_pos", "n_pred"] + COVARS].rename(columns={"item": "story"})
words = words.merge(pd.read_csv(cm.OUT_DIR / "s_freq.csv"), on=["sample_id", "word_idx"], validate="one_to_one")
words = words.merge(pd.read_csv(cm.OUT_DIR / "s_llm.csv", usecols=["sample_id", "word_idx", "S_llm"]), on=["sample_id", "word_idx"], validate="one_to_one")
assert len(words) == 10_256
words = words[words["n_pred"] == 1].reset_index(drop=True)
rename = {}
for kind, prefix in CENTROIDS.items():
    cols = {cluster_col(prefix, a, k): model_name(kind, a, k) for a in ALPHAS for k in K_GRID}
    cols.update({f"unseen_k{k}": f"unseen_{kind}_k{k}" for k in K_GRID})
    n0 = len(words)
    words = words.merge(pd.read_csv(cm.OUT_DIR / f"s_cluster{'' if kind == 'l2r' else '_m1'}.csv", usecols=["sample_id", "word_idx"] + list(cols)).rename(columns=cols),
                        on=["sample_id", "word_idx"], validate="one_to_one")
    assert len(words) == n0
for a in ALPHAS:
    if a != MAIN:
        words[model_name("freq", a)] = words[freq_col(a)]
words["log_length"] = np.log(words["length"])
CLUSTER_PRED = [model_name(kind, a, k) for kind in CENTROIDS for a in ALPHAS for k in K_GRID]
print(f"[m1] 단어 {len(words):,}개   c=0 단어 {int((words['n_zero'] > 0).sum())}개   unseen 단어 비율: "
      + "  ".join(f"{kind} K{k} {(words[f'unseen_{kind}_k{k}'] > 0).mean():.3f}" for kind in CENTROIDS for k in K_GRID))

trials = pd.read_csv(RT_PATH, sep="\t", usecols=["WorkerId", "item", "zone", "RT"]).rename(columns={"item": "story"})
trials = trials[(trials["RT"] >= RT_MIN) & (trials["RT"] <= RT_MAX)]
MSTAR = (OUT / "baseline_mstar.txt").read_text().strip()
STRUCTURES = {"mstar": MSTAR, "main": re.sub(r" \+ \w+:\w+", "", MSTAR)}
BASE = ["WorkerId", "story", "log_length", "story_pos"] + COVARS

cache = {}
if CACHE.exists():
    for line in CACHE.open():
        r = json.loads(line)
        if r.get("random") == RANDOM and "fixef" in r:
            cache[(r["fixed"], r["random"], r.get("n"))] = r
print(f"cache <- {CACHE}  {len(cache)} fits")


def make_df(sub, pred):
    """단어 부분집합 sub 에서 pred 열을 z-score 하고 시행 표와 붙인다. 'freq' 는 S_freq(주 α) z-score."""
    w = sub.copy()
    w["freq"] = w["S_freq"]
    cols = ["freq"] + [c for c in pred if c != "freq"]
    w[cols] = (w[cols] - w[cols].mean()) / w[cols].std(ddof=0)
    df = trials.merge(w[["story", "zone"] + BASE[2:] + cols], on=["story", "zone"], how="inner", validate="many_to_one")
    df[Y] = np.log(df["RT"])
    df["story"] = df["story"].astype(str)
    df["WorkerId"] = df["WorkerId"].astype(str)
    return df


def fit(df, fixed):
    key = (fixed, RANDOM, len(df))
    if key in cache:
        print(f"  cache {fixed[:72]:<72} BIC {cache[key]['BIC']:11.1f}", flush=True)
        return cache[key]
    t0 = time.time()
    use = [Y] + BASE + [c for c in df.columns if c not in BASE + [Y, "RT"] and re.search(rf"\b{re.escape(c)}\b", fixed)]
    m = Lmer(f"{Y} ~ {fixed} + {RANDOM}", data=df[use])
    m.fit(REML=False, summarize=False)
    r = {"fixed": fixed, "random": RANDOM, "logLik": float(m.logLike), "AIC": float(m.AIC), "BIC": float(m.BIC), "n": int(len(m.residuals)),
         "n_par": len(m.coefs) + 3, "fixef": m.coefs.rename_axis("term").reset_index().to_dict("records"),
         "ranef_var": {g: float(v) for g, v in m.ranef_var["Var"].items()}, "sec": time.time() - t0,
         "warnings": "; ".join(str(w) for w in (m.warnings or []))}
    assert r["n"] == len(df), f"n_model {r['n']} != df {len(df)}"
    cache[key] = r
    with CACHE.open("a") as f:
        f.write(json.dumps(r) + "\n")
    print(f"  fit   {fixed[:72]:<72} BIC {r['BIC']:11.1f}  [{r['sec']:.0f}s]" + (f"  WARN {r['warnings']}" if r["warnings"] else ""), flush=True)
    return r


def stat(r, term):
    row = pd.DataFrame(r["fixef"]).set_index("term").loc[term]
    return float(row["Estimate"]), float(row["T-stat"])


def swap(struct, name):
    return re.sub(r"\bfreq\b", name, struct)


pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)

# A. S_freq 스무딩 유무 (c=0 단어 제외 부분집합) --------------------------------------------------
sub = words[words["n_zero"] == 0].reset_index(drop=True)
cl_stable = model_name("l2r", MAIN, STABLE_K)
dfA = make_df(sub, ["freq", "S_freq_raw", "S_llm", cl_stable])
print(f"\n== A. c=0 단어 제외: 단어 {len(sub):,} (제외 {len(words) - len(sub)})  시행 {len(dfA):,}행 ==")
rows = []
for sname, struct in STRUCTURES.items():
    r_f, r_raw, r_llm, r_cl = (fit(dfA, swap(struct, nm)) for nm in ("freq", "S_freq_raw", "S_llm", cl_stable))
    b_f, z_f = stat(r_f, "freq")
    b_r, z_r = stat(r_raw, "S_freq_raw")
    rows.append({"structure": sname, "n_words": len(sub), "n": r_f["n"], "BIC_freq": r_f["BIC"], "BIC_freq_raw": r_raw["BIC"],
                 "dBIC_raw_vs_freq": r_raw["BIC"] - r_f["BIC"], "beta_freq": b_f, "z_freq": z_f, "beta_freq_raw": b_r, "z_freq_raw": z_r,
                 "dBIC_Sllm_vs_freq": r_llm["BIC"] - r_f["BIC"], "dBIC_Sllm_vs_freq_raw": r_llm["BIC"] - r_raw["BIC"],
                 f"dBIC_cluster_k{STABLE_K}_vs_freq": r_cl["BIC"] - r_f["BIC"], f"dBIC_cluster_k{STABLE_K}_vs_freq_raw": r_cl["BIC"] - r_raw["BIC"]})
A = pd.DataFrame(rows)
A.to_csv(OUT / "smooth_raw.csv", index=False)
print(A.round(2).to_string(index=False))

# B. α 통일 민감도 (전체 m1) --------------------------------------------------
dfB = make_df(words, ["freq", "S_llm"] + [model_name("freq", a) for a in ALPHAS if a != MAIN] + CLUSTER_PRED)
print(f"\n== B. α 민감도: 단어 {len(words):,}  시행 {len(dfB):,}행 ==")
rows = []
for sname, struct in STRUCTURES.items():
    r_freq = {a: fit(dfB, swap(struct, model_name("freq", a))) for a in ALPHAS}
    r_llm = fit(dfB, swap(struct, "S_llm"))
    for a in ALPHAS:
        for kind in CENTROIDS:
            for k in K_GRID:
                nm = model_name(kind, a, k)
                r = fit(dfB, swap(struct, nm))
                b, z = stat(r, nm)
                bf, zf = stat(r_freq[a], model_name("freq", a))
                rows.append({"structure": sname, "alpha": a, "centroids": kind, "K": k, "n": r["n"],
                             "unseen_rate": float((words[f"unseen_{kind}_k{k}"] > 0).mean()),
                             "BIC_freq_alpha": r_freq[a]["BIC"], "dBIC_freq_alpha_vs_freq_main": r_freq[a]["BIC"] - r_freq[MAIN]["BIC"], "z_freq_alpha": zf,
                             "dBIC_Sllm_vs_freq_alpha": r_llm["BIC"] - r_freq[a]["BIC"],
                             "dBIC_cluster_vs_freq": r["BIC"] - r_freq[a]["BIC"], "dBIC_cluster_vs_freq_main": r["BIC"] - r_freq[MAIN]["BIC"],
                             "dBIC_cluster_vs_Sllm": r["BIC"] - r_llm["BIC"], "beta": b, "z": z})
B = pd.DataFrame(rows)
B.to_csv(OUT / "smooth_alpha.csv", index=False)
print("\nfreq_α 기준선 BIC − 주 α freq BIC (α 가 freq 자체 설명력을 바꾸는지):")
print(B.drop_duplicates(["structure", "alpha"]).pivot(index="structure", columns="alpha", values="dBIC_freq_alpha_vs_freq_main").round(1).to_string())
print("\nΔBIC S_cluster_α vs freq_α (같은 α 끼리; 음수 = S_cluster 승):")
print(B.pivot_table(index=["structure", "centroids", "K"], columns="alpha", values="dBIC_cluster_vs_freq").round(1).to_string())
print("\nΔBIC S_cluster_α vs 주 α freq (주 기준선 대비):")
print(B.pivot_table(index=["structure", "centroids", "K"], columns="alpha", values="dBIC_cluster_vs_freq_main").round(1).to_string())
print("\nz(S_cluster_α):")
print(B.pivot_table(index=["structure", "centroids", "K"], columns="alpha", values="z").round(1).to_string())
print(f"\n-> {OUT / 'smooth_raw.csv'}, {OUT / 'smooth_alpha.csv'}")
