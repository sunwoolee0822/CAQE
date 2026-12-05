"""
    lmm_swap : 교체(swap) 비교. M*(lmm_baseline)의 freq 자리에 S_llm / S_cluster 를 갈아끼워 RT 설명력(ΔBIC)을 비교한다.
    실행 : python lmm_swap.py [bb=bert]      (전체 단어; 보조)
           python lmm_swap.py m1 [bb=bert]   (조각 하나인 단어만; 확정 표)
    입력 : outputs/<bb>/words.csv, s_freq.csv, s_llm.csv, s_cluster*.csv (있는 변형만), lmm/baseline_mstar.txt, processed_RTs.tsv
    출력 : outputs/<bb>/lmm/swap{_m1}.csv, swap_corr{_m1}.csv, swap_fixef{_m1}/, fits.jsonl (적합 캐시)
"""

import json
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd
from pymer4.models import Lmer
from tqdm import tqdm

warnings.filterwarnings("ignore", category=FutureWarning, module="pymer4")  # applymap 경고 소음

import common as cm
from data.rt import RT_PATH  # noqa: E402
from words import load_words  # noqa: E402

RT_MIN, RT_MAX = 50, 3000
K_GRID = [500, 1000, 2000, 4000, 8000, 16000]
COVARS = ["punct", "func", "eos", "sos"]
RANDOM = "(1|WorkerId) + (1|story)"
N_RANEF = 2
Y = "log_rt"
OUT = cm.OUT_DIR / "lmm"
CACHE = OUT / "fits.jsonl"
M1 = "m1" in sys.argv[1:]  # 조각 하나인 단어만
TAG = "_m1" if M1 else ""
FIXEF_DIR = OUT / f"swap_fixef{TAG}"
# cluster 계열: 태그 -> (파일, 열 접두사, m1 필터 뒤에 merge?). 파일이 없으면 빠진다.
CLUSTER_FAMS = {"cluster": ("s_cluster", "S_cluster", False)}
for _n in (256, 512):  # 문맥 창 센트로이드 (NS는 문장 단위), 전체·m1 둘 다
    CLUSTER_FAMS[f"cluster_ctx{_n}"] = (f"s_cluster_ctx{_n}", f"S_cluster_ctx{_n}", False)
if M1:
    CLUSTER_FAMS["cluster_m1"] = ("s_cluster_m1", "S_cluster_m1", True)
CLUSTER_FAMS = {tag: v for tag, v in CLUSTER_FAMS.items()
                if (cm.OUT_DIR / f"{v[0]}.csv").exists() and f"{v[1]}_k{K_GRID[0]}" in pd.read_csv(cm.OUT_DIR / f"{v[0]}.csv", nrows=0).columns}
LLM_CTX = {n: f"S_llm_ctx{n}" for n in (256, 512) if f"cluster_ctx{n}" in CLUSTER_FAMS and (cm.OUT_DIR / f"s_llm_ctx{n}.csv").exists()}  # 문맥 창 S_llm (s_llm.py ctxN): 같은 문맥 창의 S_cluster 와 비교한다
PRED = ["S_freq", "S_llm"] + list(LLM_CTX.values()) + [f"{v[1]}_k{k}" for v in CLUSTER_FAMS.values() for k in K_GRID]

# 데이터 --------------------------------------------------
words = load_words()[["sample_id", "word_idx", "item", "zone", "length", "story_pos", "n_pred"] + COVARS].rename(columns={"item": "story"})


def merge_file(words, name, cols):
    return words.merge(pd.read_csv(cm.OUT_DIR / f"{name}.csv", usecols=["sample_id", "word_idx"] + cols), on=["sample_id", "word_idx"], validate="one_to_one")


words = merge_file(words, "s_freq", ["S_freq"])
words = merge_file(words, "s_llm", ["S_llm"])
for _n, _col in LLM_CTX.items():
    words = merge_file(words, f"s_llm_ctx{_n}", [_col])
for name, prefix, after_m1 in CLUSTER_FAMS.values():
    if not after_m1:
        words = merge_file(words, name, [f"{prefix}_k{k}" for k in K_GRID])
assert len(words) == 10_256, f"단어 {len(words)} != 10,256"
if M1:
    words = words[words["n_pred"] == 1].reset_index(drop=True)
    print(f"[m1] 조각 하나인 단어만: {len(words):,}개 (제외 {10_256 - len(words):,})")
    for name, prefix, after_m1 in CLUSTER_FAMS.values():
        if after_m1:
            n0 = len(words)
            words = merge_file(words, name, [f"{prefix}_k{k}" for k in K_GRID])
            assert len(words) == n0, f"{name}.csv 행이 m1 단어와 다름: {len(words)} != {n0}"
print("S_cluster 계열:", ", ".join(CLUSTER_FAMS) or "없음")
words["log_length"] = np.log(words["length"])
corr = words[["length"] + PRED].corr()
corr.to_csv(OUT / f"swap_corr{TAG}.csv")
print(f"단어 {len(words):,}개   corr(S_llm, S_freq) {corr.at['S_llm', 'S_freq']:.3f}   corr(length): S_freq {corr.at['length', 'S_freq']:.3f}  S_llm {corr.at['length', 'S_llm']:.3f}  "
      + "  ".join(f"cluster_k{k} {corr.at['length', f'S_cluster_k{k}']:.3f}" for k in (500, 2000, 16000) if f"S_cluster_k{k}" in corr) + f"   -> swap_corr{TAG}.csv")
words[PRED] = (words[PRED] - words[PRED].mean()) / words[PRED].std(ddof=0)
words["freq"] = words["S_freq"]  # M* 식의 이름

trials = pd.read_csv(RT_PATH, sep="\t", usecols=["WorkerId", "item", "zone", "RT"]).rename(columns={"item": "story"})
trials = trials[(trials["RT"] >= RT_MIN) & (trials["RT"] <= RT_MAX)]
df = trials.merge(words[["story", "zone", "log_length", "story_pos", "freq"] + COVARS + PRED], on=["story", "zone"], how="inner", validate="many_to_one")
df[Y] = np.log(df["RT"])
df["story"] = df["story"].astype(str)
df["WorkerId"] = df["WorkerId"].astype(str)
print(f"시행 {len(df):,}행 (참가자 {df['WorkerId'].nunique()}, 스토리 {df['story'].nunique()}, 단어 {df.groupby(['story', 'zone']).ngroups:,})")
BASE_COLS = [Y, "WorkerId", "story", "freq", "log_length", "story_pos"] + COVARS

MSTAR = (OUT / "baseline_mstar.txt").read_text().strip()
MSTAR_MAIN = re.sub(r" \+ \w+:\w+", "", MSTAR)
STRUCTURES = {"mstar": MSTAR, "main": MSTAR_MAIN}
print(f"M*:      {Y} ~ {MSTAR} + {RANDOM}\nM* main: {Y} ~ {MSTAR_MAIN} + {RANDOM}")

# 적합 + 캐시 --------------------------------------------------
cache = {}
if CACHE.exists():
    for line in CACHE.open():
        r = json.loads(line)
        if r.get("random") == RANDOM and "fixef" in r and r.get("n") == len(df):
            cache[(r["fixed"], r["random"])] = r
    print(f"cache <- {CACHE}  {len(cache)} fits")
USED = []
N_FITS = len(STRUCTURES) * (2 + len(LLM_CTX) + len(CLUSTER_FAMS) * len(K_GRID))  # freq + S_llm (+ 문맥 창 S_llm) + K마다 cluster 계열
pbar = tqdm(total=N_FITS, desc="swap 적합", unit="fit", dynamic_ncols=True, mininterval=2)


def fit_cols(fixed):
    return BASE_COLS + [c for c in PRED if re.search(rf"\b{re.escape(c)}\b", fixed)]


def fit(fixed):
    key = (fixed, RANDOM)
    pbar.set_postfix_str(fixed.split(" + ")[0])
    if key in cache:
        r = cache[key]
        USED.append(r)
        tqdm.write(f"  cache {fixed[:84]:<84} BIC {r['BIC']:11.1f}")
        pbar.update(1)
        return r
    t0 = time.time()
    m = Lmer(f"{Y} ~ {fixed} + {RANDOM}", data=df[fit_cols(fixed)])
    m.fit(REML=False, summarize=False)
    n_model = int(len(m.residuals))
    r = {"fixed": fixed, "random": RANDOM, "logLik": float(m.logLike), "AIC": float(m.AIC), "BIC": float(m.BIC), "n": n_model,
         "n_par": len(m.coefs) + N_RANEF + 1, "fixef": m.coefs.rename_axis("term").reset_index().to_dict("records"),
         "ranef_var": {g: float(v) for g, v in m.ranef_var["Var"].items()}, "sec": time.time() - t0,
         "warnings": "; ".join(str(w) for w in (m.warnings or []))}
    if n_model != len(df):
        r["warnings"] = (r["warnings"] + "; " if r["warnings"] else "") + f"n_model {n_model} != df {len(df)}"
    cache[key] = r
    USED.append(r)
    with CACHE.open("a") as f:
        f.write(json.dumps(r) + "\n")
    tqdm.write(f"  fit  {fixed[:84]:<84} LL {r['logLik']:12.2f}  BIC {r['BIC']:11.1f}  n {n_model:,}  [{r['sec']:.0f}s]" + (f"  WARN {r['warnings']}" if r["warnings"] else ""))
    pbar.update(1)
    return r


def sub_freq(formula, s):
    return re.sub(r"\bfreq\b", s, formula)


def save_fixef(tag, r, term):
    fx = pd.DataFrame(r["fixef"])
    fx.to_csv(FIXEF_DIR / f"{tag}.csv", index=False)
    row = fx[fx["term"] == term].iloc[0]
    return float(row["Estimate"]), float(row["T-stat"]), float(row["P-val"])


if __name__ == "__main__":
    FIXEF_DIR.mkdir(parents=True, exist_ok=True)
    B = []
    for sname, struct in STRUCTURES.items():
        print(f"\n== [swap {sname}] ==")
        r_freq = fit(struct)
        b_f, z_f, p_f = save_fixef(f"{sname}_S_freq", r_freq, "freq")
        r_llm = fit(sub_freq(struct, "S_llm"))
        b_l, z_l, p_l = save_fixef(f"{sname}_S_llm", r_llm, "S_llm")
        r_lc, row_lc = {}, {}
        for n, col in LLM_CTX.items():
            r_lc[n] = fit(sub_freq(struct, col))
            b_c, z_c, p_c = save_fixef(f"{sname}_{col}", r_lc[n], col)
            row_lc.update({f"BIC_Sllm_ctx{n}": r_lc[n]["BIC"], f"dBIC_Sllm_ctx{n}_vs_freq": r_lc[n]["BIC"] - r_freq["BIC"], f"dBIC_Sllm_ctx{n}_vs_Sllm": r_lc[n]["BIC"] - r_llm["BIC"],
                           f"beta_Sllm_ctx{n}": b_c, f"z_Sllm_ctx{n}": z_c, f"p_Sllm_ctx{n}": p_c})
        for k in K_GRID:
            row_cl = {}
            for tag, (_, prefix, _) in CLUSTER_FAMS.items():
                cl_name = f"{prefix}_k{k}"
                r_cl = fit(sub_freq(struct, cl_name))
                b_cl, z_cl, p_cl = save_fixef(f"{sname}_{cl_name}", r_cl, cl_name)
                row_cl.update({f"BIC_{tag}": r_cl["BIC"], f"dBIC_{tag}_vs_freq": r_cl["BIC"] - r_freq["BIC"], f"dBIC_{tag}_vs_Sllm": r_cl["BIC"] - r_llm["BIC"],
                               f"beta_{tag}": b_cl, f"z_{tag}": z_cl, f"p_{tag}": p_cl, f"corr_Sllm_{tag}": corr.at["S_llm", cl_name]})
                n_ctx = int(tag[len("cluster_ctx"):]) if tag.startswith("cluster_ctx") else None
                if n_ctx in r_lc:  # 같은 문맥 창끼리: S_cluster_ctxN vs S_llm_ctxN
                    row_cl[f"dBIC_{tag}_vs_Sllm_ctx{n_ctx}"] = r_cl["BIC"] - r_lc[n_ctx]["BIC"]
            B.append({"structure": sname, "K": k, "n": r_freq["n"],
                      "BIC_freq": r_freq["BIC"], "BIC_Sllm": r_llm["BIC"], "dBIC_Sllm_vs_freq": r_llm["BIC"] - r_freq["BIC"],
                      "beta_freq": b_f, "z_freq": z_f, "p_freq": p_f, "beta_Sllm": b_l, "z_Sllm": z_l, "p_Sllm": p_l, **row_lc, **row_cl})
    pbar.close()
    B = pd.DataFrame(B)
    ns = sorted({r["n"] for r in USED})
    print(f"\nn 확인: 적합 행 수 {ns} (df {len(df):,}행) -> {'모두 일치' if ns == [len(df)] else '불일치 있음!'}")
    B.to_csv(OUT / f"swap{TAG}.csv", index=False)
    print(f"swap -> {OUT / f'swap{TAG}.csv'}   계수표 -> {FIXEF_DIR}/")
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 40)
    for sname, sub in B.groupby("structure", sort=False):
        fams = [tag for tag in CLUSTER_FAMS if f"dBIC_{tag}_vs_freq" in sub and sub[f"dBIC_{tag}_vs_freq"].notna().any()]
        show = ["K", "BIC_freq", "dBIC_Sllm_vs_freq"] + [f"dBIC_{t}_vs_freq" for t in fams] + ["z_freq", "z_Sllm"] + [f"z_{t}" for t in fams] + [f"corr_Sllm_{t}" for t in fams]
        print(f"\n== [{sname}]  ΔBIC vs S_freq (음수 = S_freq보다 좋음) ==")
        print(sub[show].round(3).to_string(index=False))
