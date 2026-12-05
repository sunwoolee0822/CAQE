"""
    lmm_seed : S_cluster 의 K-means 시드 안정성 검사. 시드별 S_cluster 를 M* 의 freq 자리에 끼워 ΔBIC vs freq 를 낸다 (m1 단어만).
    실행 : python lmm_seed.py [a=0.1] [bb=bert]        (문장 단위 센트로이드 l2r, m1 -> lmm/seed_m1.csv)
           python lmm_seed.py ctx [bb=bert]           (문맥 창 센트로이드 ctx256, ctx512 -> lmm/seed_m1_ctx.csv. 같은 문맥 창의 S_llm 과도 비교)
    입력 : outputs/<bb>/words.csv, s_freq.csv, s_llm.csv, s_cluster{,_m1}{,_s1,_s2,_s3}.csv, lmm/baseline_mstar.txt, processed_RTs.tsv
    출력 : outputs/<bb>/lmm/seed_m1{_a0.01}.csv
"""

import json
import re
import sys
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
K_GRID = [500, 1000, 2000, 4000, 8000, 16000]
SEEDS = [None, 1, 2, 3]  # None = 원 시드(42) 파일
CTX_MODE = "ctx" in sys.argv[1:]  # 문맥 창 센트로이드의 시드 검사 (NS 도 문맥을 붙여 잰 s_cluster_ctxN{_sS}.csv)
VARIANTS = {"ctx256": "_ctx256", "ctx512": "_ctx512"} if CTX_MODE else {"l2r": "", "m1": "_m1"}  # 센트로이드 변형 -> 파일·열 태그
COVARS = ["punct", "func", "eos", "sos"]
RANDOM = "(1|WorkerId) + (1|story)"
Y = "log_rt"
OUT = cm.OUT_DIR / "lmm"
CACHE = OUT / "fits.jsonl"
ALPHA = next((a[2:] for a in sys.argv[1:] if a.startswith("a=")), None)  # None = 주 열(α = cm.ALPHA). "0.1" 이면 _a0.1_ 열
ATAG = "" if ALPHA is None else "_a" + ALPHA.replace(".", "")  # 모형 안 이름 접미사 (점 없음): a001
FREQ = "freq" if ALPHA is None else f"S_freq{ATAG}"  # 같은 α 의 빈도 기준선


def col(v, seed, k):  # 모형 안 이름
    return f"S_cluster{VARIANTS[v]}{'' if seed is None else f'_s{seed}'}{ATAG}_k{k}"


def file_col(v, seed, k):  # s_cluster*.csv 열
    return f"S_cluster{VARIANTS[v]}{'' if seed is None else f'_s{seed}'}{'' if ALPHA is None else f'_a{ALPHA}'}_k{k}"


def path(v, seed):
    return cm.OUT_DIR / f"s_cluster{VARIANTS[v]}{'' if seed is None else f'_s{seed}'}.csv"


words = load_words()[["sample_id", "word_idx", "item", "zone", "length", "story_pos", "n_pred"] + COVARS].rename(columns={"item": "story"})
words = words.merge(pd.read_csv(cm.OUT_DIR / "s_freq.csv", usecols=["sample_id", "word_idx", "S_freq"]), on=["sample_id", "word_idx"], validate="one_to_one")
words = words.merge(pd.read_csv(cm.OUT_DIR / "s_llm.csv", usecols=["sample_id", "word_idx", "S_llm"]), on=["sample_id", "word_idx"], validate="one_to_one")
assert len(words) == 10_256
words = words[words["n_pred"] == 1].reset_index(drop=True)
PRED = ["S_freq", "S_llm"]
LLM_CTX = {}  # 변형 -> 같은 문맥 창의 S_llm 열
if CTX_MODE:
    for _v in VARIANTS:
        _p = cm.OUT_DIR / f"s_llm_{_v}.csv"
        if _p.exists():
            words = words.merge(pd.read_csv(_p, usecols=["sample_id", "word_idx", f"S_llm_{_v}"]), on=["sample_id", "word_idx"], validate="one_to_one")
            LLM_CTX[_v] = f"S_llm_{_v}"
            PRED.append(f"S_llm_{_v}")
if ALPHA is not None:
    words = words.merge(pd.read_csv(cm.OUT_DIR / "s_freq.csv", usecols=["sample_id", "word_idx", f"S_freq_a{ALPHA}"]).rename(columns={f"S_freq_a{ALPHA}": FREQ}),
                        on=["sample_id", "word_idx"], validate="one_to_one")
    PRED.append(FREQ)
for v in VARIANTS:
    for seed in SEEDS:
        p = path(v, seed)
        if not p.exists():
            print(f"없음: {p} (건너뜀)")
            continue
        have = set(pd.read_csv(p, nrows=0).columns)
        ren = {file_col(v, seed, k): col(v, seed, k) for k in K_GRID if file_col(v, seed, k) in have}
        if len(ren) < len(K_GRID):
            print(f"{p}: K {[k for k in K_GRID if file_col(v, seed, k) not in have]} 열 없음 (건너뜀)")
        cols = list(ren.values())
        n0 = len(words)
        words = words.merge(pd.read_csv(p, usecols=["sample_id", "word_idx"] + list(ren)).rename(columns=ren), on=["sample_id", "word_idx"], validate="one_to_one")
        assert len(words) == n0, f"{p}: 행 {len(words)} != {n0}"
        PRED += cols
print(f"[m1] 단어 {len(words):,}개  예측 열 {len(PRED)}개")
words["log_length"] = np.log(words["length"])
words[PRED] = (words[PRED] - words[PRED].mean()) / words[PRED].std(ddof=0)
words["freq"] = words["S_freq"]

trials = pd.read_csv(RT_PATH, sep="\t", usecols=["WorkerId", "item", "zone", "RT"]).rename(columns={"item": "story"})
trials = trials[(trials["RT"] >= RT_MIN) & (trials["RT"] <= RT_MAX)]
df = trials.merge(words[["story", "zone", "log_length", "story_pos", "freq"] + COVARS + PRED], on=["story", "zone"], how="inner", validate="many_to_one")
df[Y] = np.log(df["RT"])
df["story"] = df["story"].astype(str)
df["WorkerId"] = df["WorkerId"].astype(str)
print(f"시행 {len(df):,}행")
BASE_COLS = [Y, "WorkerId", "story", "freq", "log_length", "story_pos"] + COVARS

MSTAR = (OUT / "baseline_mstar.txt").read_text().strip()
STRUCTURES = {"mstar": MSTAR, "main": re.sub(r" \+ \w+:\w+", "", MSTAR)}

cache = {}
if CACHE.exists():
    for line in CACHE.open():
        r = json.loads(line)
        if r.get("random") == RANDOM and "fixef" in r and r.get("n") == len(df):
            cache[(r["fixed"], r["random"])] = r
print(f"cache <- {CACHE}  {len(cache)} fits")


def fit(fixed):
    key = (fixed, RANDOM)
    if key in cache:
        print(f"  cache {fixed[:70]:<70} BIC {cache[key]['BIC']:11.1f}", flush=True)
        return cache[key]
    t0 = time.time()
    use = BASE_COLS + [c for c in PRED if re.search(rf"\b{re.escape(c)}\b", fixed)]
    m = Lmer(f"{Y} ~ {fixed} + {RANDOM}", data=df[use])
    m.fit(REML=False, summarize=False)
    r = {"fixed": fixed, "random": RANDOM, "logLik": float(m.logLike), "AIC": float(m.AIC), "BIC": float(m.BIC), "n": int(len(m.residuals)),
         "n_par": len(m.coefs) + 3, "fixef": m.coefs.rename_axis("term").reset_index().to_dict("records"),
         "ranef_var": {g: float(v) for g, v in m.ranef_var["Var"].items()}, "sec": time.time() - t0,
         "warnings": "; ".join(str(w) for w in (m.warnings or []))}
    cache[key] = r
    with CACHE.open("a") as f:
        f.write(json.dumps(r) + "\n")
    print(f"  fit   {fixed[:70]:<70} BIC {r['BIC']:11.1f}  [{r['sec']:.0f}s]" + (f"  WARN {r['warnings']}" if r["warnings"] else ""), flush=True)
    return r


def term_stat(r, term):
    fx = pd.DataFrame(r["fixef"])
    row = fx[fx["term"] == term].iloc[0]
    return float(row["Estimate"]), float(row["T-stat"])


rows = []
for sname, struct in STRUCTURES.items():
    r_freq1 = fit(struct)  # 주 열 freq (α = cm.ALPHA)
    r_freq = r_freq1 if ALPHA is None else fit(re.sub(r"\bfreq\b", FREQ, struct))  # 같은 α 의 freq
    r_llm = fit(re.sub(r"\bfreq\b", "S_llm", struct))
    for v in VARIANTS:
        r_llm_v = fit(re.sub(r"\bfreq\b", LLM_CTX[v], struct)) if v in LLM_CTX else None  # 같은 문맥 창의 S_llm
        for seed in SEEDS:
            for k in K_GRID:
                c = col(v, seed, k)
                if c not in PRED:
                    continue
                r = fit(re.sub(r"\bfreq\b", c, struct))
                b, z = term_stat(r, c)
                rows.append({"structure": sname, "centroids": v, "seed": 42 if seed is None else seed, "K": k, "n": r["n"],
                             "BIC_freq": r_freq["BIC"], "dBIC_Sllm_vs_freq": r_llm["BIC"] - r_freq["BIC"],
                             "dBIC_cluster_vs_freq": r["BIC"] - r_freq["BIC"], "dBIC_cluster_vs_freq1": r["BIC"] - r_freq1["BIC"], "dBIC_cluster_vs_Sllm": r["BIC"] - r_llm["BIC"],
                             **({"dBIC_Sllm_ctx_vs_freq": r_llm_v["BIC"] - r_freq["BIC"], "dBIC_cluster_vs_Sllm_ctx": r["BIC"] - r_llm_v["BIC"]} if r_llm_v is not None else {}), "beta": b, "z": z})
B = pd.DataFrame(rows)
OUT_CSV = OUT / f"seed_m1{'_ctx' if CTX_MODE else ''}{'' if ALPHA is None else f'_a{ALPHA}'}.csv"
B.to_csv(OUT_CSV, index=False)
pd.set_option("display.width", 200)
piv = B.pivot_table(index=["structure", "centroids", "K"], columns="seed", values="dBIC_cluster_vs_freq")
print("\nΔBIC(S_cluster) vs freq, 시드별 (양수 = freq 승):")
print(piv.round(1).to_string())
print("\nz(S_cluster), 시드별:")
print(B.pivot_table(index=["structure", "centroids", "K"], columns="seed", values="z").round(1).to_string())
print(f"\n-> {OUT_CSV}")
