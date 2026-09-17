"""EXP4: exp3의 핵심 비교를 참가자(시행) 단위 mixed model로 재확인.

exp3은 (item, zone)별로 참가자 평균한 단어 표(10k행)의 OLS + CV ΔLL이다. 여기서는 processed_RTs.tsv의 시행
(WorkerId × zone, ~84만 행)에 같은 고정효과를 넣고 nested 모형 간 in-sample likelihood-ratio test로 같은 질문을 던진다:
    Hw|B, Hc_k|B, Hr_k|B, Hc_k|B+Hw, Hr_k|B+Hw   (df = 3: 현재 + lag1 + lag2)
    Hc-vs-Hr|B+Hw 는 non-nested라 χ² p 없이 ΔLL만 보고.
random partition(Hr)은 exp3의 family(rand/randf) × seed 중 EXP4_SEEDS만 (MixedLM fit이 partition당 K마다 2개라 비용 때문).

모형 사양 (왜 이렇게 하는가):
  예측변수가 전부 단어 단위라 시행을 독립으로 보면 한 단어를 참가자 ~83명이 반복 관측한 pseudo-replication으로
  LRT가 크게 부풀려진다 (참가자 랜덤절편만 둔 초기 버전에서는 random partition조차 p≈0). 그래서
    - 단어 (item, zone) 랜덤절편: 단어 수준 잔차를 흡수해 검정의 유효 표본을 단어 수로 되돌린다 (핵심).
    - 참가자 효과는 고정효과로: statsmodels MixedLM은 crossed 랜덤효과를 못 하므로, 참가자 내 demeaning(FWL,
      참가자 더미와 동치)으로 y와 X에서 참가자 절편을 제거한다.
  y = log RT (시행). 고정효과 = exp3의 BASE (z-scored). 참가자별 랜덤 기울기는 두지 않는다 (해석 시 유의).
  적합: ML, bfgs (lbfgs는 랜덤절편 분산을 0으로 붕괴시켜 LL=inf를 냈음).
행 선택은 exp3과 동일 (exp3_words CSV의 분석 행 규칙 재사용).

출력: outputs/exp4_lrt_<BACKBONE>_<TAG>.csv  (비교 × partition별 ΔLL, χ² p, 해당 항의 lag0/total β)
"""

import time

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

import common as cm
from data.rt import RT_PATH  # noqa: E402
from exp3_rt_regression import BASE, K_GRID, MASS_MAX, RAND_FAMILIES, RAND_SEEDS, model_specs, with_lags  # noqa: E402

EXP4_SEEDS = RAND_SEEDS[:2]  # fit 시간 보고 늘릴 것
PARTITIONS = [f"{fam}_s{seed}" for fam in RAND_FAMILIES for seed in EXP4_SEEDS]
COMPARISONS = [("Hw|B", "B+Hw", "B", ""), ("Hc|B", "B+Hc", "B", ""), ("Hc|B+Hw", "B+Hw+Hc", "B+Hw", "")]
for _r in PARTITIONS:
    COMPARISONS += [("Hr|B", f"B+Hr[{_r}]", "B", _r), ("Hr|B+Hw", f"B+Hw+Hr[{_r}]", "B+Hw", _r),
                    ("Hc-vs-Hr|B+Hw", "B+Hw+Hc", f"B+Hw+Hr[{_r}]", _r)]  # non-nested: p 없음

words_path = cm.OUT_DIR / f"exp3_words_{cm.BACKBONE}_{cm.TAG}.csv"
words = pd.read_csv(words_path)
all_cols = sorted({c for k in K_GRID for cols in model_specs(k)[0].values() for c in cols})  # exp3와 같은 행 선택 (전 partition)
words = words[(words["target_has_cluster"] == 1) & (words["mass_dropped"] <= MASS_MAX)].dropna(subset=all_cols)
all_cols = sorted({c for k in K_GRID for cols in model_specs(k, PARTITIONS)[0].values() for c in cols})  # 적합에 쓰는 열만
pred_cols = [c for c in all_cols if c not in ("func", "sos", "eos", "punct")]
words[pred_cols] = (words[pred_cols] - words[pred_cols].mean()) / words[pred_cols].std(ddof=0)  # z-score (단어 단위)
print(f"words <- {words_path}  분석 단어 {len(words):,}행")

trials = pd.read_csv(RT_PATH, sep="\t", usecols=["WorkerId", "item", "zone", "RT"])
df = trials.merge(words[["item", "zone"] + all_cols], on=["item", "zone"], how="inner", validate="many_to_one")
df["log_rt"] = np.log(df["RT"])
print(f"trials: {len(df):,}행, 참가자 {df['WorkerId'].nunique()}명")

# 참가자 내 demeaning (참가자 고정효과와 동치), 단어 id = 랜덤절편 group
cols = ["log_rt"] + all_cols
dm = df[cols] - df.groupby("WorkerId")[cols].transform("mean")
word_id = df["item"] * 10000 + df["zone"]


def fit(name, cols):
    t0 = time.time()
    model = sm.MixedLM(dm["log_rt"], sm.add_constant(dm[cols]), groups=word_id)
    for method in ("bfgs", "powell"):
        res = model.fit(reml=False, method=method, maxiter=1000)
        if res.converged and np.isfinite(res.llf) and res.cov_re.iloc[0, 0] > 1e-6:
            break
    print(f"  {name:10s} LL {res.llf:14.2f}  converged={res.converged}  var_word={res.cov_re.iloc[0, 0]:.5f}  "
          f"[{method}] ({time.time() - t0:.0f}s)", flush=True)
    return res


rows = []
fits = {"B": fit("B", BASE), "B+Hw": fit("B+Hw", BASE + with_lags("H_word"))}
for k in K_GRID:
    print(f"K={k}")
    specs, parts = model_specs(k, PARTITIONS)
    for m in ["B+Hc", "B+Hw+Hc"] + [f"{m}[{r}]" for r in PARTITIONS for m in ("B+Hr", "B+Hw+Hr")]:
        fits[m] = fit(m, specs[m])
    for name, big, small, r in COMPARISONS:
        dll = fits[big].llf - fits[small].llf
        added = [c for c in specs[big] if c not in specs[small]]
        nested = all(c in specs[big] for c in specs[small])
        p = fits[big].params
        fam, seed = r.split("_s") if r else ("", "")
        rows.append((k, name, fam, seed, dll, stats.chi2.sf(2 * dll, df=len(added)) if nested else np.nan,
                     p[added[0]], p[added].sum(), fits[big].pvalues[added[0]]))
        print(f"    {name:14s} {r:10s} ΔLL {dll:8.2f}  χ²p {rows[-1][5]:.4f}  β_lag0 {rows[-1][6]:+.5f} (p {rows[-1][8]:.3f})  "
              f"β_total {rows[-1][7]:+.5f}")

out = pd.DataFrame(rows, columns=["k", "comparison", "family", "seed", "dll", "p_lrt", "beta_lag0", "beta_total", "p_lag0"])
out_path = cm.OUT_DIR / f"exp4_lrt_{cm.BACKBONE}_{cm.TAG}.csv"
out.to_csv(out_path, index=False)
print(f"\nLRT -> {out_path}")
pd.set_option("display.width", 200)
out["label"] = out["comparison"] + out["family"].where(out["family"] == "", "[" + out["family"] + "_s" + out["seed"] + "]")
print("ΔLL (in-sample, df=3; Hc-vs-Hr는 non-nested라 p 없음):")
print(out.pivot(index="k", columns="label", values="dll").round(2))
print("χ² p:")
print(out.pivot(index="k", columns="label", values="p_lrt").round(4))
