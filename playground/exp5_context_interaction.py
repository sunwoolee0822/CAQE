"""EXP5: 엔트로피 효과가 단어의 맥락(구두점/기능어/문장 경계)에 따라 달라지는가 -- H × 지표 상호작용 (단어 단위).

exp3/exp4는 "H가 RT를 설명하는가", 여기서는 "H의 효과가 맥락에 따라 달라지는가"를 묻는다. 모형:

    y_j = β0 + β_H·H_j + γ_punct·H_j·X_punct,j + γ_func·H_j·X_func,j + γ_sos·H_j·X_sos,j + γ_eos·H_j·X_eos,j
          + (BASE 공변량) + ε_j

  H       : H_word, H_cluster_k{K}, H_rand_s42_k{K}, H_randf_s42_k{K} -- 각각 따로 적합 (K 그리드 전체)
  주효과   : exp3와 같이 H의 lag0 + lag1 + lag2. 상호작용의 H는 lag0만 (lag 확장 없음).
  X_*     : exp3 단어 표의 binary 지표 (punct / func / sos / eos) 재사용
  BASE    : exp3의 BASE 그대로 (surprisal 포함, lag 구조 포함)
  단위     : exp3와 같은 단어 단위(참가자 평균). 식의 참가자·문장 랜덤효과 u_i, v_s는 집계 단위에서 생략되고, 문장 효과는
            sample_id 클러스터 표준오차(p_cluster)로 대체해 HC3 옆에 같이 보고한다. 시행 단위 LMM은 결과 보고 나서 별도 판단.

분석:
  1) 계수 검정: 전체 데이터 OLS (M4), 연속 예측변수 z-score (지표는 0/1 그대로, 상호작용 = z(H)·X), HC3 SE + 클러스터 SE.
     γ_*는 "X=1인 단어에서 H 기울기가 얼마나 달라지는가" (H 1 SD당, y 단위). β_H(lag0)도 함께.
  2) 증분 ΔLL: M0 = BASE + H(lag0..2),  M1 = M0 + H×punct,  M2 = M1 + H×func,  M3 = M2 + H×sos,  M4 = M3 + H×eos.
     각 단계 ΔLL과 M4|M0 합계, 그리고 순서 의존성 확인용으로 각 상호작용을 M0에 *단독* 추가한 ΔLL.
     exp3와 동일: 문장(sample_id) 10-fold CV held-out Gaussian log-density, 토큰별 ΔLL에 sign-flip permutation p.
  y = log(rt_gmean) 주 분석, rt_mean 강건성. 행 선택은 exp3/exp4와 동일 (분석 단어 집합이 같다).

입력: outputs/exp3_words_<BACKBONE>_<TAG>.csv
출력: outputs/exp5_coef_<BACKBONE>_<TAG>.csv  (y × K × H × 항: beta, se, p_hc3, p_cluster)
      outputs/exp5_dll_<BACKBONE>_<TAG>.csv   (y × K × H × 비교: mean ΔLL per token, se, permutation p)
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm

import common as cm
from exp3_rt_regression import (  # noqa: E402
    BASE, K_GRID, MASS_MAX, PERM_SEED, Y_SPECS, cv_loglik, design, make_folds, model_specs, sign_flip_test, with_lags,
)

RAND_SEED = 42  # random partition은 seed 하나만 (exp3에서 seed 간 차이가 작았음)
INDICATORS = ["punct", "func", "sos", "eos"]  # 상호작용 추가 순서 (M1..M4)
H_VARS = {"Hw": "H_word", "Hc": "H_cluster_k{k}", "Hr": f"H_rand_s{RAND_SEED}_k{{k}}", "Hrf": f"H_randf_s{RAND_SEED}_k{{k}}"}
BINARY = {"func", "sos", "eos", "punct"}


def h_cases():
    """(태그, K, H 열 이름). H_word는 K와 무관하니 한 번만."""
    for tag, tmpl in H_VARS.items():
        for k in ([""] if tag == "Hw" else K_GRID):
            yield tag, k, tmpl.format(k=k)


def specs_for(h):
    """모형 이름 -> 열 목록. 상호작용 열 이름은 '<H>:x<지표>'."""
    inter = {x: f"{h}:x{x}" for x in INDICATORS}
    m0 = BASE + with_lags(h)
    specs, cum = {"M0": m0}, list(m0)
    for i, x in enumerate(INDICATORS, 1):
        cum = cum + [inter[x]]
        specs[f"M{i}"] = cum
    for x in INDICATORS:
        specs[f"M0+{x}"] = m0 + [inter[x]]
    return specs, inter


# (이름, 큰 모형, 작은 모형)
COMPARISONS = [(f"M{i}|M{i - 1}", f"M{i}", f"M{i - 1}") for i in range(1, len(INDICATORS) + 1)]
COMPARISONS += [("M4|M0", "M4", "M0")] + [(f"{x}|M0", f"M0+{x}", "M0") for x in INDICATORS]


def coef_rows(df, y, yname, k, tag, h, specs, inter):
    """M4 전체 데이터 OLS: β_H(lag0..2), γ_* 계수와 HC3 / sample_id 클러스터 p."""
    cols = specs["M4"]
    res_hc3 = sm.OLS(y, sm.add_constant(df[cols].astype(float))).fit(cov_type="HC3")
    res_cl = sm.OLS(y, sm.add_constant(df[cols].astype(float))).fit(cov_type="cluster", cov_kwds={"groups": df["sample_id"].to_numpy()})
    terms = [(f"beta_H_lag{l}", c) for l, c in enumerate(with_lags(h))] + [(f"gamma_{x}", inter[x]) for x in INDICATORS]
    return [(yname, k, tag, h, name, res_hc3.params[c], res_hc3.bse[c], res_hc3.pvalues[c], res_cl.bse[c], res_cl.pvalues[c])
            for name, c in terms] + [(yname, k, tag, h, "r2_adj", res_hc3.rsquared_adj, np.nan, np.nan, np.nan, np.nan)]


if __name__ == "__main__":
    words_path = cm.OUT_DIR / f"exp3_words_{cm.BACKBONE}_{cm.TAG}.csv"
    df = pd.read_csv(words_path)
    n0 = len(df)
    all_cols = sorted({c for k in K_GRID for cols in model_specs(k)[0].values() for c in cols})  # exp3/exp4와 같은 행 선택
    df = df[(df["target_has_cluster"] == 1) & (df["mass_dropped"] <= MASS_MAX)].dropna(subset=all_cols).reset_index(drop=True)
    print(f"words <- {words_path}  {n0:,}행 -> 분석 {len(df):,}행 (exp3와 같은 규칙)")

    # 연속 예측변수 z-score (지표는 0/1 유지), 상호작용 = z(H_lag0) × X
    h_cols = [h for _, _, h in h_cases()]
    cont = sorted({c for c in BASE if c not in BINARY} | {f"{h}_lag{l}" if l else h for h in h_cols for l in range(3)})
    df[cont] = (df[cont] - df[cont].mean()) / df[cont].std(ddof=0)
    inter_cols = {f"{h}:x{x}": df[h] * df[x] for h in h_cols for x in INDICATORS}
    df = pd.concat([df, pd.DataFrame(inter_cols)], axis=1)
    print("지표 비율: " + "  ".join(f"{x} {df[x].mean():.3f}" for x in INDICATORS)
          + f"   (punct∧eos {(df['punct'] & df['eos']).mean():.3f}, punct∧func {(df['punct'] & df['func']).mean():.3f})")

    folds = list(make_folds(df["sample_id"].to_numpy()))
    rng = np.random.default_rng(PERM_SEED)
    dll_rows, crows = [], []
    for yname, yfn in Y_SPECS.items():
        y = yfn(df)
        for tag, k, h in h_cases():
            specs, inter = specs_for(h)
            ll = cv_loglik({m: design(df, cols) for m, cols in specs.items()}, y, folds)
            D = np.column_stack([ll[big] - ll[small] for _, big, small in COMPARISONS])
            pvals = sign_flip_test(D, rng)
            for (name, _, _), d, p in zip(COMPARISONS, D.T, pvals):
                dll_rows.append((yname, k, tag, h, name, d.mean(), d.std(ddof=1) / np.sqrt(len(d)), p, len(d)))
            crows += coef_rows(df, y, yname, k, tag, h, specs, inter)
            r = dict(zip([c[0] for c in COMPARISONS], D.mean(axis=0) * 1e3))
            print(f"[{yname}] {tag:3s} K={str(k):>5}  ΔLL×1e3  M4|M0 {r['M4|M0']:6.2f}  단계: "
                  + "  ".join(f"{x} {r[f'M{i}|M{i - 1}']:5.2f}" for i, x in enumerate(INDICATORS, 1))
                  + "  |  단독: " + "  ".join(f"{x} {r[f'{x}|M0']:5.2f}" for x in INDICATORS))

    dll = pd.DataFrame(dll_rows, columns=["y", "k", "H", "H_col", "comparison", "dll_mean", "dll_se", "p_perm", "n"])
    coef = pd.DataFrame(crows, columns=["y", "k", "H", "H_col", "term", "beta", "se_hc3", "p_hc3", "se_cluster", "p_cluster"])
    dll_path = cm.OUT_DIR / f"exp5_dll_{cm.BACKBONE}_{cm.TAG}.csv"
    coef_path = cm.OUT_DIR / f"exp5_coef_{cm.BACKBONE}_{cm.TAG}.csv"
    dll.to_csv(dll_path, index=False)
    coef.to_csv(coef_path, index=False)
    print(f"\nΔLL -> {dll_path}\ncoef -> {coef_path}")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    order = ["Hw", "Hc", "Hr", "Hrf"]
    for yname in Y_SPECS:
        sub = dll[dll["y"] == yname].copy()
        sub["H"] = pd.Categorical(sub["H"], order)
        print(f"\n== {yname}: held-out ΔLL per token ×1e3 (행 H × K, 열 비교) ==")
        print((sub.pivot_table(index=["H", "k"], columns="comparison", values="dll_mean", observed=True)[[c for c, *_ in COMPARISONS]] * 1e3).round(2))
        print("permutation p:")
        print(sub.pivot_table(index=["H", "k"], columns="comparison", values="p_perm", observed=True)[[c for c, *_ in COMPARISONS]].round(3))

        sub = coef[(coef["y"] == yname) & (coef["term"] != "r2_adj")].copy()
        sub["H"] = pd.Categorical(sub["H"], order)
        terms = ["beta_H_lag0"] + [f"gamma_{x}" for x in INDICATORS]
        print(f"\n== {yname}: M4 계수 (z-scored H, 지표 0/1; y 단위, H 1 SD당) ==")
        print(sub.pivot_table(index=["H", "k"], columns="term", values="beta", observed=True)[terms].round(4))
        print("p (HC3):")
        print(sub.pivot_table(index=["H", "k"], columns="term", values="p_hc3", observed=True)[terms].round(3))
        print("p (sample_id cluster):")
        print(sub.pivot_table(index=["H", "k"], columns="term", values="p_cluster", observed=True)[terms].round(3))
