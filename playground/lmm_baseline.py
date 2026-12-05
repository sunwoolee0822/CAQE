"""
    lmm_baseline : S_freq 기준 forward selection 으로 RT LMM 의 base 모형 M* 를 정한다 (y = log RT, 참가자·스토리 랜덤 절편).
    실행 : python lmm_baseline.py [bb=bert]
    입력 : outputs/<bb>/words.csv, s_freq.csv, data/raw/natural_stories/naturalstories_RTS/processed_RTs.tsv (참가자별 RT)
    출력 : outputs/<bb>/lmm/baseline_steps.csv, baseline_mstar.txt, baseline_fixef.csv, baseline_ranef.csv
"""

import time

import numpy as np
import pandas as pd
from pymer4.models import Lmer
from scipy import stats

import common as cm
from data.rt import RT_PATH  # noqa: E402
from words import load_words  # noqa: E402

RT_MIN, RT_MAX = 50, 3000
ALPHA = 0.05
MAIN_CANDIDATES = ["punct", "func", "eos", "sos"]
INTERACTIONS = ["punct", "eos", "sos"]
RANDOM = "(1|WorkerId) + (1|story)"
N_RANEF = 2
Y = "log_rt"
FIXED0 = ["freq", "log_length", "story_pos"]
OUT = cm.OUT_DIR / "lmm"
N_OLD = 848_875  # 옛 rt_word2 행 수 (같은 필터) -- 참고 비교


def load_trials():
    """참가자 × 단어 행. 열: log_rt, WorkerId, story, word, freq, log_length, story_pos, punct, func, eos, sos."""
    words = load_words()[["sample_id", "word_idx", "item", "zone", "length", "story_pos", "punct", "func", "eos", "sos"]].rename(columns={"item": "story"})
    S = pd.read_csv(cm.OUT_DIR / "s_freq.csv", usecols=["sample_id", "word_idx", "S_freq"])
    words = words.merge(S, on=["sample_id", "word_idx"], validate="one_to_one")
    words["freq"] = (words["S_freq"] - words["S_freq"].mean()) / words["S_freq"].std(ddof=0)
    words["log_length"] = np.log(words["length"])
    print(f"단어 {len(words):,}개 (words.csv), freq = z(S_freq)  (단어 필터 없음)")
    assert len(words) == 10_256

    trials = pd.read_csv(RT_PATH, sep="\t", usecols=["WorkerId", "item", "zone", "RT"]).rename(columns={"item": "story"})
    n0 = len(trials)
    trials = trials[(trials["RT"] >= RT_MIN) & (trials["RT"] <= RT_MAX)]
    df = trials.merge(words[["story", "zone", "freq", "log_length", "story_pos", "punct", "func", "eos", "sos"]], on=["story", "zone"], how="inner", validate="many_to_one")
    df[Y] = np.log(df["RT"])
    df["story"] = df["story"].astype(str)
    df["word"] = df["story"] + "_" + df["zone"].astype(str)
    df["WorkerId"] = df["WorkerId"].astype(str)
    print(f"시행: {n0:,} -> RT {RT_MIN}~{RT_MAX}ms {len(trials):,} -> 단어와 결합 {len(df):,}행 "
          f"(참가자 {df['WorkerId'].nunique()}, 스토리 {df['story'].nunique()}, 단어 {df['word'].nunique():,})   옛 n {N_OLD:,} {'일치' if len(df) == N_OLD else '불일치'}")
    return df[[Y, "WorkerId", "story", "word", "freq", "log_length", "story_pos", "punct", "func", "eos", "sos"]]


def fit(fixed, data):
    t0 = time.time()
    m = Lmer(f"{Y} ~ {fixed} + {RANDOM}", data=data)
    m.fit(REML=False, summarize=False)
    return m, len(m.coefs) + N_RANEF + 1, time.time() - t0


def lrt(ll1, k1, ll0, k0):
    chi2, ddf = 2 * (ll1 - ll0), k1 - k0
    return chi2, ddf, stats.chi2.sf(chi2, df=ddf)


if __name__ == "__main__":
    print(f"랜덤효과: {RANDOM}   0단계 고정: {FIXED0}   결과 -> {OUT}")
    data = load_trials()
    OUT.mkdir(exist_ok=True)
    out = lambda name: OUT / f"baseline_{name}"  # noqa: E731
    rows = []

    def record(stage, cand, fixed, m, n_par, sec, base_ll, base_k, base_aic, adopted):
        chi2, ddf, p = lrt(m.logLike, n_par, base_ll, base_k) if base_ll is not None else (np.nan, 0, np.nan)
        rows.append({"stage": stage, "candidate": cand, "fixed": fixed, "random": RANDOM, "n_par": n_par, "n": int(len(m.residuals)),
                     "logLik": m.logLike, "AIC": m.AIC, "BIC": m.BIC,
                     "dLL": m.logLike - base_ll if base_ll is not None else np.nan,
                     "dAIC": m.AIC - base_aic if base_aic is not None else np.nan,
                     "lrt_chi2": chi2, "lrt_df": ddf, "lrt_p": p, "adopted": adopted, "fit_sec": sec,
                     "warnings": "; ".join(str(w) for w in (m.warnings or []))})
        print(f"  [{stage}] + {cand:<11} LL {m.logLike:12.2f}  AIC {m.AIC:11.1f}  BIC {m.BIC:11.1f}  ΔLL {rows[-1]['dLL']:8.2f}  ΔAIC {rows[-1]['dAIC']:8.1f}"
              f"  LRT χ²({ddf}) {chi2:7.2f} p {p:.4g}  {'<- 채택' if adopted else ''}  [{sec:.0f}s]", flush=True)

    # 0단계
    fixed = " + ".join(FIXED0)
    m, k, sec = fit(fixed, data)
    record("0", fixed, fixed, m, k, sec, None, None, None, True)
    cur = (m, k, fixed)

    # 1단계: 주효과 forward selection
    remaining, step = list(MAIN_CANDIDATES), 1
    while remaining:
        trials_ = []
        for x in remaining:
            f = f"{cur[2]} + {x}"
            m, k, sec = fit(f, data)
            trials_.append((x, f, m, k, sec))
        sig = [(t[2].logLike - cur[0].logLike, t) for t in trials_ if lrt(t[2].logLike, t[3], cur[0].logLike, cur[1])[2] < ALPHA]
        best = max(sig, key=lambda z: z[0])[1] if sig else None
        for t in trials_:
            record(f"1.{step}", t[0], t[1], t[2], t[3], t[4], cur[0].logLike, cur[1], cur[0].AIC, t is best)
        if best is None:
            print(f"  [1.{step}] 유의한 후보 없음 -> base = {cur[2]}")
            break
        cur = (best[2], best[3], best[1])
        remaining.remove(best[0])
        step += 1
    base_fixed = cur[2]

    # 2단계: 상호작용
    for x in INTERACTIONS:
        if x not in base_fixed.split(" + "):
            print(f"  [2] freq:{x} 건너뜀 ({x}가 base에 없음)")
            continue
        f = f"{cur[2]} + freq:{x}"
        m, k, sec = fit(f, data)
        p = lrt(m.logLike, k, cur[0].logLike, cur[1])[2]
        record("2", f"freq:{x}", f, m, k, sec, cur[0].logLike, cur[1], cur[0].AIC, p < ALPHA)
        if p < ALPHA:
            cur = (m, k, f)
    mstar, mstar_fixed = cur[0], cur[2]

    steps = pd.DataFrame(rows)
    steps.to_csv(out("steps.csv"), index=False)
    out("mstar.txt").write_text(mstar_fixed + "\n")
    mstar.coefs.rename_axis("term").reset_index().to_csv(out("fixef.csv"), index=False)
    mstar.ranef_var.rename_axis("group").reset_index().to_csv(out("ranef.csv"), index=False)
    print(f"\nbase: {Y} ~ {base_fixed}\nM*:   {Y} ~ {mstar_fixed} + {RANDOM}   (n = {int(len(mstar.residuals)):,})")
    print(f"steps -> {out('steps.csv')}\nM* -> {out('mstar.txt')}")
    pd.set_option("display.width", 250)
    print(steps[["stage", "candidate", "fixed", "logLik", "AIC", "BIC", "dLL", "dAIC", "lrt_p", "adopted"]].round({"logLik": 2, "AIC": 1, "BIC": 1, "dLL": 2, "dAIC": 1, "lrt_p": 4}).to_string(index=False))
    print("\nM* 고정효과:")
    print(mstar.coefs[["Estimate", "SE", "T-stat", "P-val"]].round(5).to_string())
    print("\nM* 랜덤효과 분산:")
    print(mstar.ranef_var.to_string())
