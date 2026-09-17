"""EXP3: 단어 엔트로피(H_word) vs 클러스터 엔트로피(H_cluster)의 reading-time 설명력 -- 집계(단어) 단위 ΔLogLik 회귀.

입력: exp2 토큰 CSV (H_*, surp_*, K 그리드 열) + Natural Stories RT (data/rt.py의 join_rt로 (item, zone) 조인).
      토큰 -> 단어는 첫 subword 값 채택 (agg="first"), n_tok은 공변량으로 남긴다.
질문: (a) H_cluster가 baseline 너머 RT를 설명하는가, (b) H_word가 이미 있을 때 H_cluster가 *추가로* 설명하는가,
      (c) 그 효과가 의미 있는 partition 덕분인가 -- 같은 크기 분포의 random partition(H_rand)과 비교.

random partition 통제 (exp2가 만든 열, RAND_FAMILIES × RAND_SEEDS):
  rand  = plain permute. randf = 코퍼스 빈도 층 안에서만 permute (클러스터별 빈도 질량 보존 -> H_freq 출발선이 cluster와 같음).
  seed 하나는 주사위 한 번이라 seed마다 따로 모형을 세워 "random partition이 대체로 내는 성능"의 분포를 만들고,
  H_cluster가 그 분포 어디에 있는지 본다. 핵심 검정 Hc-vs-Hr|B+Hw = B+Hw+Hc vs B+Hw+Hr (같은 df, 토큰별 ΔLL 차이의 sign-flip p).
  같은 partition의 H_freq(문맥 없는 빈도 entropy)를 dll 표에 같이 적어 base rate 차이가 항상 옆에 보이게 한다.

공선성 대책 (H_word–H_cluster 상관 0.92~0.99):
  1) 예측력 비교는 nested 모형의 held-out ΔLogLik로 (계수 부호에 의존하지 않음).
  2) 계수 해석은 chain-rule 분해로: H_word = H_cluster + H_within,  H_within = Σ_c p(c) H(w|c)  (hard partition이라 정확).
     {H_cluster, H_within}은 {H_word, H_cluster}와 같은 열공간이라 ΔLL은 동일하고, 계수만 "의미 간 / 의미 내 불확실성"으로
     재해석된다. β_cluster = β_within 검정이 곧 "클러스터가 의미 있는 단위인가"의 검정.

모형 (예측변수는 모두 현재 단어 + lag1 + lag2, spillover):
  B        = zipf 빈도, 글자 수, zipf×길이, func/sos/eos/punct 지표, n_tok, 문장 내 위치, 스토리 내 위치, surp_word (+lag)
  B+Hw, B+Hc_k, B+Hwithin_k, B+Hr_k, B+Hw+Hc_k, B+Hw+Hr_k   (Hr = random partition 하나, family × seed마다 따로)
  B0       = B에서 surp_word를 뺀 것. surprisal과 엔트로피가 같은 분포에서 나와 상관이 높으므로(0.63), surprisal이
             엔트로피 효과를 가리는지 보기 위한 보조 baseline: B0+Hw, B0+Hc_k, B0+Hrand_k, B0+Hw+Hc_k, B0+Hw+Hrand_k
ΔLL: 10-fold CV (fold = 문장 sample_id), 각 fold의 train으로 OLS + σ² 추정, test 토큰의 Gaussian log-density.
     토큰별 ΔLL 차이에 paired sign-flip permutation test.
y:   log(rt_gmean) (= 참가자 평균 log RT) 주 분석, rt_mean 강건성 확인. 가중치 없음 (n_subj 66~97로 거의 균일).
제외: 정답에 클러스터 없음(target_has_cluster=0), mass_dropped>0.5, 스토리 첫 두 단어(lag 결측).

출력: outputs/exp3_words_<BACKBONE>_<TAG>.csv  (단어 표 + 공변량, exp4 MixedLM 입력)
      outputs/exp3_dll_<BACKBONE>_<TAG>.csv    (y × K × 비교 × random partition별 mean ΔLL per token, permutation p, H_freq)
      outputs/exp3_coef_<BACKBONE>_<TAG>.csv   (분해 모형 계수, β_cluster = β_within 검정)
"""

import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from transformers import AutoTokenizer
from wordfreq import zipf_frequency

import common as cm
from data.rt import join_rt, load_records, load_rt  # noqa: E402

DATASET = "naturalstories"
K_GRID = [500, 1000, 2000, 4000, 8000, 16000]
RAND_SEEDS = list(range(42, 52))  # exp2와 같아야 함
RAND_FAMILIES = ("rand", "randf")
PARTITIONS = [f"{fam}_s{seed}" for fam in RAND_FAMILIES for seed in RAND_SEEDS]  # exp2 열 태그: H_<r>_k{K}
N_FOLDS = 10
CV_SEED = 42
N_PERM = 10000
PERM_SEED = 42
LAGS = 2
ZIPF_FLOOR = 1.0  # wordfreq에 없는 단어(0.0)는 '매우 드묾'으로 바닥 처리
MASS_MAX = 0.5
FUNC_POS = {"DT", "IN", "CC", "TO", "PRP", "PRP$", "MD", "WDT", "WP", "WP$", "WRB", "EX", "PDT", "POS", "RP"}
Y_SPECS = {"log_gmean": lambda d: np.log(d["rt_gmean"].to_numpy()), "mean": lambda d: d["rt_mean"].to_numpy()}

# 단어 표 --------------------------------------------------


def build_word_table():
    cache_dir = cm.ROOT / "data" / "hidden" / DATASET / cm.HF_BACKBONE
    records = load_records(cache_dir / "records.jsonl")
    hf_id = cm.CONFIG["backbones"][cm.HF_BACKBONE]["hf_id"]
    hcfg = {**cm.CONFIG["hidden"], **cm.CONFIG["backbones"][cm.HF_BACKBONE].get("hidden", {})}
    tokenizer = AutoTokenizer.from_pretrained(hf_id)

    tok_path = cm.OUT_DIR / f"exp2_entropy_{DATASET}_{cm.BACKBONE}_{cm.TAG}_masked.csv"
    tok_df = pd.read_csv(tok_path).drop(columns=["target_tok"])
    print(f"tokens <- {tok_path}  {len(tok_df):,} rows")
    df = join_rt(tok_df, records, load_rt(), tokenizer, hcfg["max_length"], agg="first")
    print(f"words: {len(df):,} rows (first-subword values)")

    # 공변량
    clean = df["word"].str.strip(cm._PUNCT).str.lower()
    df["length"] = clean.str.len()
    df["zipf"] = clean.map(lambda w: zipf_frequency(w, "en"))
    n_zero = int((df["zipf"] == 0).sum())
    print(f"zipf: wordfreq에 없는 단어 {n_zero}개 -> {ZIPF_FLOOR}로 바닥 처리  예: {df.loc[df['zipf'] == 0, 'word'].unique()[:8].tolist()}")
    df["zipf"] = df["zipf"].clip(lower=ZIPF_FLOOR)
    df["zipf_x_len"] = df["zipf"] * df["length"]
    df["func"] = df["pos"].isin(FUNC_POS).astype(int)
    df["punct"] = df["punct"].astype(int)
    df["sos"] = (df["word_idx"] == 0).astype(int)
    df["eos"] = (df["word_idx"] == df.groupby("sample_id")["word_idx"].transform("max")).astype(int)
    df["sent_pos"] = df["word_idx"]
    df["story_pos"] = df["zone"] / df.groupby("item")["zone"].transform("max")
    within = {f"H_within_k{k}": df["H_word"] - df[f"H_cluster_k{k}"] for k in K_GRID}
    within.update({f"H_within_{r}_k{k}": df["H_word"] - df[f"H_{r}_k{k}"] for k in K_GRID for r in PARTITIONS})
    df = pd.concat([df, pd.DataFrame(within)], axis=1)

    # spillover: 스토리 안에서 zone 순서로 lag (문장 경계는 넘고, 스토리 경계는 안 넘음)
    df = df.sort_values(["item", "zone"]).reset_index(drop=True)
    lag_cols = ["zipf", "length", "surp_word", "H_word"]
    lag_cols += [f"{name}_k{k}" for k in K_GRID for name in ("H_cluster", "H_within")]
    lag_cols += [f"{name}_{r}_k{k}" for k in K_GRID for r in PARTITIONS for name in ("H", "H_within")]
    g = df.groupby("item")
    lagged = {f"{c}_lag{lag}": g[c].shift(lag) for c in lag_cols for lag in range(1, LAGS + 1)}
    return pd.concat([df, pd.DataFrame(lagged)], axis=1)


def with_lags(*cols):
    return [f"{c}_lag{l}" if l else c for c in cols for l in range(LAGS + 1)]


BASE0 = ["func", "sos", "eos", "punct", "n_tok", "sent_pos", "story_pos", "zipf_x_len"] + with_lags("zipf", "length")
BASE = BASE0 + with_lags("surp_word")


def model_specs(k, partitions=PARTITIONS):
    """모형 이름 -> 열 목록. random partition 모형은 이름 뒤에 [<partition>] (예: "B+Hr[randf_s42]")."""
    Hw, Hc, Hwi = with_lags("H_word"), with_lags(f"H_cluster_k{k}"), with_lags(f"H_within_k{k}")
    specs = {
        "B": BASE,
        "B+Hw": BASE + Hw,
        "B+Hc": BASE + Hc,
        "B+Hwi": BASE + Hwi,
        "B+Hw+Hc": BASE + Hw + Hc,
        "B0": BASE0,
        "B0+Hw": BASE0 + Hw,
        "B0+Hc": BASE0 + Hc,
        "B0+Hw+Hc": BASE0 + Hw + Hc,
    }
    parts = {"Hc": Hc, "Hwi": Hwi}
    for r in partitions:
        Hr, Hwr = with_lags(f"H_{r}_k{k}"), with_lags(f"H_within_{r}_k{k}")
        specs.update({f"B+Hr[{r}]": BASE + Hr, f"B+Hw+Hr[{r}]": BASE + Hw + Hr,
                      f"B0+Hr[{r}]": BASE0 + Hr, f"B0+Hw+Hr[{r}]": BASE0 + Hw + Hr})
        parts.update({f"Hr[{r}]": Hr, f"Hwr[{r}]": Hwr})
    return specs, parts


# 모형 간 비교: (이름, 큰 모형, 작은 모형). ΔLL = LL[큰] − LL[작은] per token
COMPARISONS = [
    ("Hw|B", "B+Hw", "B"),
    ("Hc|B", "B+Hc", "B"),
    ("Hwi|B", "B+Hwi", "B"),
    ("Hc|B+Hw", "B+Hw+Hc", "B+Hw"),  # 핵심: H_word 너머 H_cluster의 추가 설명력
    ("Hw|B+Hc", "B+Hw+Hc", "B+Hc"),  # = H_within 너머 (H_cluster 있을 때 H_word 추가분)
    ("surp|B0", "B", "B0"),  # 참고: surprisal 자체의 이득
    ("Hw|B0", "B0+Hw", "B0"),
    ("Hc|B0", "B0+Hc", "B0"),
    ("Hc|B0+Hw", "B0+Hw+Hc", "B0+Hw"),
]
# random partition마다 반복되는 비교: "Hr"가 들어간 모형 이름에 [<partition>]가 붙는다
RAND_COMPARISONS = [
    ("Hr|B", "B+Hr", "B"),
    ("Hr|B+Hw", "B+Hw+Hr", "B+Hw"),  # 통제: random partition의 추가 설명력
    ("Hw|B+Hr", "B+Hw+Hr", "B+Hr"),
    ("Hc-vs-Hr|B", "B+Hc", "B+Hr"),  # 같은 자유도의 두 partition 직접 비교
    ("Hc-vs-Hr|B+Hw", "B+Hw+Hc", "B+Hw+Hr"),  # 핵심: H_word 위에서 의미 partition vs random partition (같은 df)
    ("Hr|B0", "B0+Hr", "B0"),
    ("Hr|B0+Hw", "B0+Hw+Hr", "B0+Hw"),
]


def all_comparisons(partitions=PARTITIONS):
    """(이름, 큰 모형, 작은 모형, partition) -- partition은 random 비교에만 있고 나머지는 ""."""
    rows = [(name, big, small, "") for name, big, small in COMPARISONS]
    for r in partitions:
        tag = lambda m: f"{m}[{r}]" if "Hr" in m else m
        rows += [(name, tag(big), tag(small), r) for name, big, small in RAND_COMPARISONS]
    return rows

# CV ΔLogLik --------------------------------------------------


def cv_loglik(X_all: dict, y, folds):
    """모형별 held-out 토큰 log-likelihood (n,) -- train OLS의 ŷ, σ²(MLE) 기준 Gaussian log-density."""
    ll = {m: np.empty(len(y)) for m in X_all}
    for tr, te in folds:
        for m, X in X_all.items():
            beta, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
            resid = y[tr] - X[tr] @ beta
            s2 = resid @ resid / len(tr)
            r = y[te] - X[te] @ beta
            ll[m][te] = -0.5 * (np.log(2 * np.pi * s2) + r**2 / s2)
    return ll


def sign_flip_test(D, rng):
    """paired sign-flip permutation test, 열마다: H0 mean(D[:, j])=0 (two-sided). D (n, m) -> p (m,).
    같은 sign 벡터를 모든 열에 재사용한다 (열 수만큼 빨라지고, 열별 검정은 각각 유효)."""
    obs = np.abs(D.mean(axis=0))
    n = D.shape[0]
    count = np.zeros(D.shape[1])
    for s in range(0, N_PERM, 500):
        signs = rng.choice([-1.0, 1.0], size=(min(500, N_PERM - s), n))
        count += (np.abs(signs @ D / n) >= obs).sum(axis=0)
    return (count + 1) / (N_PERM + 1)


def make_folds(sample_ids):
    rng = np.random.default_rng(CV_SEED)
    uniq = rng.permutation(np.unique(sample_ids))
    idx = np.arange(len(sample_ids))
    for part in np.array_split(uniq, N_FOLDS):
        te = np.isin(sample_ids, part)
        yield idx[~te], idx[te]


def design(df, cols):
    X = df[cols].to_numpy(dtype=float)
    return np.column_stack([np.ones(len(X)), X])


# 계수 (분해 모형) --------------------------------------------------


def coef_table(df, y, k, parts, yname, partitions=PARTITIONS):
    """B + H_cluster + H_within (및 random 대응) 전체 데이터 OLS, z-scored 연속 예측변수, HC3 SE.
    lag0 계수와 lag 합(total)을 보고하고, β_cluster = β_within (lag0, total) Wald 검정."""
    rows = []
    for tag, a, b in [("cluster", "Hc", "Hwi")] + [(r, f"Hr[{r}]", f"Hwr[{r}]") for r in partitions]:
        cols = BASE + parts[a] + parts[b]
        Xdf = df[cols].astype(float)
        Xdf = (Xdf - Xdf.mean()) / Xdf.std(ddof=0)
        res = sm.OLS(y, sm.add_constant(Xdf)).fit(cov_type="HC3")
        names = list(res.params.index)
        for nm in parts[a] + parts[b]:
            rows.append((yname, k, tag, nm, res.params[nm], res.bse[nm], res.pvalues[nm]))

        def contrast(sel_a, sel_b, label):
            c = np.zeros(len(names))
            for nm in sel_a:
                c[names.index(nm)] = 1
            for nm in sel_b:
                c[names.index(nm)] -= 1
            t = res.t_test(c)
            rows.append((yname, k, tag, label, *(np.asarray(v).item() for v in (t.effect, t.sd, t.pvalue))))

        contrast(parts[a][:1], parts[b][:1], "beta_a-beta_b (lag0)")
        contrast(parts[a], parts[b], "beta_a-beta_b (total)")
        contrast(parts[a], [], "beta_a (total)")
        contrast(parts[b], [], "beta_b (total)")
        rows.append((yname, k, tag, "r2_adj", res.rsquared_adj, np.nan, np.nan))
    return rows


# main --------------------------------------------------

if __name__ == "__main__":
    df = build_word_table()
    words_path = cm.OUT_DIR / f"exp3_words_{cm.BACKBONE}_{cm.TAG}.csv"
    df.to_csv(words_path, index=False)
    print(f"words -> {words_path}  {len(df):,} rows")

    n0 = len(df)
    df = df[(df["target_has_cluster"] == 1) & (df["mass_dropped"] <= MASS_MAX)]
    n1 = len(df)
    all_cols = sorted({c for k in K_GRID for cols in model_specs(k)[0].values() for c in cols})
    df = df.dropna(subset=all_cols).reset_index(drop=True)
    print(f"제외: 클러스터 없음/mass_dropped>{MASS_MAX} {n0 - n1}행, lag 결측 {n1 - len(df)}행 -> 분석 {len(df):,}행")

    folds = list(make_folds(df["sample_id"].to_numpy()))
    rng = np.random.default_rng(PERM_SEED)
    comps = all_comparisons()
    dll_rows, coef_rows = [], []
    for yname, yfn in Y_SPECS.items():
        y = yfn(df)
        for k in K_GRID:
            specs, parts = model_specs(k)
            ll = cv_loglik({m: design(df, cols) for m, cols in specs.items()}, y, folds)
            D = np.column_stack([ll[big] - ll[small] for _, big, small, _ in comps])  # (n, 비교 수)
            pvals = sign_flip_test(D, rng)
            for (name, big, small, r), d, p in zip(comps, D.T, pvals):
                fam, seed = r.split("_s") if r else ("", "")
                H_freq_r = df[f"H_freq_{r}_k{k}"].iloc[0] if r else np.nan
                dll_rows.append((yname, k, name, fam, seed, d.mean(), d.std(ddof=1) / np.sqrt(len(d)), p, len(d),
                                 df[f"H_freq_cluster_k{k}"].iloc[0], H_freq_r))
            coef_rows += coef_table(df, y, k, parts, yname)
            r = {name: ll[b].mean() - ll[s].mean() for name, b, s, part in comps if not part}
            rm = {name: np.mean([ll[b].mean() - ll[s].mean() for name2, b, s, part in comps if name2 == name and part])
                  for name in ("Hr|B", "Hr|B+Hw", "Hc-vs-Hr|B+Hw", "Hr|B0")}
            print(f"[{yname}] K={k:>6}  ΔLL/token ×1e3:  Hw|B {r['Hw|B']*1e3:6.2f}  Hc|B {r['Hc|B']*1e3:6.2f}  "
                  f"Hwi|B {r['Hwi|B']*1e3:6.2f}  Hr|B {rm['Hr|B']*1e3:6.2f}  |  Hc|B+Hw {r['Hc|B+Hw']*1e3:6.2f}  "
                  f"Hr|B+Hw {rm['Hr|B+Hw']*1e3:6.2f}  Hc-vs-Hr|B+Hw {rm['Hc-vs-Hr|B+Hw']*1e3:6.2f}  Hw|B+Hc {r['Hw|B+Hc']*1e3:6.2f}  |  "
                  f"(no surp) Hw|B0 {r['Hw|B0']*1e3:6.2f}  Hc|B0 {r['Hc|B0']*1e3:6.2f}  Hr|B0 {rm['Hr|B0']*1e3:6.2f}  "
                  f"Hc|B0+Hw {r['Hc|B0+Hw']*1e3:6.2f}   (Hr = {len(PARTITIONS)} partition 평균)")

    dll = pd.DataFrame(dll_rows, columns=["y", "k", "comparison", "family", "seed", "dll_mean", "dll_se", "p_perm", "n",
                                          "H_freq_cluster", "H_freq_rand"])
    dll_path = cm.OUT_DIR / f"exp3_dll_{cm.BACKBONE}_{cm.TAG}.csv"
    dll.to_csv(dll_path, index=False)
    coef = pd.DataFrame(coef_rows, columns=["y", "k", "partition", "term", "beta", "se", "p"])
    coef_path = cm.OUT_DIR / f"exp3_coef_{cm.BACKBONE}_{cm.TAG}.csv"
    coef.to_csv(coef_path, index=False)
    print(f"\nΔLL -> {dll_path}\ncoef -> {coef_path}")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    for yname in Y_SPECS:
        sub = dll[dll["y"] == yname]
        fixed, rnd = sub[sub["family"] == ""], sub[sub["family"] != ""]
        print(f"\n== {yname}: held-out ΔLL per token ×1e3 (행 K, 열 비교) / permutation p ==")
        print((fixed.pivot(index="k", columns="comparison", values="dll_mean") * 1e3).round(2))
        print(fixed.pivot(index="k", columns="comparison", values="p_perm").round(3))

        print(f"\n== {yname}: random partition 비교, seed {len(RAND_SEEDS)}개 분포 (ΔLL ×1e3: mean [min, max], p<.05인 seed 수) ==")
        g = rnd.groupby(["comparison", "family", "k"])
        summ = g.agg(mean=("dll_mean", "mean"), lo=("dll_mean", "min"), hi=("dll_mean", "max"),
                     n_sig=("p_perm", lambda p: int((p < 0.05).sum())), H_freq_rand=("H_freq_rand", "mean")).reset_index()
        for comp in ("Hr|B+Hw", "Hc-vs-Hr|B+Hw", "Hr|B", "Hc-vs-Hr|B"):
            print(f"  -- {comp}")
            for fam in RAND_FAMILIES:
                s_ = summ[(summ["comparison"] == comp) & (summ["family"] == fam)].set_index("k")
                print(f"     {fam:6s} " + "  ".join(f"K={k}: {row['mean']*1e3:5.2f} [{row['lo']*1e3:5.2f},{row['hi']*1e3:5.2f}] "
                                                     f"sig {int(row['n_sig']):2d}" for k, row in s_.iterrows()))
        # H_cluster의 위치: Hc|B+Hw의 ΔLL이 random partition 분포에서 몇 번째인가 (seed 중 Hc 이상인 비율)
        print(f"  -- Hc|B+Hw 대비: ΔLL(Hr|B+Hw) >= ΔLL(Hc|B+Hw)인 seed 비율 / base rate H_freq (cluster vs rand 평균)")
        for k in K_GRID:
            hc = fixed[(fixed["comparison"] == "Hc|B+Hw") & (fixed["k"] == k)]["dll_mean"].item()
            line = f"     K={k:>6}  Hc|B+Hw {hc*1e3:5.2f}  H_freq_cluster {fixed[fixed['k'] == k]['H_freq_cluster'].iloc[0]:.3f}"
            for fam in RAND_FAMILIES:
                hr = rnd[(rnd["comparison"] == "Hr|B+Hw") & (rnd["family"] == fam) & (rnd["k"] == k)]
                line += f"   {fam}: {(hr['dll_mean'] >= hc).mean():.1f} H_freq {hr['H_freq_rand'].mean():.3f}"
            print(line)

        print(f"\n== {yname}: 분해 모형 계수 (z-scored, HC3), lag0 β와 total β (random은 family별 seed 평균) ==")
        sub = coef[(coef["y"] == yname) & coef["term"].str.startswith("beta")].copy()
        sub["partition"] = sub["partition"].str.replace(r"_s\d+$", "", regex=True)
        print(sub.pivot_table(index=["k", "partition"], columns="term", values="beta").round(4))
        print("p-values (random은 seed 평균 -- 참고용):")
        print(sub.pivot_table(index=["k", "partition"], columns="term", values="p").round(4))
