"""
    coinco_win_rate : 논문 3.2 CoinCo 검증 표. delta_p.py masked 결과를 읽어 대체어 우위율과 ΔP 의 시드 평균을 K 별로 정리한다.
    실행 : python coinco_win_rate.py
    입력 : outputs/<bb>/coinco_deltap/pair_rate_masked{,_s1,_s2,_s3}.csv (delta_p.py masked [seed=N] 결과)
    출력 : outputs/<bb>/coinco/win_rate_masked.csv
"""


import numpy as np
import pandas as pd

import common as cm

SRC_DIR = cm.OUT_DIR / "coinco_deltap"
SRC_FILES = ["pair_rate_masked.csv", "pair_rate_masked_s1.csv", "pair_rate_masked_s2.csv", "pair_rate_masked_s3.csv"]  # 시드 42, 1, 2, 3
OUT_DIR = cm.OUT_DIR / "coinco"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 시드 파일 세로로 쌓기 --------------------------------------------------
parts = []
for f in SRC_FILES:
    p = SRC_DIR / f
    if not p.exists():
        print(f"없음, 건너뜀: {p}")
        continue
    d = pd.read_csv(p)
    d["seed_file"] = f
    parts.append(d)
    print(f"<- {p}  K {sorted(d['k'].tolist())}")
raw = pd.concat(parts, ignore_index=True)

# K별 시드 평균 --------------------------------------------------
rows = []
for k, g in raw.groupby("k", sort=True):
    assert g["n_records"].nunique() == 1, f"K={k}: 시드 파일마다 n_records가 다름"
    rows.append({
        "K": int(k),
        "n_items": int(g["n_records"].iloc[0]),
        "win_rate": g["win_rate"].mean(),
        "shuffle_mean": g["win_perm_mean"].mean(),
        "shuffle_sd": g["win_perm_std"].mean(),
        "dP": g["delta"].mean(),
        "dP_shuffle": g["delta_perm_mean"].mean(),
        "n_seeds": int(len(g)),
        "win_rate_seed_sd": g["win_rate"].std(ddof=0) if len(g) > 1 else np.nan,
    })
tab = pd.DataFrame(rows)
tab["lift_win"] = tab["win_rate"] / tab["shuffle_mean"]  # 대체어 우위율의 셔플 기준선 대비 배율
tab["lift_dp"] = tab["dP"] / tab["dP_shuffle"]  # ΔP의 셔플 기준선 대비 배율
csv_path = OUT_DIR / "win_rate_masked.csv"
tab.to_csv(csv_path, index=False)
print(f"\n-> {csv_path}\n")
print(tab.round({"win_rate": 4, "shuffle_mean": 4, "shuffle_sd": 4, "dP": 3, "dP_shuffle": 3, "win_rate_seed_sd": 4, "lift_win": 2, "lift_dp": 2}).to_string(index=False))

