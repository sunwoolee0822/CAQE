# tt_freq_kmeans — Turing test 발화 정보량 분석 (Frequency / K-means)

튜링 테스트 대화(질문자 1명 + 인간 증인 1명 + AI 증인 1명)에서 **증인 발화의 단어 정보량 분포**가
인간과 AI 사이에 얼마나 다른지, 그 차이가 **AI 의 승률**(인간으로 판정된 비율)과 어떻게
관련되는지 봅니다.

정보량은 두 방식으로 계산합니다.

1. **Frequency** – 단어 빈도: `I(w) = -log2 P(w)`
2. **K-means** – 문맥 임베딩의 클러스터 빈도: `I(w) = -log2 P(cluster(w))`

`../code_old/` 는 VQ-VAE / MLM 엔트로피를 쓰던 이전 코드이며, 이 폴더는 그중 빈도 + K-means
부분만 새로 정리한 것입니다. 이 폴더만으로 독립적으로 실행됩니다.

## 폴더 구조

```
tt_freq_kmeans/
├── README.md
├── requirements.txt         # 필요한 패키지
├── run_pipeline.ipynb       # 환경 확인 → 01 → 02 → 03 → 04 → 결과 보기 (순서대로 실행)
├── common.py                # 경로 / 설정 / 불러오기 함수 (모든 스크립트가 import)
├── 01_preprocess.py         # 원본 csv → 발화 / 단어 테이블
├── 02_compute_info.py       # 단어 정보량 (빈도, K-means) → 발화별 집계
├── 03_analyze.py            # 인간 vs AI 분포 거리, 승률 관계, 그림
├── 04_ib_trajectory.py      # IB 궤적: 턴별 (문맥 유지, 구별 가능성) 상호정보량 경로
├── data/
│   ├── raw/tt_transcripts.csv   # 원본 (게임당 2행: 인간 증인 1 + AI 증인 1)
│   ├── utterances.pkl / .csv    # 01 결과: 발화 단위
│   ├── words.pkl                # 01 결과: 단어 단위
│   ├── info_word.pkl            # 02 결과: 단어별 정보량 + 클러스터 ID
│   ├── info_utterance.pkl       # 02 결과: 발화별 정보량 (_mean / _sum)
│   └── cache/                   # 02 캐시: emb_<backbone>.npy, labels_<backbone>_K<k>.npy
└── results/                 # 03 / 04 결과: csv + png
```

## 파일 설명

### `common.py`
- 경로 상수(`RAW_CSV`, `DATA_DIR`, `CACHE_DIR`, `RESULT_DIR`, 각 pkl 경로)와 실험 설정
  - `BACKBONES` : `BERT`(bert-base-uncased), `RoBERTa`(roberta-base), `ModernBERT`(answerdotai/ModernBERT-base)
  - `K_LIST = [100, 1000, 8000]` (8000 은 이전 VQ-VAE 코드북 크기와 동일)
  - `SEED = 42`, `N_BINS = 30`, `SMOOTH = 1e-10` (03 의 히스토그램 bin 수와 스무딩)
- `tokenize_words(text)` : 단어 분리 규칙 `\b\w+\b` (이전 코드와 동일)
- 불러오기: `load_utterances()`, `load_words()`, `load_info(witness_only=True)`, `load_word_info()`
- `info_columns(df, stat)` : 정보량 컬럼 목록 (`freq_mean`, `kmeans_BERT_K1000_mean` …)
- `win_rates()` : AI 별 승률을 원본 csv 에서 직접 계산 (`is_correct == False` 인 AI 행의 비율
  = 판정자가 AI 를 인간으로 고른 비율). `ai_sources_sorted()` 는 승률 내림차순 AI 이름.

### `01_preprocess.py`
- 입력: `data/raw/tt_transcripts.csv`. transcript 의 `I:` 줄 = 질문자(interrogator), `W:` 줄 = 증인(witness).
  접두어 없는 줄은 앞 메시지에 이어 붙이고, `NA: NA` 줄과 단어가 0개인 발화는 버립니다.
- 출력
  - `data/utterances.pkl` : 발화 1개 = 1행.
    `utt_id, game_id, conversation_label, witness, role, source, turn, text, words, n_words`
    - `source` : 증인 발화면 `human` 또는 AI 이름(소문자), 질문자 발화면 `interrogator`
    - `turn` : 같은 대화 안에서 role 별 몇 번째 메시지인지 (1부터)
  - `data/words.pkl` : 단어 1개 = 1행. `utt_id, word, word_idx, word_lower, role, source`
  - `data/utterances.csv` : 확인용
- 실행: `python 01_preprocess.py`

### `02_compute_info.py`
- 입력: 01 결과. 빈도와 K-means 모두 **데이터 전체(질문자 + 증인) 단어**로 추정합니다.
- Frequency: `word_lower` 의 상대 빈도로 `-log2 P`.
- K-means (backbone 별):
  1. 발화의 단어 리스트를 `is_split_into_words=True` 로 토크나이즈해 backbone 에 통과 (최대 512 토큰, 넘치는 단어는 NaN)
  2. 단어 임베딩 = 그 단어에 속한 subword 벡터의 평균 (마지막 층) → `data/cache/emb_<backbone>.npy` (float16)
  3. L2 정규화 후 `MiniBatchKMeans(n_clusters=K, batch_size=8192, n_init=3, random_state=42)`
     → `data/cache/labels_<backbone>_K<k>.npy`
  4. 클러스터 상대 빈도로 `-log2 P(cluster)`
- 출력
  - `data/info_word.pkl` : words 테이블 + `freq`, `kmeans_<backbone>_K<k>`, `kmeans_<backbone>_K<k>_cluster`
  - `data/info_utterance.pkl` : utterances 테이블 + 각 정보량의 발화별 평균(`_mean`) / 합(`_sum`)
- 실행
  ```
  python 02_compute_info.py                              # 기본: BERT RoBERTa, K = 100 1000 8000
  python 02_compute_info.py --backbones BERT --k 500
  python 02_compute_info.py --backbones BERT RoBERTa ModernBERT   # ModernBERT 는 transformers >= 4.48
  ```
- 캐시가 있으면 임베딩 / K-means 는 건너뜁니다. **원본 데이터나 전처리를 바꿨으면 `data/cache/` 를 지우고** 다시 실행하세요.
- 소요 시간 (이 Mac, CPU 기준): 임베딩 backbone 당 약 3분, K-means K=100 수십 초, K=1000 약 3분, K=8000 약 15~25분.
  두 backbone 전체로 약 45분. GPU 가 있으면 임베딩은 훨씬 빠릅니다.

### `03_analyze.py`
- 입력: `data/info_utterance.pkl` 중 **증인 발화만** (`source` = `human` 또는 AI). 질문자 발화는 비교에 넣지 않습니다.
- 인간 증인 분포 vs AI 별 분포의 거리 (이전 코드 `calculate_metrics` 와 동일한 방식)
  - 두 집단을 합친 min~max 를 `--bins`(기본 30) 등분한 히스토그램 + `1e-10` 스무딩
  - `KL` = `scipy.stats.entropy(human, ai)` (nat), `JSD` = `scipy.spatial.distance.jensenshannon`, `EMD` = `wasserstein_distance`
- 승률(`win_rates()`)과 거리의 Spearman / Pearson 상관 (관측 단위 = AI 모델, n = 6)
- 출력 (`results/`, `<stat>` 은 `mean` 또는 `sum`)
  | 파일 | 내용 |
  |---|---|
  | `describe_<stat>.csv` | 출처별 발화 수, 정보량 평균 / 표준편차 |
  | `summary_<stat>.csv` | AI 모델 × `<방법>_<지표>` (이전 `summary_statistics_turing_test.csv` 와 같은 형태) |
  | `correlation_<stat>.csv` | 방법 × 지표별 승률 상관 |
  | `distributions_<stat>.png` | 방법(행) × AI(열) KDE, 파랑 = 인간 / 주황 = AI, 제목에 KL |
  | `winrate_lines_<지표>_<stat>.png` | x = 승률, y = 거리, backbone 별 패널, 선 = Frequency / K=100 / 1000 / 8000 |
  | `winrate_bars_<지표>_<stat>.png` | 같은 내용을 막대로 |
  | `all_metrics_grid_<stat>.png` | KL / JSD / EMD × backbone 한 장 |
- 실행
  ```
  python 03_analyze.py                # 발화별 평균(_mean) 기준
  python 03_analyze.py --stat sum     # 발화별 합(_sum) 기준
  python 03_analyze.py --bins 50
  ```
  터미널에도 [1] 출처별 평균, [2] KL / JSD / EMD 표, [3] 상관 표가 출력됩니다.

### `04_ib_trajectory.py`
- 옛 코드 `utils_info.py` 의 `run_ib_experiment` / `plot_ib_trajectory` 에 대응하는 **IB 궤적** 그림.
  턴 n 이 진행될수록 x = 문맥 유지, y = 인간과의 구별 가능성이 어떻게 움직이는지 AI 모델별로 그립니다.
- 옛 코드는 MLM / VQ 의 토큰 엔트로피 합으로 근사했지만, 여기서는 단어를 **이산 기호**(K-means 클러스터 ID, 또는 `freq` = 단어 자체)로
  바꾼 뒤 Shannon 상호정보량(bit)을 직접 계산합니다.
  - `X` = I(S_T1 ; S_Wn) : 같은 대화의 1턴 단어(질문자 + 증인, `--t1 witness` 로 증인만) 기호와 n턴 증인 단어 기호의 MI.
    대화마다 (1턴 단어, n턴 단어) 쌍을 모두 만들고 대화별 가중치를 같게 둡니다 → "context retention"
  - `Y_Actual` = I(S_Wn ; Actual) : n턴 증인 단어 기호와 {인간 증인, 이 AI} 라벨의 MI → "discriminability (actual)"
  - `Y_Judge` = I(S_Wn ; Vote) : 이 증인의 n턴 단어 기호와 판정자 판정 {human, ai} 의 MI → "discriminability (judge)".
    판정은 원본 csv 의 `is_human == is_correct` (판정자가 '인간'이라고 한 대화).
  - plug-in MI 는 표본이 작을수록 과대평가되므로 라벨(발화 단위) / 대화 짝을 섞은 기준선 평균을 빼서 보정합니다 (`--n-shuffle`, 기본 20).
    csv 에 보정 전(`*_raw`) / 기준선(`*_null`) / 보정 후 값을 모두 저장합니다.
- 기본 방법은 K ≤ 1000 인 K-means 전부 (`kmeans_BERT_K100`, `kmeans_BERT_K1000`, `kmeans_RoBERTa_K100`, `kmeans_RoBERTa_K1000`).
  `freq`, `kmeans_*_K8000` 은 기호 수가 많아 작은 표본(뒤쪽 턴)에서 매우 불안정하므로 기본에서 뺐습니다. `--methods` 로 지정 가능.
- 출력 (`results/`)
  | 파일 | 내용 |
  |---|---|
  | `ib_trajectory.csv` | method × source × turn 의 X / Y_Actual / Y_Judge, 표본 수(`n_utt`, `n_words`, `n_dlg_pairs`) |
  | `ib_trajectory_<method>_<Y>.png` | 옛 `IB_Trajectory_*.png` 형식: 턴 2→6 경로, 화살표 = 턴 진행, 숫자 = 턴 |
  | `ib_trajectory_grid.png` | 방법(행) × (Y_Actual, Y_Judge)(열) 한 장 |
- 실행
  ```
  python 04_ib_trajectory.py                                   # 기본
  python 04_ib_trajectory.py --methods kmeans_BERT_K100 freq    # 방법 지정
  python 04_ib_trajectory.py --t1 witness --n-shuffle 50
  ```
- 해석 주의: 뒤쪽 턴일수록 발화 수가 급격히 줄어(예: gpt-4o_minimal 6턴 9개 발화) 값이 크게 흔들립니다. `n_utt` 를 같이 보세요.
  `Y_Judge` 는 대체로 0 근처로, 단어 클러스터 분포만으로는 판정자의 판단을 거의 설명하지 못한다는 뜻입니다.

### `run_pipeline.ipynb`
위 네 스크립트를 `%run` 으로 순서대로 실행하고, 결과 그림과 표를 노트북 안에서 바로 봅니다.
환경 확인 셀이 먼저 있으므로 새 환경에서 처음 돌릴 때 이 노트북부터 열면 됩니다.

## 환경 세팅

```
conda create -n caqe python=3.11 -y
conda activate caqe
pip install -r requirements.txt
python -m ipykernel install --user --name caqe     # 노트북 커널 등록 (선택)
```

- GPU 는 필수가 아닙니다 (`cuda` 가 있으면 자동 사용, 없으면 CPU).
- 테스트한 버전: Python 3.11.15, torch 2.11.0, transformers 5.7.0, scikit-learn 1.9.1,
  numpy 2.4.4, pandas 3.0.2, scipy 1.17.1, matplotlib 3.10.9, seaborn 0.13.2
  (이 Mac 의 conda env `ib_nb`).

## 실행 순서

```
cd tt_freq_kmeans
python 01_preprocess.py
python 02_compute_info.py          # 오래 걸림, 캐시 생성
python 03_analyze.py
python 04_ib_trajectory.py
```
또는 `run_pipeline.ipynb` 를 열어 셀을 위에서 아래로 실행.

## 데이터 요약 (현재 원본 기준)

- 원본 행 수 2,282 (게임당 증인 1명씩) → 발화 18,069 (질문자 9,267 + 증인 8,802), 단어 133,976
- 증인 발화: human 3,889 / gpt-4.5_quinn 1,483 / llama-405b_quinn 1,339 / eliza 623 / gpt-4.5_minimal 556 / llama-405b_minimal 495 / gpt-4o_minimal 417
- 승률: gpt-4.5_quinn 0.73, llama-405b_quinn 0.56, llama-405b_minimal 0.39, gpt-4.5_minimal 0.36, eliza 0.24, gpt-4o_minimal 0.21

## 주의사항

- 비교의 "인간"은 **인간 증인 발화**입니다. 이전 코드(code_old)는 질문자 발화까지 `human` 으로 묶었기 때문에 수치가 다릅니다.
- KL 은 scipy 기본값이라 nat 단위입니다 (bit 로 바꾸려면 `/ ln 2`). 순위는 바뀌지 않습니다.
- 히스토그램 bin 경계는 (인간, AI) 쌍마다 그 쌍의 범위로 잡습니다 (이전 코드와 동일). AI 간 KL 절대값 비교는 참고용입니다.
- 상관은 AI 모델 6개로 계산하므로 p 값은 참고 수준입니다.
- K=8000 은 데이터(단어 134k)에 비해 커서 일부 클러스터가 비어 있습니다 (BERT 7,692 / RoBERTa 7,739 개 사용).
