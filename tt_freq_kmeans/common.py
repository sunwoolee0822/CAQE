"""
공통 설정 + 불러오기 함수
- 다른 스크립트/노트북에서 `from common import *` 로 사용
"""
import os
import re
import pickle

import numpy as np
import pandas as pd

# =============================================================================
# 경로
# =============================================================================
ROOT = os.path.dirname(os.path.abspath(__file__))
RAW_CSV = os.path.join(ROOT, "data", "raw", "tt_transcripts.csv")
DATA_DIR = os.path.join(ROOT, "data")
CACHE_DIR = os.path.join(ROOT, "data", "cache")       # 임베딩 / K-means 라벨 캐시
RESULT_DIR = os.path.join(ROOT, "results")

UTT_FP = os.path.join(DATA_DIR, "utterances.pkl")       # 01 결과: 발화 단위
WORD_FP = os.path.join(DATA_DIR, "words.pkl")           # 01 결과: 단어 단위
INFO_FP = os.path.join(DATA_DIR, "info_utterance.pkl")  # 02 결과: 발화 단위 정보량
WORD_INFO_FP = os.path.join(DATA_DIR, "info_word.pkl")  # 02 결과: 단어 단위 정보량

# =============================================================================
# 실험 설정
# =============================================================================
BACKBONES = {
    "BERT": "bert-base-uncased",
    "RoBERTa": "roberta-base",
    # transformers >= 4.48 필요
    "ModernBERT": "answerdotai/ModernBERT-base",
}
K_LIST = [100, 1000, 8000]   # 8000 = VQ-VAE 코드북 크기와 동일
SEED = 42
N_BINS = 30
SMOOTH = 1e-10               # 히스토그램 스무딩 (기존 코드와 동일)

WORD_RE = re.compile(r"\b\w+\b")


def tokenize_words(text):
    """기존 코드와 같은 단어 분리 규칙"""
    return WORD_RE.findall(str(text))


# =============================================================================
# 불러오기
# =============================================================================
def _load(fp):
    if not os.path.exists(fp):
        raise FileNotFoundError(f"{fp} 없음. 01_preprocess.py / 02_compute_info.py 를 먼저 실행하세요.")
    with open(fp, "rb") as f:
        return pickle.load(f)


def load_utterances():
    return _load(UTT_FP)


def load_words():
    return _load(WORD_FP)


def load_info(witness_only=True):
    """
    발화 단위 정보량 테이블.
    witness_only=True 면 증인(W) 발화만 반환 -> source: 'human' (인간 증인) 또는 AI 이름
    """
    df = _load(INFO_FP)
    if witness_only:
        df = df[df["role"] == "witness"].reset_index(drop=True)
    return df


def load_word_info():
    """단어 단위 정보량 (freq, kmeans_* 와 *_cluster ID)"""
    return _load(WORD_INFO_FP)


def info_columns(df, stat="mean"):
    """정보량 컬럼 목록. 예: freq_mean, kmeans_BERT_K1000_mean"""
    return [c for c in df.columns
            if (c.startswith("freq_") or c.startswith("kmeans_")) and c.endswith(f"_{stat}")]


def win_rates():
    """
    AI 승률 = 해당 AI 증인이 '인간'으로 판정된 게임 비율 (데이터에서 직접 계산)
    is_correct == False 인 AI 행 = 판정자가 AI 를 인간으로 고름
    """
    games = pd.read_csv(RAW_CSV)
    ai = games[~games["is_human"]]
    return (~ai["is_correct"]).groupby(ai["witness"].str.lower()).mean().to_dict()


def ai_sources_sorted():
    wr = win_rates()
    return sorted(wr, key=wr.get, reverse=True)
