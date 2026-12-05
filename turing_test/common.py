"""
    common : turing_test 공용 설정. playground/common.py 를 불러 쓰고, 그 위에 문맥 창(ctx=) 인자·경로·토크나이저·표 읽기·승률 계산을 둔다.
    입력 : configs.yaml, 실행 인자 bb=<backbone> (기본 bert), ctx=256|512 (없으면 발화 하나만 넣는다)
"""

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

TT_DIR = Path(__file__).resolve().parent
ROOT = TT_DIR.parent
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("pg_common", ROOT / "playground" / "common.py")
cm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cm)  # bb= 인자는 여기서 읽힌다
pal = cm.PAL  # 프로젝트 공용 색 (CoinCo 그림과 같은 색을 쓴다)

from data.hidden_utils import load_tokenizer  # noqa: E402


HF_ID = cm.CONFIG["backbones"][cm.HF_BACKBONE]["hf_id"]
HIDDEN_CFG = {**cm.CONFIG["hidden"], **cm.CONFIG["backbones"][cm.HF_BACKBONE].get("hidden", {})}
MAX_LENGTH = HIDDEN_CFG["max_length"]

CTX = next((int(a[4:]) for a in sys.argv[1:] if a.startswith("ctx=")), None)
assert CTX in (None, 256, 512), f"ctx={CTX}: 256 또는 512 (data.hidden.FAMILIES 에 있는 문맥 창)"
SEED = next((int(a[5:]) for a in sys.argv[1:] if a.startswith("seed=")), None)  # seed=N: K-means 시드 N 의 센트로이드 (playground cluster{..}_sN/). 없으면 기본 시드 42
STAG = "" if SEED is None else f"_s{SEED}"
CTAG = "" if CTX is None else f"_ctx{CTX}"
TAG = CTAG + STAG  # 결과 파일 이름 뒤에 붙는다
FAMILY = ("ntp" if cm.IS_NTP else "mlm_l2r") if CTX is None else (f"ntp_ctx{CTX}" if cm.IS_NTP else f"mlm_l2r_ctx{CTX}")

RAW_CSV = TT_DIR / "data" / "raw" / "tt_transcripts.csv"
OUT_DIR = TT_DIR / "outputs" / cm.HF_BACKBONE
OUT_DIR.mkdir(parents=True, exist_ok=True)
JSONL_PATH = OUT_DIR / "utterances.jsonl"  # 01: 예측 자리가 하나 이상 있는 발화 (+ ctx_left). 줄 순서 = sample_id
WORDS_PATH = OUT_DIR / "words.csv"  # 01: 단어 1행
PIECES_PATH = OUT_DIR / "pieces.csv"  # 01: 예측 자리 1행 (문맥 없는 토큰화 기준, 확인용)
HID_DIR = TT_DIR / "data" / "hidden" / cm.cache_name(CTX)  # 02: h_mask 캐시 (playground 와 같은 이름 규칙)
WORD_SCORES_PATH = OUT_DIR / f"word_scores{TAG}.csv"  # 02: 단어 1행 + S 열
BASE_WORD_SCORES_PATH = OUT_DIR / f"word_scores{CTAG}.csv"  # 기본 시드의 표 (seed=N 은 S_freq, S_llm 을 여기서 가져온다: 시드와 무관한 열)
UTT_SCORES_PATH = OUT_DIR / f"utt_scores{TAG}.csv"  # 02: 발화 1행 + S 합·평균

KEY = ["sample_id", "word_idx"]


def tokenizer():
    return load_tokenizer(HF_ID)  # 추출기(data.hidden.make_hidden)와 같은 토크나이저 설정


def encode(tok, texts, **kw):
    """추출기(data.hidden.collate_l2r / collate_ntp)와 같은 설정으로 토큰화."""
    return tok(texts, max_length=MAX_LENGTH, truncation=True, padding=True, return_special_tokens_mask=True, return_offsets_mapping=True, **kw)


def load_records():
    """utterances.jsonl. 줄 순서가 sample_id (data.hidden_utils.load_records(n_sample=None) 과 같은 규칙)."""
    assert JSONL_PATH.exists(), f"{JSONL_PATH} 없음: 먼저 python 01_preprocess.py bb={cm.HF_BACKBONE}"
    records = [json.loads(l) for l in JSONL_PATH.open(encoding="utf-8")]
    for i, rec in enumerate(records):
        assert rec["sample_id"] == i
    return records


def load_words():
    """words.csv, (sample_id, word_idx) 순서. 'null', 'nan' 같은 단어가 NaN 이 되지 않게 빈 칸만 결측으로 읽는다."""
    assert WORDS_PATH.exists(), f"{WORDS_PATH} 없음: 먼저 python 01_preprocess.py bb={cm.HF_BACKBONE}"
    return pd.read_csv(WORDS_PATH, keep_default_na=False, na_values=[""])


def win_rates():
    """AI 승률 = 그 AI 증인이 '인간'으로 판정된 게임 비율. is_correct == False 인 AI 행 = 판정자가 AI 를 인간으로 고름."""
    games = pd.read_csv(RAW_CSV)
    ai = games[~games["is_human"]]
    return (~ai["is_correct"]).groupby(ai["witness"].str.lower()).mean().to_dict()


def ai_sources_sorted():
    wr = win_rates()
    return sorted(wr, key=wr.get, reverse=True)
