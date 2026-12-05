"""
    words: Natural Stories 단어 표(단어 1행)와 예측 자리 표(조각 1행)를 만든다. 다른 playground 스크립트는 전부 이 두 표를 읽는다.
    실행 : python words.py [bb=bert]
    입력 : data/jsonl/naturalstories.jsonl, data/raw/natural_stories/naturalstories_RTS/processed_RTs.tsv
    출력 : outputs/<bb>/words.csv, pieces.csv
"""

import pandas as pd

import common as cm
from data.hidden_utils import char_to_word, load_tokenizer  # noqa: E402
from data.rt import JSONL_PATH, load_records, load_rt, word_table  # noqa: E402

WORDS_PATH = cm.OUT_DIR / "words.csv"
PIECES_PATH = cm.OUT_DIR / "pieces.csv"
FUNC_POS = {"CC", "PRP", "PRP$", "WP", "WP$"}

HF_ID = cm.CONFIG["backbones"][cm.HF_BACKBONE]["hf_id"]
MAX_LENGTH = {**cm.CONFIG["hidden"], **cm.CONFIG["backbones"][cm.HF_BACKBONE].get("hidden", {})}["max_length"]


def tokenizer():
    return load_tokenizer(HF_ID)  # 추출기(data.hidden.make_hidden)와 같은 토크나이저 설정


def encode(tok, texts):
    """추출기(data.hidden.collate_*)와 같은 설정으로 토큰화. 문장 하나(str) 또는 여러 개(list, padding). offsets·special mask 포함."""
    return tok(texts, max_length=MAX_LENGTH, truncation=True, padding=True, return_special_tokens_mask=True, return_offsets_mapping=True)


def word_spans(text, offsets, special):
    """공백 단어 -> (lo, hi, pred). lo·hi = core span 양끝 토큰 위치, pred = 그 안의 예측 자리(알파벳·숫자 토큰) 위치 목록(오름차순).

    단어마다 예측 자리가 하나 이상 있어야 한다 (구두점만인 단어가 있으면 assert; Natural Stories엔 없다).
    """
    c2w = char_to_word(text)
    pred = {}
    for p, ((s, e), sp) in enumerate(zip(offsets, special)):
        if sp or e <= s:
            continue
        while s < e and c2w[s] == -1:
            s += 1
        if s >= e:  # 공백뿐인 토큰
            continue
        w = c2w[s]
        assert w >= 0 and c2w[e - 1] == w, f"토큰이 단어 경계를 넘음: {text[s:e]!r}"
        if any(ch.isalnum() for ch in text[s:e]):
            pred.setdefault(w, []).append(p)
    n_words = len(text.split(" "))
    assert set(pred) == set(range(n_words)), f"예측 자리 없는 단어: {sorted(set(range(n_words)) - set(pred))}  ({text!r})"
    return {w: (ps[0], ps[-1], ps) for w, ps in pred.items()}


def build():
    tok = tokenizer()
    records = load_records(JSONL_PATH)  # sample_id = 줄 순서 (hidden 캐시 records.jsonl과 같은 체계)

    span_rows, piece_rows = [], []
    for rec in records:
        enc = encode(tok, rec["text"])
        assert len(enc["input_ids"]) < MAX_LENGTH, f"sample {rec['sample_id']} 잘림 (max_length {MAX_LENGTH})"
        for w, (lo, hi, ps) in word_spans(rec["text"], enc["offset_mapping"], enc["special_tokens_mask"]).items():
            span_rows.append((rec["sample_id"], w, lo, hi, hi - lo + 1, len(ps)))
            for j, p in enumerate(ps, 1):
                tid = enc["input_ids"][p]
                piece_rows.append((rec["sample_id"], w, j, p, tid, tok.convert_ids_to_tokens(tid)))
    spans = pd.DataFrame(span_rows, columns=["sample_id", "word_idx", "lo", "hi", "n_span", "n_pred"])
    pieces = pd.DataFrame(piece_rows, columns=["sample_id", "word_idx", "j", "token_pos", "token_id", "token"])

    words = word_table(records).merge(spans, on=["sample_id", "word_idx"], how="left", validate="one_to_one")
    assert words["n_pred"].notna().all(), "span 없는 단어"
    words = words.merge(load_rt().reset_index(), on=["item", "zone"], how="left", suffixes=("", "_rt"), validate="one_to_one")
    assert words["rt_mean"].notna().all(), "RT 없는 단어"
    assert (words["word"] == words["word_rt"]).all(), "표면형 != RT 파일 단어"
    words = words.drop(columns="word_rt")

    words["length"] = words["word"].str.strip(cm._PUNCT).str.len().clip(lower=1)
    words["func"] = words["pos"].isin(FUNC_POS).astype(int)
    words["punct"] = words["punct"].astype(int)
    words["sos"] = (words["word_idx"] == 0).astype(int)
    words["eos"] = (words["word_idx"] == words.groupby("sample_id")["word_idx"].transform("max")).astype(int)
    words["sent_pos"] = words["word_idx"]
    words["story_pos"] = words["zone"] / words.groupby("item")["zone"].transform("max")
    cols = ["sample_id", "word_idx", "item", "zone", "word", "pos", "punct", "func", "sos", "eos", "sent_pos", "story_pos", "length",
            "lo", "hi", "n_span", "n_pred", "n_subj", "rt_mean", "rt_sd", "rt_gmean", "rt_gsd"]
    return words[cols].sort_values(["sample_id", "word_idx"]).reset_index(drop=True), pieces


def load_words():
    """outputs/words.csv. 'null', 'nan' 같은 단어가 NaN이 되지 않게 빈 칸만 결측으로 읽는다."""
    return pd.read_csv(WORDS_PATH, keep_default_na=False, na_values=[""])


def load_pieces():
    return pd.read_csv(PIECES_PATH, keep_default_na=False, na_values=[""])


if __name__ == "__main__":
    words, pieces = build()
    cm.OUT_DIR.mkdir(exist_ok=True)
    words.to_csv(WORDS_PATH, index=False)
    pieces.to_csv(PIECES_PATH, index=False)

    tails = pieces[pieces["j"] > 1]
    n_punct_in = int((words["n_span"] - words["n_pred"]).sum())
    print(f"words  -> {WORDS_PATH}  단어 {len(words):,} (NS zone 전부)   예측 자리 있는 단어 {int((words['n_pred'] > 0).sum()):,} (같아야 함)")
    print(f"pieces -> {PIECES_PATH}  예측 자리 {len(pieces):,} = 머리 j=1 {int((pieces['j'] == 1).sum()):,} + 꼬리 j≥2 {len(tails):,}")
    print(f"m(예측 자리 수) 분포: {words['n_pred'].value_counts().sort_index().to_dict()}")
    print(f"span 안 구두점 토큰 (보임, 예측 안 함): {n_punct_in:,}개 / 단어 {int((words['n_span'] > words['n_pred']).sum()):,}개")
    print(f"공변량 비율: punct {words['punct'].mean():.3f}  func {words['func'].mean():.3f}  sos {words['sos'].mean():.3f}  eos {words['eos'].mean():.3f}"
          f"   RT 참가자 수 중앙값 {words['n_subj'].median():.0f}")
    for _, r in words[words["n_span"] > words["n_pred"]].drop_duplicates("word").head(4).iterrows():
        pcs = pieces[(pieces["sample_id"] == r["sample_id"]) & (pieces["word_idx"] == r["word_idx"])]
        print(f"  예: {r['word']!r}  span {r['lo']}..{r['hi']}  예측 자리 {pcs['token'].tolist()}")
