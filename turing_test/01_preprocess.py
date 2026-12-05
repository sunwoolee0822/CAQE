"""
    01_preprocess : 튜링 테스트 전사를 발화 표 / 단어 표 / 예측 자리 표로 정제한다 (playground/words.py 의 TT 판).
    실행 : python 01_preprocess.py [bb=bert]
    입력 : data/raw/tt_transcripts.csv
    출력 : outputs/<bb>/utterances.jsonl, words.csv, pieces.csv
"""

import json
import re

import pandas as pd

import common as tt
from data import hidden_utils as htu  # noqa: E402

cm = tt.cm
TOK_BS = 256
LINE_RE = re.compile(r"^([IW]):\s*", flags=re.IGNORECASE)
META = ["utt_id", "game_id", "conversation_label", "witness", "role", "source", "turn"]


def parse_transcript(transcript):
    """'I: ...' / 'W: ...' 줄을 (role, text) 리스트로. 접두어 없는 줄은 앞 메시지에 이어붙임."""
    msgs = []
    for line in str(transcript).split("\n"):
        line = line.strip()
        if not line or line == "NA: NA":
            continue
        m = LINE_RE.match(line)
        if m:
            msgs.append(["interrogator" if m.group(1).upper() == "I" else "witness", LINE_RE.sub("", line)])
        elif msgs:
            msgs[-1][1] += " " + line
    return msgs


def utterances():
    """원본 -> 메시지 1행 dict 리스트 (대화 순서). text 는 공백 정리, ctx_left 는 같은 대화의 앞 메시지들."""
    rows = []
    for _, g in pd.read_csv(tt.RAW_CSV).iterrows():
        witness = str(g["witness"]).lower()
        turn, prev = {"interrogator": 0, "witness": 0}, []
        for role, text in parse_transcript(g["transcript"]):
            text = " ".join(text.split())
            turn[role] += 1
            rows.append({"utt_id": len(rows), "game_id": int(g["game_id"]), "conversation_label": str(g["conversation_label"]), "witness": witness,
                         "role": role, "source": witness if role == "witness" else "interrogator", "turn": turn[role], "text": text, "ctx_left": " ".join(prev)})
            if text:
                prev.append(text)
    return rows


def build():
    utts = utterances()
    tok = tt.tokenizer()
    unk = tok.unk_token_id

    records, word_rows, piece_rows = [], [], []
    for s in range(0, len(utts), TOK_BS):
        batch = utts[s : s + TOK_BS]
        texts = [u["text"] for u in batch]
        enc = tt.encode(tok, texts, return_tensors="pt")
        content = htu.make_content_mask(enc["attention_mask"], enc["special_tokens_mask"])
        pieces = htu.pred_pieces(texts, enc["offset_mapping"], content)  # 추출기(collate_l2r / collate_ntp)와 같은 호출
        n_tok = enc["attention_mask"].sum(1).tolist()
        for i, (u, words) in enumerate(zip(batch, pieces)):
            if not words:  # 예측 자리 없는 발화
                continue
            sid = len(records)
            records.append({"sample_id": sid, "text": u["text"], "ctx_left": u["ctx_left"], **{k: u[k] for k in META}, "truncated": int(n_tok[i] >= tt.MAX_LENGTH)})
            c2w, surfaces = htu.char_to_word(u["text"]), u["text"].split(" ")
            for P in words:
                c = int(enc["offset_mapping"][i, P[0], 0])
                while c2w[c] == -1:  # 토크나이저가 앞 공백을 offset 에 넣는 경우 (pred_pieces 와 같은 처리)
                    c += 1
                w = c2w[c]
                ids = [int(enc["input_ids"][i, p]) for p in P]
                word_rows.append((sid, w, surfaces[w], len(P), sum(t == unk for t in ids)))
                for j, (p, t) in enumerate(zip(P, ids), 1):
                    piece_rows.append((sid, w, j, p, t, tok.convert_ids_to_tokens(t)))

    words = pd.DataFrame(word_rows, columns=["sample_id", "word_idx", "word", "n_pred", "n_unk"])
    pieces = pd.DataFrame(piece_rows, columns=["sample_id", "word_idx", "j", "token_pos", "token_id", "token"])
    words["length"] = words["word"].str.strip(cm._PUNCT).str.len().clip(lower=1)  # playground/words.py 와 같은 정의
    meta = pd.DataFrame(records)[["sample_id"] + [k for k in META if k != "conversation_label"]]
    words = words.merge(meta, on="sample_id", validate="many_to_one")
    words = words[["sample_id", "word_idx", "word", "length", "n_pred", "n_unk", "utt_id", "game_id", "witness", "role", "source", "turn"]]
    assert not words.duplicated(tt.KEY).any()
    assert words.equals(words.sort_values(tt.KEY).reset_index(drop=True)), "words 가 (sample_id, word_idx) 순서가 아님"
    assert pieces.equals(pieces.sort_values(["sample_id", "token_pos"]).reset_index(drop=True)), "pieces 가 (sample_id, token_pos) 순서가 아님"
    return utts, records, words, pieces


if __name__ == "__main__":
    utts, records, words, pieces = build()
    with tt.JSONL_PATH.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    words.to_csv(tt.WORDS_PATH, index=False)
    pieces.to_csv(tt.PIECES_PATH, index=False)

    ctx_words = pd.Series([len(r["ctx_left"].split()) for r in records])
    print(f"backbone {cm.HF_BACKBONE} ({tt.HF_ID})  max_length {tt.MAX_LENGTH}")
    print(f"utterances -> {tt.JSONL_PATH}  발화 {len(records):,} / 메시지 {len(utts):,}  (예측 자리 없는 메시지 {len(utts) - len(records):,}개 제외, 잘린 발화 {sum(r['truncated'] for r in records)})")
    print(f"words  -> {tt.WORDS_PATH}  단어 {len(words):,}")
    print(f"pieces -> {tt.PIECES_PATH}  예측 자리 {len(pieces):,} = j=1 {int((pieces['j'] == 1).sum()):,} + j≥2 {int((pieces['j'] > 1).sum()):,}")
    print(f"m(예측 자리 수) 분포: {words['n_pred'].value_counts().sort_index().head(8).to_dict()}")
    print(f"[UNK] 조각이 있는 단어: {int((words['n_unk'] > 0).sum()):,}   예: {words.loc[words['n_unk'] > 0, 'word'].str[:20].head(8).tolist()}")
    print(f"앞 대화(ctx_left) 공백 단어 수: 중앙값 {ctx_words.median():.0f}  90% {ctx_words.quantile(0.9):.0f}  최대 {ctx_words.max()}  (문맥 없는 첫 메시지 {int((ctx_words == 0).sum()):,}개)")
    g = words.groupby(["role", "source"]).agg(utterances=("sample_id", "nunique"), words=("word", "size"), m1_words=("n_pred", lambda s: int((s == 1).sum())))
    print(g.to_string())
