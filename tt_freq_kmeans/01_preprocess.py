"""
01. 원본 정제: tt_transcripts.csv -> 발화 단위 / 단어 단위 테이블

입력 : data/raw/tt_transcripts.csv  (게임당 2행: 인간 증인 1 + AI 증인 1, 같은 질문자)
출력 : data/utterances.pkl, data/words.pkl  (+ 확인용 csv)

발화 테이블 컬럼
- utt_id, game_id, conversation_label, witness(소문자)
- role   : 'interrogator'(I:) / 'witness'(W:)
- source : 증인 발화면 'human' 또는 AI 이름, 질문자 발화면 'interrogator'
- turn   : 해당 대화에서 몇 번째 메시지인지 (role 별 1부터)
- text, n_words
"""
import os
import re

import pandas as pd

from common import RAW_CSV, DATA_DIR, UTT_FP, WORD_FP, tokenize_words

LINE_RE = re.compile(r"^([IW]):\s*", flags=re.IGNORECASE)


def parse_transcript(transcript):
    """'I: ...' / 'W: ...' 줄을 (role, text) 리스트로. 접두어 없는 줄은 앞 메시지에 이어붙임."""
    msgs = []
    for line in str(transcript).split("\n"):
        line = line.strip()
        if not line or line == "NA: NA":
            continue
        m = LINE_RE.match(line)
        if m:
            role = "interrogator" if m.group(1).upper() == "I" else "witness"
            msgs.append([role, LINE_RE.sub("", line)])
        elif msgs:
            msgs[-1][1] += " " + line
    return msgs


def main():
    games = pd.read_csv(RAW_CSV)

    rows = []
    for _, g in games.iterrows():
        witness = str(g["witness"]).lower()
        turn = {"interrogator": 0, "witness": 0}
        for role, text in parse_transcript(g["transcript"]):
            turn[role] += 1
            rows.append({
                "game_id": g["game_id"],
                "conversation_label": g["conversation_label"],
                "witness": witness,
                "role": role,
                "source": witness if role == "witness" else "interrogator",
                "turn": turn[role],
                "text": text,
            })

    utt = pd.DataFrame(rows)
    utt["words"] = utt["text"].apply(tokenize_words)
    utt["n_words"] = utt["words"].str.len()
    utt = utt[utt["n_words"] > 0].reset_index(drop=True)
    utt.insert(0, "utt_id", range(len(utt)))

    # 단어 단위 (단어 순서 = utterance 안의 위치)
    words = utt[["utt_id", "words"]].explode("words").rename(columns={"words": "word"})
    words["word_idx"] = words.groupby("utt_id").cumcount()
    words["word_lower"] = words["word"].str.lower()
    words = words.merge(utt[["utt_id", "role", "source"]], on="utt_id").reset_index(drop=True)

    os.makedirs(DATA_DIR, exist_ok=True)
    utt.to_pickle(UTT_FP)
    words.to_pickle(WORD_FP)
    utt.drop(columns="words").to_csv(os.path.join(DATA_DIR, "utterances.csv"), index=False)

    print(f"Games: {len(games)} | Utterances: {len(utt)} | Words: {len(words)}")
    print(utt.groupby(["role", "source"]).size().to_string())


if __name__ == "__main__":
    main()
