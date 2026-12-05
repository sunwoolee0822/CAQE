"""
    ctx_records : 문맥 창(ctx) 추출용 jsonl 을 만든다. G+OS 표본 50만 문장에는 원본의 앞뒤 문장을, Natural Stories 에는 같은 스토리의 앞뒤 문장을 붙인다.
    실행 : python ctx_records.py        (G+OS 와 Natural Stories 전부)
           python ctx_records.py ns     (Natural Stories 만)
    입력 : data/jsonl/{gutenberg,opensubtitles}.jsonl, data/hidden/<ds>/bert_mlm_l2r/records.jsonl (표본 대조용), data/jsonl/naturalstories.jsonl
    출력 : data/jsonl/gutenberg_ctx.jsonl, opensubtitles_ctx.jsonl, naturalstories_ctx.jsonl
"""

import json
import random
import sys
import time

import common as cm

CTX_WORDS = 450  # 한쪽당 최소 공백 단어 수. 512 창에서 한쪽이 비면 다른 쪽이 최대 ~510 토큰(≈400 단어)까지 쓰므로 그보다 넉넉히

for ds, n in ({} if "ns" in sys.argv[1:] else cm.CONFIG["n_sample"]).items():
    t0 = time.time()
    src = cm.ROOT / "data" / "jsonl" / f"{ds}.jsonl"
    texts = [json.loads(line)["text"] for line in open(src, encoding="utf-8")]
    idx = list(range(len(texts)))
    random.Random(cm.CONFIG["sample_seed"]).shuffle(idx)
    idx = idx[:n]
    ref = [json.loads(line)["text"] for line in open(cm.ROOT / "data" / "hidden" / ds / "bert_mlm_l2r" / "records.jsonl", encoding="utf-8")]
    assert len(ref) == n and all(texts[i] == t for i, t in zip(idx, ref)), f"{ds}: 표본 복원 실패"
    out = cm.ROOT / "data" / "jsonl" / f"{ds}_ctx.jsonl"
    n_left = n_right = 0
    with open(out, "w", encoding="utf-8") as f:
        for i in idx:
            left, w, k = [], 0, i - 1
            while k >= 0 and w < CTX_WORDS:
                left.append(texts[k])
                w += len(texts[k].split())
                k -= 1
            right, w, k = [], 0, i + 1
            while k < len(texts) and w < CTX_WORDS:
                right.append(texts[k])
                w += len(texts[k].split())
                k += 1
            n_left += len(left)
            n_right += len(right)
            f.write(json.dumps({"text": texts[i], "ctx_left": " ".join(reversed(left)), "ctx_right": " ".join(right), "line": i}, ensure_ascii=False) + "\n")
    print(f"{ds}: 원본 {len(texts):,} 줄 -> 표본 {n:,} (복원 일치)  문맥 문장 수 평균 앞 {n_left / n:.1f} / 뒤 {n_right / n:.1f}  -> {out}  [{time.time() - t0:.0f}s]", flush=True)

# Natural Stories: 485 문장 전부, 줄 순서 그대로 (sample_id = 줄 번호가 문장 단위 캐시·words.csv 와 같아야 한다).
# 문맥은 같은 스토리(item) 안의 앞뒤 문장만. 원래 필드(item, words)는 그대로 둔다.
src = cm.ROOT / "data" / "jsonl" / "naturalstories.jsonl"
recs = [json.loads(line) for line in open(src, encoding="utf-8")]
out = cm.ROOT / "data" / "jsonl" / "naturalstories_ctx.jsonl"
n_left = n_right = 0
with open(out, "w", encoding="utf-8") as f:
    for i, rec in enumerate(recs):
        left, w, k = [], 0, i - 1
        while k >= 0 and recs[k]["item"] == rec["item"] and w < CTX_WORDS:
            left.append(recs[k]["text"])
            w += len(recs[k]["text"].split())
            k -= 1
        right, w, k = [], 0, i + 1
        while k < len(recs) and recs[k]["item"] == rec["item"] and w < CTX_WORDS:
            right.append(recs[k]["text"])
            w += len(recs[k]["text"].split())
            k += 1
        n_left += len(left)
        n_right += len(right)
        f.write(json.dumps({**rec, "ctx_left": " ".join(reversed(left)), "ctx_right": " ".join(right), "line": i}, ensure_ascii=False) + "\n")
print(f"naturalstories: {len(recs)} 문장 (스토리 {len({r['item'] for r in recs})}개)  문맥 문장 수 평균 앞 {n_left / len(recs):.1f} / 뒤 {n_right / len(recs):.1f}  -> {out}")
