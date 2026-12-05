"""
    s_llm : LLM surprisal S_llm(w) = Σ_j −log q_j(t_j). MLM 은 word-l2r 마스킹으로, causal LM 은 다음 토큰 분포에서 읽는다.
    실행 : python s_llm.py [bb=bert]                 (문장 단위: 모델을 직접 돌린다)
           python s_llm.py ctx256|ctx512 [bb=bert]   (문맥 창: 문맥을 붙여 뽑아 둔 NS 히든 캐시에 출력 헤드만 붙인다. S_cluster_ctxN 과 같은 히든)
           python s_llm.py cache [bb=bert]           (검산: 문장 단위 캐시로 같은 계산을 해 s_llm.csv 와 비교만 한다)
    입력 : data/jsonl/naturalstories.jsonl, outputs/<bb>/words.csv, pieces.csv   (ctx / cache 모드: data/hidden/naturalstories/<캐시>/)
    출력 : outputs/<bb>/s_llm.csv   (ctx 모드: s_llm_ctx{N}.csv)
"""

import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM

import common as cm
from data.rt import JSONL_PATH, load_records  # noqa: E402
from words import HF_ID, encode, load_pieces, load_words, tokenizer  # noqa: E402

TOK_BS = 32  # 함께 토큰화·처리하는 문장 수
FWD_BS = 256  # x_j 행 forward 배치
OUT_PATH = cm.OUT_DIR / "s_llm.csv"
OLD_PATH = cm.OUT_DIR / "surprisal" / "surprisal.csv"  # 검산용 옛 S_llm


@torch.no_grad()
def ntp_terms(tok, records, by_sent):
    """causal LM: 문장마다 forward 한 번, 자리 p_j − 1 의 다음 토큰 분포에서 −log q(t_j). 반환은 mlm_terms 와 같다."""
    dtype = torch.bfloat16 if cm.DEVICE == "cuda" else torch.float32  # 추출기와 같은 dtype (GPU). log-softmax 는 double 로
    model = AutoModelForCausalLM.from_pretrained(HF_ID, dtype=dtype).eval().to(cm.DEVICE)
    S = {}  # (sample_id, word_idx) -> [S_1, S_rest]
    n_fwd, t0 = 0, time.time()
    for s in range(0, len(records), TOK_BS):
        batch = records[s : s + TOK_BS]
        enc = encode(tok, [r["text"] for r in batch])
        base, attn = torch.tensor(enc["input_ids"]), torch.tensor(enc["attention_mask"])
        assert (base[:, 0] == tok.bos_token_id).all(), "토크나이저가 BOS 를 붙이지 않음"
        bi, qpos, tgt, key, jj = [], [], [], [], []
        for b, rec in enumerate(batch):
            for w, g in by_sent[rec["sample_id"]].groupby("word_idx", sort=True):
                P, T = g["token_pos"].tolist(), g["token_id"].tolist()
                assert base[b, P].tolist() == T, f"sample {rec['sample_id']} word {w}: 토큰 grid가 pieces.csv와 다름"
                for j in range(len(P)):
                    bi.append(b); qpos.append(P[j] - 1); tgt.append(T[j]); key.append((rec["sample_id"], w)); jj.append(j)
        logits = model(input_ids=base.to(cm.DEVICE), attention_mask=attn.to(cm.DEVICE)).logits  # (B, L, VOCAB)
        lq = logits[torch.tensor(bi, device=cm.DEVICE), torch.tensor(qpos, device=cm.DEVICE)].double().log_softmax(-1)
        surp = (-lq[torch.arange(len(bi), device=cm.DEVICE), torch.tensor(tgt, device=cm.DEVICE)]).cpu().tolist()
        for k, j, v in zip(key, jj, surp):
            acc = S.setdefault(k, [0.0, 0.0])
            acc[0 if j == 0 else 1] += v
        n_fwd += len(bi)
        print(f"  {s + len(batch)}/{len(records)} 문장  예측 자리 {n_fwd:,}  [{time.time() - t0:.0f}s]", flush=True)
    return S, n_fwd


@torch.no_grad()
def mlm_terms(tok, records, by_sent):
    """MLM: 예측 자리마다 x_j 를 forward. 반환 (S, n_fwd): S[(sample_id, word_idx)] = [S_1, S_rest]."""
    model = AutoModelForMaskedLM.from_pretrained(HF_ID).eval().to(cm.DEVICE)  # fp32
    encoder, head = model.base_model, cm.mlm_head(model)
    MASK = tok.mask_token_id

    S = {}  # (sample_id, word_idx) -> [S_1, S_rest]
    n_fwd, t0 = 0, time.time()
    for s in range(0, len(records), TOK_BS):
        batch = records[s : s + TOK_BS]
        enc = encode(tok, [r["text"] for r in batch])
        base, attn = torch.tensor(enc["input_ids"]), torch.tensor(enc["attention_mask"])

        rows, row_attn, qpos, tgt, key, jj = [], [], [], [], [], []
        for b, rec in enumerate(batch):
            for w, g in by_sent[rec["sample_id"]].groupby("word_idx", sort=True):
                P, T = g["token_pos"].tolist(), g["token_id"].tolist()
                assert base[b, P].tolist() == T, f"sample {rec['sample_id']} word {w}: 토큰 grid가 pieces.csv와 다름"
                for j in range(len(P)):
                    ids = base[b].clone()
                    ids[P[j:]] = MASK  # j 이상 예측 자리만 가림
                    rows.append(ids); row_attn.append(attn[b]); qpos.append(P[j]); tgt.append(T[j]); key.append((rec["sample_id"], w)); jj.append(j)
        rows, row_attn, qpos, tgt = torch.stack(rows), torch.stack(row_attn), torch.tensor(qpos), torch.tensor(tgt)
        n_fwd += len(rows)

        for f in range(0, len(rows), FWD_BS):
            e = f + FWD_BS
            h = encoder(input_ids=rows[f:e].to(cm.DEVICE), attention_mask=row_attn[f:e].to(cm.DEVICE)).last_hidden_state
            ar = torch.arange(h.shape[0], device=cm.DEVICE)
            lq = head(h[ar, qpos[f:e].to(cm.DEVICE)]).double().log_softmax(-1)  # (C, VOCAB)
            surp = (-lq[ar, tgt[f:e].to(cm.DEVICE)]).cpu().tolist()
            for k, j, v in zip(key[f:e], jj[f:e], surp):
                acc = S.setdefault(k, [0.0, 0.0])
                acc[0 if j == 0 else 1] += v
        print(f"  {s + len(batch)}/{len(records)} 문장  forward {n_fwd:,}  [{time.time() - t0:.0f}s]", flush=True)
    return S, n_fwd


@torch.no_grad()
def from_cache(ctx):
    """히든 캐시(문맥 창 ctx, None 이면 문장 단위)의 각 예측 자리 히든에 모델의 출력 헤드를 붙여 −log q(t_j) 를 낸다 -> 단어 표.

    캐시의 히든은 MLM 은 word-l2r 로 가린 자리, causal LM 은 자리 p_j − 1 의 마지막 층 히든이라, 헤드만 붙이면 S_llm 의 정의 그대로다.
    """
    hid_dir = cm.ROOT / "data" / "hidden" / "naturalstories" / cm.cache_name(ctx)
    chunks = sorted(hid_dir.glob("chunk_*.pt"))
    assert chunks, f"NS 캐시 없음: {hid_dir}"
    d = {k: torch.cat([torch.load(p, weights_only=True)[k] for p in chunks]) for k in ("hidden", "sample_id", "token_pos", "target_id", "j")}
    order = np.lexsort((d["token_pos"].numpy(), d["sample_id"].numpy()))
    d = {k: v[order] for k, v in d.items()}
    words = load_words()
    row = np.cumsum(d["j"].numpy() == 1) - 1  # 몇 번째 단어 시작인가 = words.csv 행 번호 (s_cluster.py 의 문맥 창 규칙과 같다)
    assert d["j"][0] == 1 and row[-1] + 1 == len(words) and (words["sample_id"].values[row] == d["sample_id"].numpy()).all(), "캐시의 단어 수가 words.csv 와 다름"
    if cm.IS_NTP:
        model = AutoModelForCausalLM.from_pretrained(HF_ID, dtype=torch.bfloat16 if cm.DEVICE == "cuda" else torch.float32).eval().to(cm.DEVICE)
        head = model.get_output_embeddings()
    else:
        model = AutoModelForMaskedLM.from_pretrained(HF_ID).eval().to(cm.DEVICE)  # fp32
        head = cm.mlm_head(model)
    dtype = next(model.parameters()).dtype
    surp = []
    for s in range(0, len(row), 1024):
        lq = head(d["hidden"][s : s + 1024].to(cm.DEVICE, dtype)).double().log_softmax(-1)
        t = d["target_id"][s : s + 1024].to(cm.DEVICE)
        surp.append(-lq[torch.arange(len(t), device=cm.DEVICE), t].cpu())
    surp = torch.cat(surp).numpy()
    col = "S_llm" if ctx is None else f"S_llm_ctx{ctx}"
    df = words[["sample_id", "word_idx"]].copy()
    df["m"] = np.bincount(row, minlength=len(words))  # 이 토큰화(문맥 포함)에서의 예측 자리 수
    df[col] = np.bincount(row, weights=surp, minlength=len(words))
    print(f"{col} <- {hid_dir}  자리 {len(row):,}  단어 {len(df):,}  평균 {df[col].mean():.3f}  중앙값 {df[col].median():.3f}")
    return df, col


def main():
    mode = next((a for a in sys.argv[1:] if a in ("cache", "ctx256", "ctx512")), None)
    if mode is not None:
        df, col = from_cache(None if mode == "cache" else int(mode[3:]))
        ref = pd.read_csv(OUT_PATH, usecols=["sample_id", "word_idx", "S_llm"])
        c = df.merge(ref, on=["sample_id", "word_idx"], suffixes=("", "_ref"), validate="one_to_one")
        other = "S_llm_ref" if mode == "cache" else "S_llm"
        dd = (c[col] - c[other]).abs()
        if mode == "cache":
            print(f"검산 (캐시 히든 + 헤드) vs s_llm.csv: 최대 절대차 {dd.max():.3e}  중앙값 {dd.median():.3e}  상관 {c[col].corr(c[other]):.6f}")
        else:
            out = cm.OUT_DIR / f"s_llm_{mode}.csv"
            df.to_csv(out, index=False)
            print(f"{col} -> {out}   문장 단위 S_llm 과: 상관 {c[col].corr(c[other]):.3f}  평균 차이 {(c[col] - c[other]).mean():+.3f} (음수 = 문맥을 보면 덜 놀란다)")
        return
    tok = tokenizer()
    records = load_records(JSONL_PATH)
    words, pieces = load_words(), load_pieces()
    by_sent = {sid: g.sort_values(["word_idx", "j"]) for sid, g in pieces.groupby("sample_id")}
    S, n_fwd = (ntp_terms if cm.IS_NTP else mlm_terms)(tok, records, by_sent)

    df = words[["sample_id", "word_idx", "n_pred"]].rename(columns={"n_pred": "m"}).copy()
    df["S_1"] = [S[(a, b)][0] for a, b in zip(df["sample_id"], df["word_idx"])]
    df["S_rest"] = [S[(a, b)][1] for a, b in zip(df["sample_id"], df["word_idx"])]
    df["S_llm"] = df["S_1"] + df["S_rest"]
    assert n_fwd == len(pieces) == int(df["m"].sum())
    df.to_csv(OUT_PATH, index=False)

    print(f"\nS_llm -> {OUT_PATH}  단어 {len(df):,}  forward {n_fwd:,}회 (= 예측 자리 수)   "
          f"평균 {df['S_llm'].mean():.3f}  중앙값 {df['S_llm'].median():.3f}  최대 {df['S_llm'].max():.2f}  (S_1 평균 {df['S_1'].mean():.3f} + S_rest {df['S_rest'].mean():.3f})")

    # 길이·S_freq 상관
    m = df.merge(words[["sample_id", "word_idx", "length", "n_span"]], on=["sample_id", "word_idx"])
    line = f"corr(S_llm, length) {m['S_llm'].corr(m['length']):.3f}"
    if (cm.OUT_DIR / "s_freq.csv").exists():
        m = m.merge(pd.read_csv(cm.OUT_DIR / "s_freq.csv"), on=["sample_id", "word_idx"])
        line += f"   corr(S_llm, S_freq) {m['S_llm'].corr(m['S_freq']):.3f}   corr(S_freq, length) {m['S_freq'].corr(m['length']):.3f}"
    print(line)

    # 검산: 옛 S_llm (내부 구두점 없는 단어만)
    if OLD_PATH.exists():
        old = pd.read_csv(OLD_PATH, usecols=["sample_id", "word_idx", "m", "S_llm"]).rename(columns={"m": "m_old", "S_llm": "S_old"})
        c = m.merge(old, on=["sample_id", "word_idx"], validate="one_to_one")
        c = c[c["n_span"] == c["m"]]  # 내부 구두점 없음 -> 옛 마스킹(span 전체) == 지금 마스킹(예측 자리 전체)
        assert (c["m_old"] == c["m"]).all(), "내부 구두점 없는 단어인데 조각 수가 옛 표와 다름"
        c["d"] = (c["S_llm"] - c["S_old"]).abs()
        for name, sub in (("m=1", c[c["m"] == 1]), ("m≥2", c[c["m"] >= 2])):
            print(f"검산 vs {OLD_PATH.name} [{name}, {len(sub):,}단어]: 최대 절대차 {sub['d'].max():.2e}  중앙값 {sub['d'].median():.2e}  (내부 구두점 단어 {int((m['n_span'] != m['m']).sum())}개 제외)")


if __name__ == "__main__":
    main()
