"""
    02_compute : TT 단어의 S_freq / S_llm / S_cluster 를 playground 와 같은 정의로 계산해 발화 단위로 모은다. TT 로는 아무것도 학습하거나 세지 않는다.
    실행 : python 02_compute.py [bb=bert] [ctx=256|512] [only=cluster|freq,llm] [k=1000,8000]
    입력 : outputs/<bb>/utterances.jsonl, words.csv, pieces.csv, playground/outputs/<bb>/s_freq_counts.pt, cluster/, cluster_m1/ (ctx=N 이면 cluster_ctxN/)
    출력 : outputs/<bb>/word_scores{_ctxN}.csv, utt_scores{_ctxN}.csv, data/hidden/<캐시>/ (h_mask 캐시)
"""

import math
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM

import common as tt
from data.hidden import FAMILIES, make_hidden  # noqa: E402

cm = tt.cm
STEPS = ["freq", "llm", "cluster"]
ONLY = next((a[5:].split(",") for a in sys.argv[1:] if a.startswith("only=")), STEPS)
assert set(ONLY) <= set(STEPS), f"only={ONLY}: {STEPS} 중에서"
K_GRID = [500, 1000, 2000, 4000, 8000, 16000]
K_GRID = next(([int(x) for x in a[2:].split(",")] for a in sys.argv[1:] if a.startswith("k=")), K_GRID)
ALPHA = cm.ALPHA  # S_cluster, S_freq 주 열의 α (playground/common.py; s_cluster.py, s_freq.py 와 같은 값)
ALPHA_GRID = [0.01, 0.1, 1.0]
FREQ_ALPHAS = [a for a in ALPHA_GRID if a != ALPHA]  # S_freq 민감도 열 S_freq_a{α}
# S_cluster 변형 -> (playground 센트로이드 폴더, 자리 필터 (캐시 필드, 값), 열 이름 조각)
VARIANTS = {"l2r": (("cluster" if tt.CTX is None else f"cluster_ctx{tt.CTX}") + tt.STAG, None, "")}
if tt.CTX is None:
    VARIANTS["m1"] = ("cluster_m1" + tt.STAG, ("m", 1), "_m1")
if tt.SEED is not None:
    assert ONLY == ["cluster"], "seed=N 은 only=cluster 와 같이 쓴다 (S_freq, S_llm 은 시드와 무관해 기본 시드의 표에서 가져온다)"
META = ["sample_id", "utt_id", "game_id", "witness", "role", "source", "turn"]


def step_columns(step, cols):
    """word_scores 열 중 그 단계가 만든 열 (only= 로 일부만 다시 계산할 때 갈아 끼울 열)."""
    pre = {"freq": ("S_freq", "n_zero"), "llm": ("S_1", "S_rest", "S_llm"), "cluster": ("S_cluster", "S1_cluster", "unseen")}[step]
    return [c for c in cols if c.startswith(pre)]


# 추출·행 읽기 --------------------------------------------------


def load_rows(words):
    """h_mask 캐시(없으면 추출) -> (sample_id, token_pos) 순서의 행 dict + 행마다 words.csv 행 번호(word)."""
    make_hidden(jsonl_path=tt.JSONL_PATH, family=tt.FAMILY, backbone=tt.HF_ID, out_dir=tt.HID_DIR, **tt.HIDDEN_CFG,
                n_sample=None, seed=cm.CONFIG["sample_seed"], device=torch.device(cm.DEVICE))
    chunks = sorted(tt.HID_DIR.glob("chunk_*.pt"))
    assert chunks, f"히든 캐시가 비어 있음: {tt.HID_DIR}"
    d = {k: torch.cat([torch.load(p, weights_only=True)[k] for p in chunks]) for k in ("hidden", "sample_id", "token_pos", "target_id", "j", "m")}
    order = torch.from_numpy(np.lexsort((d["token_pos"].numpy(), d["sample_id"].numpy())))
    d = {k: v[order] for k, v in d.items()}

    sid, j = d["sample_id"].numpy(), d["j"].numpy()
    word = np.cumsum(j == 1) - 1  # 몇 번째 단어 시작인가 = words.csv 행 번호
    assert j[0] == 1 and word[-1] + 1 == len(words) and (words["sample_id"].values[word] == sid).all(), \
        "캐시 행의 단어 수가 words.csv 와 다름 (01 을 다시 돌렸으면 data/hidden/ 의 캐시를 지우고 다시; 문맥 창보다 긴 발화가 잘렸을 수도 있음)"
    assert (d["m"].numpy() == np.bincount(word)[word]).all()
    if tt.CTX is None:  # 문맥 없는 토큰화는 01 의 pieces.csv 와 완전히 같아야 한다
        pieces = pd.read_csv(tt.PIECES_PATH, usecols=["sample_id", "token_pos", "token_id", "j"])
        for a, b in (("sample_id", "sample_id"), ("token_pos", "token_pos"), ("target_id", "token_id"), ("j", "j")):
            assert (d[a].numpy() == pieces[b].values).all(), f"캐시와 pieces.csv 불일치 ({a})"
    d["word"] = word
    return d


def word_sum(d, x, n_words):
    return np.bincount(d["word"], weights=np.asarray(x, dtype=np.float64), minlength=n_words)


# S_freq --------------------------------------------------


def compute_freq(d, n_words):
    path = cm.OUT_DIR / "s_freq_counts.pt"
    assert path.exists(), f"{path} 없음: playground 에서 python s_freq.py bb={cm.HF_BACKBONE}"
    counts = torch.load(path, weights_only=True)["counts"].numpy()
    N, V = int(counts.sum()), cm.VOCAB
    assert len(counts) == V
    c = counts[d["target_id"].numpy()]
    out = {"S_freq": word_sum(d, -(np.log(c + ALPHA) - math.log(N + ALPHA * V)), n_words)}  # add-α (주 열)
    for a in FREQ_ALPHAS:
        out[f"S_freq_a{a}"] = word_sum(d, -(np.log(c + a) - math.log(N + a * V)), n_words)
    n_zero = word_sum(d, c == 0, n_words).astype(int)
    out["S_freq_raw"] = np.where(n_zero > 0, np.nan, word_sum(d, -(np.log(np.maximum(c, 1).astype(float)) - math.log(N)), n_words))
    out["n_zero"] = n_zero
    zero_ids = pd.Series(d["target_id"].numpy()[c == 0])
    print(f"[S_freq] counts <- {path}  N {N:,}  |V| {V:,}   G+OS 에 없는(c=0) 토큰: {int((c == 0).sum()):,}자리 / 종류 {zero_ids.nunique()} -> 단어 {int((n_zero > 0).sum()):,}개"
          f"   예: {dict(zip(cm._TOK.convert_ids_to_tokens(zero_ids.value_counts().head(8).index.tolist()), zero_ids.value_counts().head(8).tolist()))}")
    return pd.DataFrame(out)


# S_llm --------------------------------------------------


@torch.no_grad()
def compute_llm(d, n_words):
    """추출기와 같은 collate 로 입력을 만들고 예측 자리의 −log q(t). 행 순서를 캐시와 맞춘 뒤 단어로 합친다."""
    tok, records = tt.tokenizer(), tt.load_records()
    collate = FAMILIES[tt.FAMILY][1]
    tok_bs, fwd_bs = tt.HIDDEN_CFG["tok_bs"], tt.HIDDEN_CFG["fwd_bs"]
    if cm.IS_NTP:
        dtype = torch.bfloat16 if cm.DEVICE == "cuda" else torch.float32  # 추출기와 같은 dtype. log-softmax 는 double 로
        model = AutoModelForCausalLM.from_pretrained(tt.HF_ID, dtype=dtype).eval().to(cm.DEVICE)
    else:
        model = AutoModelForMaskedLM.from_pretrained(tt.HF_ID).eval().to(cm.DEVICE)  # fp32
        encoder, head = model.base_model, cm.mlm_head(model)

    sid, pos, tgt, surp, t0 = [], [], [], [], time.time()
    for s in range(0, len(records), tok_bs):
        b = collate(records[s : s + tok_bs], tokenizer=tok, max_length=tt.MAX_LENGTH)
        ids, attn, p, t = b["input_ids"], b["attention_mask"], b["token_pos"], b["target_id"]
        for f in range(0, ids.shape[0], fwd_bs):
            e = f + fwd_bs
            if cm.IS_NTP:  # 발화 1행 forward, 자리 p_j − 1 의 다음 토큰 분포
                sel = (b["row"] >= f) & (b["row"] < e)
                logits = model(input_ids=ids[f:e].to(cm.DEVICE), attention_mask=attn[f:e].to(cm.DEVICE)).logits
                lq = logits[(b["row"][sel] - f).to(cm.DEVICE), (p[sel] - 1).to(cm.DEVICE)].double().log_softmax(-1)
                tt_ = t[sel].to(cm.DEVICE)
            else:  # 가린 복사본 1행 = 예측 자리 1개, 자리 p_j 의 분포
                h = encoder(input_ids=ids[f:e].to(cm.DEVICE), attention_mask=attn[f:e].to(cm.DEVICE)).last_hidden_state
                lq = head(h[torch.arange(h.shape[0], device=cm.DEVICE), p[f:e].to(cm.DEVICE)]).double().log_softmax(-1)
                tt_ = t[f:e].to(cm.DEVICE)
            surp.append(-lq[torch.arange(lq.shape[0], device=cm.DEVICE), tt_].cpu())
        sid.append(b["sample_id"]); pos.append(p); tgt.append(t)
        if (s // tok_bs) % 100 == 0:
            print(f"  [S_llm] {s + len(records[s : s + tok_bs]):,}/{len(records):,} 발화  [{time.time() - t0:.0f}s]", flush=True)
    sid, pos, tgt, surp = torch.cat(sid), torch.cat(pos), torch.cat(tgt), torch.cat(surp).numpy()
    order = np.lexsort((pos.numpy(), sid.numpy()))
    assert len(order) == len(d["j"]) and (sid.numpy()[order] == d["sample_id"].numpy()).all() and (pos.numpy()[order] == d["token_pos"].numpy()).all() \
        and (tgt.numpy()[order] == d["target_id"].numpy()).all(), "S_llm 입력의 행이 히든 캐시와 다름"
    surp = surp[order]
    first = d["j"].numpy() == 1
    out = pd.DataFrame({"S_1": word_sum(d, np.where(first, surp, 0.0), n_words), "S_rest": word_sum(d, np.where(first, 0.0, surp), n_words)})
    out["S_llm"] = out["S_1"] + out["S_rest"]
    print(f"[S_llm] {'ntp' if cm.IS_NTP else 'mlm word-l2r'} ({tt.FAMILY})  예측 자리 {len(surp):,}  [{time.time() - t0:.0f}s]")
    return out


# S_cluster --------------------------------------------------


@torch.no_grad()
def compute_cluster(d, n_words):
    V, out = cm.VOCAB, {}
    for variant, (folder, row_filter, tag) in VARIANTS.items():
        cl_dir = cm.OUT_DIR / folder
        if not (cl_dir / f"centroids_k{K_GRID[0]}.pt").exists():
            print(f"[S_cluster{tag}] 센트로이드 없음, 건너뜀: {cl_dir}")
            continue
        keep = torch.ones(len(d["j"]), dtype=torch.bool) if row_filter is None else d[row_filter[0]] == row_filter[1]
        h, t, word = d["hidden"][keep].to(cm.DEVICE), d["target_id"][keep].to(cm.DEVICE), d["word"][keep.numpy()]
        first = d["j"][keep].numpy() == 1
        in_variant = np.bincount(word, minlength=n_words) > 0  # 이 변형에 들어가는 단어 (m1: m = 1 단어만)

        def to_word(x):
            return np.where(in_variant, np.bincount(word, weights=np.asarray(x, dtype=np.float64), minlength=n_words), np.nan)

        print(f"[S_cluster{tag}] 변형 {variant}  자리 {len(word):,}  단어 {int(in_variant.sum()):,}  센트로이드 {cl_dir}")
        print(f"{'K':>8} {'단어 평균':>9} {'중앙값':>7} {'unseen 자리':>11} {'unseen 비율':>10} {'배정 클러스터 크기 중앙값':>22}")
        for k in K_GRID:
            cent = torch.load(cl_dir / f"centroids_k{k}.pt", weights_only=True).to(cm.DEVICE)
            cnt = torch.load(cl_dir / f"counts_k{k}.pt", weights_only=True)
            assert cnt["V"] == V, f"{cl_dir}/counts_k{k}.pt: vocab {cnt['V']} != {V}"
            canon, cnt = cm.dedup(cent, cnt, V, cl_dir / f"canon_k{k}.pt")  # 구별 안 되는 센트로이드는 한 클러스터로 (playground/common.py)
            c = cm.nearest(h, cent, canon)
            n_c = cnt["n_c"].to(cm.DEVICE).double()
            n_ct = cm.count_lookup(cnt, c, t, V).double()
            for a in ALPHA_GRID:
                term = (-((n_ct + a) / (n_c[c] + a * V)).log()).cpu().numpy()
                if a == ALPHA:
                    out[f"S_cluster{tag}_k{k}"] = to_word(term)
                    if variant == "l2r":  # m1 은 항이 하나라 S1 이 S 와 같다
                        out[f"S1_cluster_k{k}"] = to_word(np.where(first, term, 0.0))
                elif variant == "l2r":
                    out[f"S_cluster_a{a}_k{k}"] = to_word(term)
            unseen = (n_ct == 0).cpu().numpy()
            out[f"unseen{tag}_k{k}"] = to_word(unseen)
            s = out[f"S_cluster{tag}_k{k}"]
            print(f"{k:>8} {np.nanmean(s):9.3f} {np.nanmedian(s):7.3f} {int(unseen.sum()):>11,} {unseen.mean():10.3f} {float(n_c[c].median()):>22.0f}")
    return pd.DataFrame(out)


# 집계·요약 --------------------------------------------------


def aggregate(df):
    cols = [c for c in df.columns if c in ("S_freq", "S_llm") or (c.startswith("S_cluster") and "_a" not in c)]
    g = df.groupby("sample_id")
    utt = g[META[1:]].first()
    utt["n_words"], utt["n_m1"], utt["n_unk"] = g.size(), g["n_pred"].apply(lambda s: int((s == 1).sum())), g["n_unk"].sum()
    for c in cols:
        utt[f"{c}_sum"], utt[f"{c}_mean"] = g[c].sum(min_count=1), g[c].mean()
    return utt.reset_index(), cols


def summary(df, utt, cols):
    pd.set_option("display.width", 250)
    main = [c for c in ["S_freq", "S_llm"] + [f"S_cluster{t}_k{k}" for t in ("", "_m1") for k in (1000, 8000)] if c in cols]
    if "S_llm" in df and "S_freq" in df:
        print("\n단어 단위 상관:  " + "   ".join(f"corr({a}, {b}) {df[a].corr(df[b]):.3f}" for a, b in
              [("S_llm", "S_freq")] + [(c, o) for c in main if c.startswith("S_cluster") for o in ("S_llm", "S_freq")]))
    wit = utt[utt["role"] == "witness"]
    order = ["human"] + [s for s in tt.ai_sources_sorted() if s in set(wit["source"])]
    wr = tt.win_rates()
    for stat in ("mean", "sum"):
        t = wit.groupby("source")[[f"{c}_{stat}" for c in main]].mean().reindex(order)
        t.columns = main
        t.insert(0, "n_utt", wit.groupby("source").size().reindex(order))
        t.insert(1, "win_rate", [wr.get(s, np.nan) for s in order])
        print(f"\n증인 발화, 출처별 평균 (발화마다 단어 {stat} 을 낸 뒤 발화 평균; nat; AI 는 승률 내림차순)")
        print(t.round(3).to_string())


if __name__ == "__main__":
    words = tt.load_words()
    n_words = len(words)
    print(f"backbone {cm.HF_BACKBONE} ({tt.HF_ID})  family {tt.FAMILY}  ctx {tt.CTX}  device {cm.DEVICE}  단계 {ONLY}  단어 {n_words:,}")
    d = load_rows(words)
    print(f"h_mask <- {tt.HID_DIR}  {tuple(d['hidden'].shape)}")

    df = words.copy()
    df["m"] = np.bincount(d["word"], minlength=n_words)  # 이 토큰화(문맥 포함)에서의 예측 자리 수
    if set(ONLY) != set(STEPS):  # 다시 계산하지 않는 단계의 열은 기존 파일에서
        assert tt.BASE_WORD_SCORES_PATH.exists(), f"only= 는 {tt.BASE_WORD_SCORES_PATH} 가 있어야 한다 (먼저 전체를 한 번)"
        old = pd.read_csv(tt.BASE_WORD_SCORES_PATH, keep_default_na=False, na_values=[""], float_precision="round_trip")  # 다시 써도 값이 안 바뀌게
        assert len(old) == n_words and old[tt.KEY].equals(df[tt.KEY]), "기존 word_scores 의 단어가 words.csv 와 다름"
        keep = [c for s in STEPS if s not in ONLY for c in step_columns(s, old.columns)]
        df = pd.concat([df, old[keep]], axis=1)
    for step, fn in (("freq", compute_freq), ("llm", compute_llm), ("cluster", compute_cluster)):
        if step in ONLY:
            df = pd.concat([df, fn(d, n_words)], axis=1)
    ordered = [c for s in STEPS for c in step_columns(s, df.columns)]
    df = df[[c for c in df.columns if c not in ordered] + ordered]
    df.to_csv(tt.WORD_SCORES_PATH, index=False)

    utt, cols = aggregate(df)
    utt.to_csv(tt.UTT_SCORES_PATH, index=False)
    print(f"\n-> {tt.WORD_SCORES_PATH} (단어 {len(df):,})   {tt.UTT_SCORES_PATH} (발화 {len(utt):,})")
    summary(df, utt, cols)
