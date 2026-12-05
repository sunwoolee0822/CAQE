"""
    common : playground 공용 모듈. backbone 선택(bb=)·경로·상수, 센트로이드 배정(assign), CoinCo 해석 함수(delta_p.py, coinco_lift.py 용)를 둔다.
    입력 : configs.yaml (backbone 목록·설정), 실행 인자 bb=<backbone> 또는 환경변수 CAQE_BACKBONE (기본 bert)
    K-means fit 함수(stream_batches, fit_centroids, cached_fit)는 delta_p.py 의 옛 비마스크 모드만 쓴다.
"""

import json
import math
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import MiniBatchKMeans
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.chunk_loader import make_loader, split_chunks  # noqa: E402
from data.hidden_utils import load_tokenizer  # noqa: E402

BACKBONE = "bert_unmasked"  # data/hidden/<ds>/<BACKBONE> cache dir + output filename tag
# 모델 선택: 모든 playground 스크립트 공통.  `python s_cluster.py m1 bb=roberta`  또는  `CAQE_BACKBONE=roberta python ...`  (기본 bert)
HF_BACKBONE = next((a[3:] for a in sys.argv[1:] if a.startswith("bb=")), os.environ.get("CAQE_BACKBONE", "bert"))  # configs.yaml backbones key
SUBSAMPLE = None  # fit에 쓸 hidden row 수, None이면 train split 전량
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ALPHA = 0.01  # 스무딩 add-α. S_cluster 와 S_freq 의 주 열, ΔP, lift, 튜링 테스트가 전부 이 값을 읽는다 (근거: alpha_select.py loo)

CONFIG = yaml.safe_load((ROOT / "configs.yaml").read_text())
K = CONFIG["model"]["n_e"]  # fit_centroids 기본 K (configs model.n_e)
assert HF_BACKBONE in CONFIG["backbones"], f"모르는 backbone {HF_BACKBONE!r} (configs.yaml backbones: {list(CONFIG['backbones'])})"
IS_NTP = CONFIG["backbones"][HF_BACKBONE]["family"] == "ntp"  # causal LM (opt, llama): 마스킹 없이 자리 p_j − 1 의 히든으로 p_j 를 예측
_TOK = load_tokenizer(CONFIG["backbones"][HF_BACKBONE]["hf_id"])
VOCAB = len(_TOK)  # 추가 토큰 포함 (bert 30,522 그대로; modernbert 는 vocab_size 50,280 < len 50,368)
WORDPIECE = type(_TOK.backend_tokenizer.model).__name__ == "WordPiece"  # BERT 식 ## 꼬리 표기. 아니면(BPE) head/tail 을 토큰이 아니라 자리 j 로 가른다
OUT_DIR = Path(__file__).parent / "outputs" / HF_BACKBONE  # 모델마다 outputs/<backbone>/ (bert 포함)
OUT_DIR.mkdir(parents=True, exist_ok=True)


# 그림 색 --------------------------------------------------------------------------
# 모든 그림 (CoinCo, 튜링 테스트, summary_figs) 이 여기서 색을 가져온다: `pal = cm.PAL`. 같은 것은 어느 그림에서나 같은 색이다.
#   backbone   MLM = 파랑 계열, NTP = 금색 계열 (빨강·주황은 S_cluster 와 헷갈려 쓰지 않는다)
#   정보량      S_freq = 회색, S_llm = 초록, S_cluster = 빨강 (문맥 창 센트로이드는 보라)
#   AI 증인    gpt-4.5 = 청록, llama-405b = 자주, eliza = 갈색, gpt-4o = 올리브, 인간 = 검정. quinn 이 진하고 minimal 이 연하다.
def _colors():
    BACKBONES = ["bert", "roberta", "modernbert", "gpt2_large", "opt", "llama3_3b", "llama3_8b", "qwen2.5_7b"]
    MLM, NTP = BACKBONES[:3], BACKBONES[3:]
    BACKBONE = dict(zip(BACKBONES, ["#08306b", "#2171b5", "#6baed6", "#5c4400", "#8a6800", "#b88c00", "#dcb21a", "#efd564"]))

    # 정보량. S_llm 은 문맥이 달라도 같은 초록이고 선 모양으로만 구분한다.
    S_FREQ, S_LLM, S_CLUSTER = "#7a7976", "#2e8b3d", "#c0392b"
    MEASURE = {"S_freq": S_FREQ, "S_llm": S_LLM, "S_cluster": S_CLUSTER}
    MEASURE_STYLE = {"S_freq": dict(color=S_FREQ, marker="s", ls=":"), "S_llm": dict(color=S_LLM, marker="^", ls="--"), "S_cluster": dict(color=S_CLUSTER, marker="o", ls="-")}
    CENTROID = {"cluster": "#c0392b", "cluster_m1": "#e8908a", "ctx256": "#9b59b6", "ctx512": "#4a235a"}  # S_cluster 의 센트로이드 종류
    K_CMAP = "Reds"  # S_cluster 를 K 별로 나눠 그릴 때 (K 가 클수록 진하다)

    # 튜링 테스트의 증인 (승률 높은 순)
    AIS = ["gpt-4.5_quinn", "llama-405b_quinn", "llama-405b_minimal", "gpt-4.5_minimal", "eliza", "gpt-4o_minimal"]
    AI = {"human": "#222222", "gpt-4.5_quinn": "#00695c", "gpt-4.5_minimal": "#4db6ac", "llama-405b_quinn": "#ad1457", "llama-405b_minimal": "#f06292",
          "eliza": "#6d4c41", "gpt-4o_minimal": "#9e9d24"}
    return SimpleNamespace(BACKBONES=BACKBONES, MLM=MLM, NTP=NTP, BACKBONE=BACKBONE, S_FREQ=S_FREQ, S_LLM=S_LLM, S_CLUSTER=S_CLUSTER, MEASURE=MEASURE, MEASURE_STYLE=MEASURE_STYLE, CENTROID=CENTROID, K_CMAP=K_CMAP, AIS=AIS, AI=AI)


PAL = _colors()
_PUNCT = ".,!?;:\"'()[]"


def cache_name(ctx=None):
    """이 backbone 의 예측 자리 히든 캐시 폴더 이름 (data/hidden/<ds>/<여기>). main.py run_llm 의 이름 규칙과 같다.

    MLM: <bb>_mlm_l2r, <bb>_mlm_l2r_ctx{N}   (python main.py run_llm <ds> <bb> --family mlm_l2r[_ctx{N}])
    NTP: <bb>,     <bb>_ntp_ctx{N}   (python main.py run_llm <ds> <bb> [--family ntp_ctx{N}])
    """
    if IS_NTP:
        return HF_BACKBONE if ctx is None else f"{HF_BACKBONE}_ntp_ctx{ctx}"
    return f"{HF_BACKBONE}_mlm_l2r" + ("" if ctx is None else f"_ctx{ctx}")


def mlm_head(model):
    """AutoModelForMaskedLM 의 (마지막 층 히든 -> vocab logit) 헤드. 모델마다 속성 이름이 다르다."""
    if hasattr(model, "cls"):  # BERT
        return model.cls
    if hasattr(model, "lm_head"):  # RoBERTa
        return model.lm_head
    if hasattr(model, "head") and hasattr(model, "decoder"):  # ModernBERT
        return lambda h: model.decoder(model.head(h))
    raise NotImplementedError(f"MLM head 를 모르는 모델: {type(model).__name__}")


# K-means fit --------------------------------------------------


def stream_batches(with_target=False):
    """train split hidden을 seed 고정 셔플로 SUBSAMPLE까지 스트리밍 (km_batch_size 배치 제너레이터).

    seed 고정이라 어느 fit이든(768d K-means, z_e, PCA) 같은 row들이 같은 순서로 흐른다.
    with_target=True면 (h, target_id) 튜플을 yield -- 카운트 표(P(w|c)) 작성용.
    """
    tcfg = CONFIG["train"]
    bs = tcfg["km_batch_size"]
    chunk_dirs = [ROOT / "data" / "hidden" / ds / BACKBONE for ds in CONFIG["n_sample"]]
    train_chunks, _ = split_chunks(chunk_dirs, tcfg["val_ratio"])

    random.seed(tcfg["km_seed"])  # ChunkDataset의 chunk/row 셔플 재현 (num_workers=0이라 main process)
    seen = 0
    for h, t in make_loader(train_chunks, bs, num_workers=0, shuffle=True):
        if SUBSAMPLE is not None and seen + h.shape[0] > SUBSAMPLE:
            n = SUBSAMPLE - seen
            h, t = h[:n], t[:n]
        yield (h, t) if with_target else h
        seen += h.shape[0]
        if SUBSAMPLE is not None and seen >= SUBSAMPLE:
            break


def n_stream_batches():
    """stream_batches의 배치 수 (tqdm total용), 전량이면 None."""
    return None if SUBSAMPLE is None else -(-SUBSAMPLE // CONFIG["train"]["km_batch_size"])


def fit_centroids(k=K, transform=None, desc="768d"):
    """스트림 배치로 MiniBatchKMeans 한 pass, (K, dim) centroid 반환.

    transform이 있으면 각 배치를 통과시킨 공간에서 fit (예: encoder -> z_e 64d).
    """
    tcfg = CONFIG["train"]
    km = MiniBatchKMeans(n_clusters=k, 
                         n_init=1, 
                         batch_size=tcfg["km_batch_size"], 
                         random_state=tcfg["km_seed"])

    seen = 0
    sub = "full" if SUBSAMPLE is None else f"{SUBSAMPLE:,}"
    bar = tqdm(stream_batches(), 
               total=n_stream_batches(), 
               desc=f"K-Means fit @ {desc} (K={k}, {sub})")
    
    for h in bar:
        x = h if transform is None else transform(h)
        km.partial_fit(x.numpy())
        seen += h.shape[0]
        bar.set_postfix({"inertia": f"{km.inertia_:.1f}"})
    print(f"K-Means fit done: {seen:,} rows")

    return torch.from_numpy(km.cluster_centers_).float()


def cached_fit(cache, **kwargs):
    """centroid 캐시가 있으면 로드, 없으면 fit 후 저장."""
    if cache.exists():
        print(f"centroids <- {cache}")
        return torch.load(cache, weights_only=True)
    centroids = fit_centroids(**kwargs)
    OUT_DIR.mkdir(exist_ok=True)
    torch.save(centroids, cache)
    print(f"centroids -> {cache}")
    return centroids


# CoinCo 해석 --------------------------------------------------


def find_word_pos(sentence, lemma, wordform=None):
    """split() 기준 타겟 위치. lemma 완전일치 -> 대소문자 무시 -> wordform(표면형) 완전일치 -> 대소문자 무시 순.

    각 단계는 정확히 1회 등장일 때만 채택, 아니면(0회 또는 모호) 다음 단계로 넘어간다. lemma는 원형이라
    실제 문장엔 활용된 형태로 박혀 있는 경우가 많아서(merge -> merged) wordform(CoinCo 원본의 표면형)을
    폴백으로 쓴다.
    """
    words = [w.strip(_PUNCT) for w in sentence.split()]

    def unique_hit(target):
        hits = [i for i, w in enumerate(words) if w == target]
        return hits[0] if len(hits) == 1 else None

    def unique_hit_ci(target):
        hits = [i for i, w in enumerate(words) if w.lower() == target.lower()]
        return hits[0] if len(hits) == 1 else None

    for target in (lemma, wordform):
        if not target:
            continue
        pos = unique_hit(target)
        if pos is None:
            pos = unique_hit_ci(target)
        if pos is not None:
            return pos
    return None


def token_at_word(sentence, word_pos, tokenizer, max_length, special_ids):
    """word_pos 단어를 단독으로 덮는 토큰의 (token_pos, token_id), 실패면 (None, None)."""
    pos = 0
    for i, w in enumerate(sentence.split()):
        idx = sentence.index(w, pos)
        if i == word_pos:
            lead = len(w) - len(w.lstrip(_PUNCT))  # 붙은 문장부호는 빼고 core 단어의 char span만
            cs = idx + lead
            ce = cs + len(w.strip(_PUNCT))
            break
        pos = idx + len(w)

    # 추출기 collate_mlm과 같은 tokenizer 설정 -> 같은 토큰 grid
    enc = tokenizer(
        sentence,
        max_length=max_length,
        truncation=True,
        return_special_tokens_mask=True,
        return_offsets_mapping=True,
    )
    cover = [k for k, (s, e) in enumerate(enc["offset_mapping"]) if s < ce and e > cs and e > s]
    if len(cover) != 1:
        return None, None
    k = cover[0]
    tid = enc["input_ids"][k]

    return (None, None) if tid in special_ids else (k, tid)


def sub_sentence(sentence, word_pos, sub):
    """word_pos 단어의 core만 sub로 치환한 문장 (붙은 문장부호 유지)."""
    ws = sentence.split()
    o = ws[word_pos]
    left = len(o) - len(o.lstrip(_PUNCT))
    right = len(o) - len(o.rstrip(_PUNCT))
    core = o.strip(_PUNCT)
    rep = sub if not core else f"{o[:left]}{sub}{o[len(o) - right :] if right else ''}"
    return " ".join(ws[:word_pos] + [rep] + ws[word_pos + 1 :])


def resolve(records, tokenizer, max_length, special_ids):
    """record별 tar/sub 토큰 해석: 성공이면 status=None + 위치/ID, 실패면 status=skip 사유.
    rec["substitute"]는 list(가변 개수) -- 성공한 record의 "subs"는 그 개수만큼의
    {"substitute", "sub_pos", "sub_id"} 리스트 (개별 substitute가 untokenizable이면 그 항목만 None).
    """
    out = []
    for rec in records:
        word_pos = find_word_pos(rec["text"], rec["lemma"], rec.get("wordform"))
        if word_pos is None:
            out.append({"status": "word_not_found"})
            continue
        tok_pos, tar_id = token_at_word(rec["text"], word_pos, tokenizer, max_length, special_ids)
        if tok_pos is None:
            out.append({"status": "target_untokenizable"})
            continue
        subs = []
        for sub in rec["substitute"]:
            sent = sub_sentence(rec["text"], word_pos, sub)
            sub_pos, sub_id = token_at_word(sent, word_pos, tokenizer, max_length, special_ids)
            subs.append({"substitute": sub, "sub_pos": sub_pos, "sub_id": sub_id})
        out.append(
            {
                "status": None,
                "word_pos": word_pos,
                "tok_pos": tok_pos,
                "tar_id": tar_id,
                "subs": subs,
            }
        )
    return out


# unmasked hidden --------------------------------------------------


def word_jobs(records, resolved):
    """forward 대상 (문장, 토큰 위치) -> 기대 토큰 ID. 같은 문장·위치는 record가 달라도, substitute가 여럿이어도 한 번만."""
    jobs = {}
    for rec, res in zip(records, resolved):
        if res["status"] is not None:
            continue
        jobs.setdefault((rec["text"], res["tok_pos"]), res["tar_id"])
        for s in res["subs"]:
            if s["sub_id"] is not None:
                jobs.setdefault(
                    (sub_sentence(rec["text"], res["word_pos"], s["substitute"]), s["sub_pos"]), s["sub_id"]
                )
    return jobs


@torch.no_grad()
def word_hidden(jobs, tokenizer, hf_id, max_length, fwd_bs, masked=False):
    """job들의 hidden: 추출기(data/hidden.py)와 동일한 로드·forward 설정. (keys, (n, D)).

    MLM: masked=False(기본)면 unmasked -- 마스킹만 없을 뿐 나머지는 추출기와 동일.
         masked=True면 그 위치를 [MASK]로 바꿔 넣고 forward (counts 표를 만든 것과 같은 조건).
    NTP (causal LM): 마스킹이 없다. 그 위치의 토큰을 예측하는 히든, 곧 자리 pos − 1 의 히든을 읽는다 (data/hidden.py forward_ntp 와 같다).
         그 자리는 왼쪽 문맥만 보므로 타겟과 그 뒤는 원래 안 보인다. masked=True 만 지원한다 (캐시 이름의 "masked" 는 "타겟을 안 본 히든" 이라는 뜻으로 그대로 쓴다).
    """
    if IS_NTP:
        assert masked, "NTP 는 예측 자리 히든(masked=True)만 지원한다"
        model = AutoModelForCausalLM.from_pretrained(hf_id, output_hidden_states=True, dtype=torch.bfloat16)
    else:
        model = AutoModelForMaskedLM.from_pretrained(hf_id, output_hidden_states=True, dtype=torch.bfloat16)
    model.eval().to(DEVICE)

    keys = list(jobs)
    out = []
    desc = "ntp forward (hidden at pos - 1)" if IS_NTP else ("masked forward" if masked else "unmasked forward")
    for s in tqdm(range(0, len(keys), fwd_bs), desc=desc):
        chunk = keys[s : s + fwd_bs]
        enc = tokenizer(
            [sent for sent, _ in chunk],
            max_length=max_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        pos = torch.tensor([p for _, p in chunk])

        # 그 위치의 토큰이 해석 때 찾은 그 단어여야 함 (배치 패딩으로 위치가 안 밀렸는지 검증)
        ids = torch.tensor([jobs[k] for k in chunk])
        assert (enc["input_ids"][torch.arange(len(chunk)), pos] == ids).all()

        if IS_NTP:
            assert (pos >= 1).all(), "자리 0 의 토큰은 왼쪽 문맥이 없다 (BOS 누락)"
            hidden = model.base_model(  # LM head 없이 디코더만 (추출기 forward_ntp 와 같은 호출)
                input_ids=enc["input_ids"].to(DEVICE),
                attention_mask=enc["attention_mask"].to(DEVICE),
                output_hidden_states=True,
            ).hidden_states[-1]
            read = pos - 1
        else:
            if masked:
                enc["input_ids"][torch.arange(len(chunk)), pos] = tokenizer.mask_token_id
            hidden = model(
                input_ids=enc["input_ids"].to(DEVICE),
                attention_mask=enc["attention_mask"].to(DEVICE),
            ).hidden_states[-1]
            read = pos
        rows = torch.arange(hidden.shape[0], device=DEVICE)
        out.append(hidden[rows, read.to(DEVICE)].float().cpu())
    return keys, torch.cat(out)


def coinco_setup(masked=True):
    """CoinCo 해석 + hidden 준비: (records, resolved, keys, W). W(forward 결과)는 캐시.
    """
    hf_id = CONFIG["backbones"][HF_BACKBONE]["hf_id"]
    hcfg = {**CONFIG["hidden"], **CONFIG["backbones"][HF_BACKBONE].get("hidden", {})}
    tokenizer = load_tokenizer(hf_id)  # 추출기와 같은 토크나이저 (causal LM: 시작 토큰·pad 설정 포함; MLM 은 AutoTokenizer 그대로)
    special_ids = set(tokenizer.all_special_ids)

    records = [json.loads(line) for line in (ROOT / "data" / "jsonl" / "coinco.jsonl").open()]
    resolved = resolve(records, tokenizer, hcfg["max_length"], special_ids)
    jobs = word_jobs(records, resolved)

    tag = "masked" if masked else "unmasked"
    cache = OUT_DIR / f"coinco_hidden_{HF_BACKBONE}_{tag}.pt"
    if cache.exists():
        d = torch.load(cache, weights_only=False)
        keys, W = d["keys"], d["W"]
        print(f"coinco hidden <- {cache}  {tuple(W.shape)}")
    else:
        keys, W = word_hidden(jobs, tokenizer, hf_id, hcfg["max_length"], hcfg["fwd_bs"], masked=masked)
        OUT_DIR.mkdir(exist_ok=True)
        torch.save({"keys": keys, "W": W}, cache)
        print(f"coinco hidden -> {cache}")

    return records, resolved, keys, W


# CoinCo negative 샘플링 --------------------------------------------------

NEG_SEED = 42


def negative_pool():
    """POS별 CoinCo 타겟 lemma 후보, pos -> sorted list(lemma) (셔플 재현성을 위해 정렬된 순서로 반환)."""
    records = [json.loads(l) for l in (ROOT / "data" / "jsonl" / "coinco.jsonl").open()]
    pool = {}
    for rec in records:
        pool.setdefault(rec["pos"], set()).add(rec["lemma"])
    return {pos: sorted(lemmas) for pos, lemmas in pool.items()}


def sample_negatives(rec, res, pool, n, rng, tokenizer, max_length, special_ids):
    """레코드 하나당 negative 최대 n개: 같은 POS, substitute/타겟 자신 제외, 단일 토큰 리졸브 성공만."""
    exclude = {rec["lemma"]} | {s["substitute"] for s in res["subs"]}
    candidates = [w for w in pool.get(rec["pos"], []) if w not in exclude]
    rng.shuffle(candidates)

    out = []
    for w in candidates:
        if len(out) >= n:
            break
        sent = sub_sentence(rec["text"], res["word_pos"], w)
        pos_, id_ = token_at_word(sent, res["word_pos"], tokenizer, max_length, special_ids)
        if pos_ is not None:
            out.append({"word": w, "neg_pos": pos_, "neg_id": id_})
    return out


def build_negatives(records, resolved, tokenizer, max_length, special_ids, seed=NEG_SEED):
    """record별 negative 리스트 (resolved와 같은 인덱스), 개수는 그 record의 유효 substitute 개수만큼."""
    pool = negative_pool()
    rng = random.Random(seed)
    negs = []
    n_short = 0
    for rec, res in zip(records, resolved):
        if res["status"] is not None:
            negs.append([])
            continue
        n_pos = sum(1 for s in res["subs"] if s["sub_id"] is not None)
        cand = sample_negatives(rec, res, pool, n_pos, rng, tokenizer, max_length, special_ids)
        if len(cand) < n_pos:
            n_short += 1
        negs.append(cand)
    print(f"negative 샘플링: {len(records):,}개 record 중 {n_short:,}개는 목표 개수 못 채움 (POS 후보 부족)")
    return negs


def neg_jobs(records, resolved, negs):
    """negative forward 대상 (문장, 토큰 위치) -> 기대 토큰 ID."""
    jobs = {}
    for rec, res, ns in zip(records, resolved, negs):
        if res["status"] is not None:
            continue
        for neg in ns:
            jobs.setdefault(
                (sub_sentence(rec["text"], res["word_pos"], neg["word"]), neg["neg_pos"]), neg["neg_id"]
            )
    return jobs


def coinco_negatives(records, resolved, masked=True, seed=NEG_SEED):
    """CoinCo negative 샘플 해석 + hidden: (negs, neg_keys, neg_W). W(forward 결과)는 캐시.

    negs[i]는 records[i]의 negative 리스트 (그 record의 유효 substitute 개수만큼),
    {"word", "neg_pos", "neg_id"} 딕셔너리들.
    """
    hf_id = CONFIG["backbones"][HF_BACKBONE]["hf_id"]
    hcfg = {**CONFIG["hidden"], **CONFIG["backbones"][HF_BACKBONE].get("hidden", {})}
    tokenizer = load_tokenizer(hf_id)  # 추출기와 같은 토크나이저 (causal LM: 시작 토큰·pad 설정 포함; MLM 은 AutoTokenizer 그대로)
    special_ids = set(tokenizer.all_special_ids)

    negs = build_negatives(records, resolved, tokenizer, hcfg["max_length"], special_ids, seed=seed)
    jobs = neg_jobs(records, resolved, negs)

    tag = "masked" if masked else "unmasked"
    cache = OUT_DIR / f"coinco_hidden_{HF_BACKBONE}_{tag}_neg.pt"
    if cache.exists():
        d = torch.load(cache, weights_only=False)
        neg_keys, neg_W = d["keys"], d["W"]
        print(f"coinco negative hidden <- {cache}  {tuple(neg_W.shape)}")
    else:
        neg_keys, neg_W = word_hidden(jobs, tokenizer, hf_id, hcfg["max_length"], hcfg["fwd_bs"], masked=masked)
        OUT_DIR.mkdir(exist_ok=True)
        torch.save({"keys": neg_keys, "W": neg_W}, cache)
        print(f"coinco negative hidden -> {cache}")

    return negs, neg_keys, neg_W


# pair_rate / neg_rate --------------------------------------------------


def topn_rates(valid_records, cluster_of, neg_cluster_of, n):
    """top-N까지 자른 대체어/negative로 pair_rate/any_rate/neg_rate 계산.

    neg_rate: negative(같은 POS, substitute 아닌 단어)가 타겟과 같은 클러스터에 떨어지는 비율.
    pair_rate랑 대비시켜서 클러스터가 의미로 갈라져 있는지("유의어는 많이 모이는데 비유의어는 적게 섞인다") 본다.
    """
    n_pairs = 0
    n_same_pairs = 0
    n_records = 0
    n_any_same = 0
    n_neg_pairs = 0
    n_neg_same = 0

    for rec, res, ns in valid_records:
        tar_c = cluster_of[(rec["text"], res["tok_pos"])]
        subs_n = res["subs"] if n is None else res["subs"][:n]
        valid_subs = [s for s in subs_n if s["sub_id"] is not None]
        if not valid_subs:
            continue

        n_records += 1
        any_same = False
        for s in valid_subs:
            sub_key = (sub_sentence(rec["text"], res["word_pos"], s["substitute"]), s["sub_pos"])
            same = cluster_of[sub_key] == tar_c
            n_pairs += 1
            n_same_pairs += int(same)
            any_same = any_same or same
        n_any_same += int(any_same)

        negs_n = ns if n is None else ns[:n]
        for neg in negs_n:
            neg_key = (sub_sentence(rec["text"], res["word_pos"], neg["word"]), neg["neg_pos"])
            n_neg_pairs += 1
            n_neg_same += int(neg_cluster_of[neg_key] == tar_c)

    pair_rate = n_same_pairs / n_pairs if n_pairs else float("nan")
    any_rate = n_any_same / n_records if n_records else float("nan")
    neg_rate = n_neg_same / n_neg_pairs if n_neg_pairs else float("nan")
    return pair_rate, any_rate, neg_rate, n_pairs, n_neg_pairs, n_records


# 중복 센트로이드 --------------------------------------------------


def merge_radius(cent):
    """float32 로 잰 제곱거리 ||c||² − 2h·c 의 반올림 오차 크기에서 정한 '같은 점' 반경 r (r² = 4 · eps32 · √D · 평균 ||c||²).

    이보다 가까운 두 센트로이드는 배정할 때 어느 쪽이 더 가까운지 float32 로 구별되지 않는다 (gpt2_large: r ≈ 0.07, 히든 노름 ≈ 30).
    """
    c = cent.double()
    return float((4 * torch.finfo(torch.float32).eps * math.sqrt(c.shape[1]) * (c * c).sum(1).mean()).sqrt())


def dedup(cent, cnt, V=None, cache=None):
    """구별되지 않는 센트로이드들을 한 클러스터로 합친다 -> (canon, 합친 cnt).

    K-means 의 랜덤 init 가 (거의) 똑같은 히든 행을 여러 번 뽑으면 한 점 주위에 센트로이드가 여러 개 남는다. NTP 에서 흔하다: 문장 첫
    단어가 같으면 둘째 자리를 예측하는 히든이 문장마다 완전히 같기 때문이다. 그 점들이 그중 어느 번호로 배정되는지는 행렬곱의 반올림
    (장치·배치)에 따라 갈려서, 카운트 표에서는 14,610 개가 간 번호가 있고 0 개가 간 번호가 있는데 재는 쪽이 0 개짜리로 떨어지면 그 자리가
    unseen 이 된다. 그래서
      1) 서로 거리가 merge_radius 안인 센트로이드를 한 묶음으로 잇고 (단일 연결),
      2) 그러고도 카운트가 0 인 묶음은 가장 가까운 비어 있지 않은 묶음에 붙인다 (갱신된 적 없는 센트로이드는 init 로 뽑힌 학습 행 그
         자체인데, 그 행조차 다른 번호로 갔다는 것은 구별되지 않는 이웃이 있었다는 뜻이다).
    묶음의 대표 번호는 카운트가 가장 큰 것이고, 카운트는 대표에 합친다. 거리는 float64 로 잰다.
      canon : (K,) long. 배정 결과 c 를 canon[c] 로 바꿔 쓴다.
      cnt   : c, t, n, n_c 를 대표 번호 기준으로 합친 사본.
      cache : canon 을 저장해 둘 경로 (K = 16000 은 K × K 거리 계산이 수십 초 걸린다).
    """
    K = len(cent)
    V = cnt["V"] if V is None else V
    n_c0 = cnt["n_c"].long().cpu()
    if cache is not None and Path(cache).exists():
        canon = torch.load(cache, weights_only=True)
    else:
        c64 = cent.detach().cpu().double()
        sq = (c64 * c64).sum(1)
        r2 = merge_radius(cent) ** 2
        rows, cols = [], []
        for s0 in range(0, K, 1024):
            dd = sq[s0 : s0 + 1024, None] + sq[None] - 2 * c64[s0 : s0 + 1024] @ c64.T
            a, b = (dd < r2).nonzero(as_tuple=True)
            rows.append((a + s0).numpy()); cols.append(b.numpy())
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        grp = connected_components(coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(K, K)), directed=False)[1]
        rep = pd.Series(n_c0.numpy()).groupby(grp).idxmax().values  # 묶음 -> 대표 번호 (카운트 최대)
        canon = torch.from_numpy(rep[grp]).long()
        n_grp = torch.zeros(K, dtype=torch.long).index_add_(0, canon, n_c0)
        empty, full = (n_grp[canon] == 0).nonzero().squeeze(1), (n_grp > 0).nonzero().squeeze(1)
        if len(empty) and len(full):
            f64, fsq = c64[full], sq[full][None]
            j = torch.cat([(sq[empty[s0 : s0 + 512], None] + fsq - 2 * c64[empty[s0 : s0 + 512]] @ f64.T).argmin(1) for s0 in range(0, len(empty), 512)])
            canon[empty] = full[j]
        if cache is not None:  # 여러 작업이 같은 폴더를 동시에 쓸 수 있어 임시 파일에 쓴 뒤 바꿔치기한다
            tmp = Path(str(cache) + f".tmp{os.getpid()}")
            torch.save(canon, tmp)
            os.replace(tmp, cache)
    if bool((canon == torch.arange(K)).all()):
        return canon, cnt
    flat = canon[cnt["c"].long().cpu()] * V + cnt["t"].long().cpu()
    uniq, idx = torch.unique(flat, return_inverse=True)
    n = torch.zeros(len(uniq), dtype=torch.long).index_add_(0, idx, cnt["n"].long().cpu())
    n_c = torch.zeros(K, dtype=torch.long).index_add_(0, canon, n_c0)
    assert int(n.sum()) == int(cnt["n"].long().sum()) and int(n_c.sum()) == int(n_c0.sum())
    return canon, {**cnt, "c": uniq // V, "t": uniq % V, "n": n, "n_c": n_c}


@torch.no_grad()
def nearest(h, cent, canon=None, bs=16384):
    """h (n, D) 의 최근접 센트로이드 번호 (n,) long (h 와 같은 장치). canon 을 주면 중복 센트로이드를 대표 번호로 모은다 (dedup)."""
    cent = cent.to(h.device)
    cent_sq = (cent * cent).sum(1)[None]
    c = torch.cat([(cent_sq - 2 * h[s : s + bs] @ cent.T).argmin(1) for s in range(0, len(h), bs)])
    return c if canon is None else canon.to(c.device)[c]


# 카운트 표 조회 --------------------------------------------------


def count_lookup(cnt, c, t, V):
    """희소 카운트 표 cnt (c, t, n) 에서 (클러스터 c_i, 토큰 t_i) 쌍의 횟수 n(c_i, t_i), 없으면 0. (len(c),) int64.

    K × |V| 표를 통째로 만들지 않고 복합 키 c·V + t 를 정렬해 이분 탐색한다 (qwen 의 K = 16000 은 통짜 표가 19GB).
    """
    dev = c.device
    flat = cnt["c"].long().to(dev) * V + cnt["t"].long().to(dev)
    order = torch.argsort(flat)
    flat, n = flat[order], cnt["n"].long().to(dev)[order]
    q = c.long() * V + t.long()
    pos = torch.searchsorted(flat, q).clamp_max(len(flat) - 1)
    return torch.where(flat[pos] == q, n[pos], torch.zeros_like(q))


# 배정 --------------------------------------------------


def assign(H, centroids, bs=4096):
    """row별 최근접 centroid index, (n,)."""
    centroids = centroids.to(DEVICE)
    with torch.no_grad():
        return torch.cat(
            [torch.cdist(H[s : s + bs].to(DEVICE), centroids).argmin(dim=1).cpu() for s in range(0, len(H), bs)]
        )
