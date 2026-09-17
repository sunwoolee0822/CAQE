"""playground K-means 실험들의 공용 모듈: 공유 knob + fit/CoinCo 해석/unmasked forward/배정/CSV 조립.

실험 스크립트 하나가 실험 하나 = CSV 하나. 여기 있는 건 모든 실험이 똑같이 쓰는 부품뿐이다.
"""

import csv
import json
import random
import sys
from pathlib import Path

import torch
import yaml
from sklearn.cluster import MiniBatchKMeans
from tqdm import tqdm
from transformers import AutoModelForMaskedLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.chunk_loader import make_loader, split_chunks  # noqa: E402
# from train.model import VQCAE  # noqa: E402

BACKBONE = "bert_unmasked"  # data/hidden/<ds>/<BACKBONE> cache dir + output filename tag
HF_BACKBONE = "bert"  # configs.yaml backbones key (hf_id, tokenizer) -- BACKBONE isn't a real backbone entry
SUBSAMPLE = None  # fit에 쓸 hidden row 수, None이면 train split 전량
# CKPT = ROOT / "logs" / "roberta_n8000_re500_ep200_08040326" / "checkpoints" / "roberta_n8000_re500_ep200_08040326.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CONFIG = yaml.safe_load((ROOT / "configs.yaml").read_text())
K = CONFIG["model"]["n_e"]  
VOCAB = AutoTokenizer.from_pretrained(CONFIG["backbones"][HF_BACKBONE]["hf_id"]).vocab_size
OUT_DIR = Path(__file__).parent / "outputs"
TAG = "full" if SUBSAMPLE is None else f"sub{SUBSAMPLE}"
_PUNCT = ".,!?;:\"'()[]"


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
    """job들의 hidden: 추출기(data/hidden.py)와 동일한 로드·forward 설정. (keys, (n, 768)).

    masked=False(기본)면 unmasked -- 마스킹만 없을 뿐 나머지는 추출기와 동일.
    masked=True면 그 위치를 [MASK]로 바꿔 넣고 forward (counts 표를 만든 것과 같은 조건).
    """
    model = AutoModelForMaskedLM.from_pretrained(hf_id, output_hidden_states=True, dtype=torch.bfloat16)
    model.eval().to(DEVICE)

    keys = list(jobs)
    out = []
    desc = "masked forward" if masked else "unmasked forward"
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

        if masked:
            enc["input_ids"][torch.arange(len(chunk)), pos] = tokenizer.mask_token_id

        hidden = model(
            input_ids=enc["input_ids"].to(DEVICE),
            attention_mask=enc["attention_mask"].to(DEVICE),
        ).hidden_states[-1]
        rows = torch.arange(hidden.shape[0], device=DEVICE)
        out.append(hidden[rows, pos.to(DEVICE)].float().cpu())
    return keys, torch.cat(out)


def coinco_setup(masked=True):
    """CoinCo 해석 + hidden 준비: (records, resolved, keys, W). W(forward 결과)는 캐시.
    """
    hf_id = CONFIG["backbones"][HF_BACKBONE]["hf_id"]
    hcfg = {**CONFIG["hidden"], **CONFIG["backbones"][HF_BACKBONE].get("hidden", {})}
    tokenizer = AutoTokenizer.from_pretrained(hf_id)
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
    tokenizer = AutoTokenizer.from_pretrained(hf_id)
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


# 배정 --------------------------------------------------


def assign(H, centroids, bs=4096):
    """row별 최근접 centroid index, (n,)."""
    centroids = centroids.to(DEVICE)
    with torch.no_grad():
        return torch.cat(
            [torch.cdist(H[s : s + bs].to(DEVICE), centroids).argmin(dim=1).cpu() for s in range(0, len(H), bs)]
        )


# P(w|c) counts / BERT 기준선 --------------------------------------------------

_CONT_MASK = None


def continuation_mask():
    """VOCAB 크기 bool 텐서, True면 '##'로 시작하는 continuation wordpiece (단어의 첫 조각이 아님).
    타겟/대체어는 전부 단일(첫) 토큰이라, counts 분모에 continuation piece가 섞이면 불공정한 비교가 된다.
    """
    global _CONT_MASK
    if _CONT_MASK is None:
        tokenizer = AutoTokenizer.from_pretrained(CONFIG["backbones"][HF_BACKBONE]["hf_id"])
        toks = tokenizer.convert_ids_to_tokens(range(VOCAB))
        _CONT_MASK = torch.tensor([t.startswith("##") for t in toks])
    return _CONT_MASK


def build_counts(k, centroids, cache, first_token_only=True):
    """K개 cluster x VOCAB 카운트 표: cluster c에 배정된 위치들의 정답 토큰 분포. 캐시 있으면 로드.

    first_token_only=True(기본)면 '##' continuation piece는 세지 않는다 -- P(w|c) 분모를
    "단어(첫 토큰) 후보"만으로 한정해서 BERT MLM softmax(역시 사실상 한 토큰 예측)와 공정하게 비교되게.
    """
    if cache.exists():
        print(f"counts <- {cache}")
        return torch.load(cache, weights_only=True)

    cont = continuation_mask() if first_token_only else None
    counts = torch.zeros(k, VOCAB, dtype=torch.long)
    for h, t in tqdm(stream_batches(with_target=True), total=n_stream_batches(), desc=f"counting (K={k})"):
        if first_token_only:
            keep = ~cont[t]
            h, t = h[keep], t[keep]
        cid = assign(h, centroids)
        idx = cid.long() * VOCAB + t.long()
        counts.view(-1).index_add_(0, idx, torch.ones(idx.shape[0], dtype=torch.long))
    OUT_DIR.mkdir(exist_ok=True)
    torch.save(counts, cache)
    print(f"counts -> {cache}")
    return counts


@torch.no_grad()
def bert_target_sub_probs(records, resolved, negs=None):
    """valid record별 BERT MLM 기준선: 원본 문장의 타겟 위치를 [MASK]하고 forward, softmax한 분포에서
    타겟/대체어(+negs가 주어지면 negative도) 확률+순위만 뽑아 캐싱 (vocab 전체 분포는 버림 -- 필요한
    값만 압축 저장). K와 무관 (센트로이드/클러스터링 관련 없이 BERT 자체 예측), 한 번만 계산해서 재사용.

    negs: records/resolved와 같은 길이/인덱스의 negative 리스트 (cm.coinco_negatives의 반환값 negs).
    주어지면 같은 softmax 분포에서 negative들도 점수 매겨 함께 반환 (추가 forward 없음).

    반환: [{"tar_p", "tar_rank", "subs": [{"sub_id","p","rank"}, ...],
            "negs": [{"neg_id","p","rank"}, ...]}, ...] (valid record 순서, masked=True)
    """
    tag = "_negs" if negs is not None else ""
    cache = OUT_DIR / f"coinco_bert_probs_{HF_BACKBONE}{tag}.pt"
    if cache.exists():
        d = torch.load(cache, weights_only=False)
        print(f"bert probs <- {cache}  ({len(d):,} records)")
        return d

    hf_id = CONFIG["backbones"][HF_BACKBONE]["hf_id"]
    hcfg = {**CONFIG["hidden"], **CONFIG["backbones"][HF_BACKBONE].get("hidden", {})}
    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModelForMaskedLM.from_pretrained(hf_id, dtype=torch.bfloat16)
    model.eval().to(DEVICE)

    valid = [
        (rec, res, negs[i] if negs is not None else [])
        for i, (rec, res) in enumerate(zip(records, resolved))
        if res["status"] is None
    ]
    fwd_bs = hcfg["fwd_bs"]
    out = []
    for s in tqdm(range(0, len(valid), fwd_bs), desc="BERT MLM baseline"):
        chunk = valid[s : s + fwd_bs]
        enc = tokenizer(
            [rec["text"] for rec, res, ns in chunk],
            max_length=hcfg["max_length"],
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        pos = torch.tensor([res["tok_pos"] for rec, res, ns in chunk])
        rows = torch.arange(len(chunk))
        tar_ids = torch.tensor([res["tar_id"] for rec, res, ns in chunk])
        assert (enc["input_ids"][rows, pos] == tar_ids).all()
        enc["input_ids"][rows, pos] = tokenizer.mask_token_id

        logits = model(
            input_ids=enc["input_ids"].to(DEVICE),
            attention_mask=enc["attention_mask"].to(DEVICE),
        ).logits
        probs = logits[rows.to(DEVICE), pos.to(DEVICE)].float().softmax(dim=-1)  # (chunk, VOCAB)
        ranks = torch.argsort(torch.argsort(probs, dim=-1, descending=True), dim=-1) + 1  # (chunk, VOCAB)

        for j, (rec, res, ns) in enumerate(chunk):
            subs = [
                {"sub_id": s["sub_id"], "p": probs[j, s["sub_id"]].item(), "rank": ranks[j, s["sub_id"]].item()}
                for s in res["subs"]
                if s["sub_id"] is not None
            ]
            neg_scores = [
                {"neg_id": n["neg_id"], "p": probs[j, n["neg_id"]].item(), "rank": ranks[j, n["neg_id"]].item()}
                for n in ns
            ]
            out.append(
                {
                    "tar_p": probs[j, res["tar_id"]].item(),
                    "tar_rank": ranks[j, res["tar_id"]].item(),
                    "subs": subs,
                    "negs": neg_scores,
                }
            )

    OUT_DIR.mkdir(exist_ok=True)
    torch.save(out, cache)
    print(f"bert probs -> {cache}  ({len(out):,} records)")
    return out


def smoothed_prob(n, N_c, p_global, m):
    """P(w|c) with global-frequency-weighted prior (kmeans_entropy.py와 동일한 스무딩):

        P(w|c) = (n_wc + m * p_global(w)) / (N_c + m)

    uniform add-alpha(균등 prior)와 달리, 한 번도 안 나온 두 단어라도 p_global이 다르면
    서로 다른 확률을 받는다 (uniform이면 둘 다 정확히 같은 floor 값이 되어 tie가 생김).

    n, p_global: 같은 shape로 broadcast 가능한 카운트/전역확률 (스칼라 하나~(VOCAB,) 벡터 전체 아무거나).
    N_c: 그 cluster의 총 카운트 (스칼라).
    """
    return (n + m * p_global) / (N_c + m)


# def load_vqcae(ckpt_path=CKPT):
#     """run 폴더의 config snapshot으로 VQCAE를 짓고 ckpt weight 로드."""
#     model_cfg = yaml.safe_load((ckpt_path.parents[1] / "configs.yaml").read_text())["model"]
#     model = VQCAE(model_cfg).to(DEVICE)
#     model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=False)["model"])
#     return model.eval()


# @torch.no_grad()
# def vq_codes(H, vqcae, bs=4096):
#     """row별 VQCAE code index (encode -> quantize), (n,)."""
#     return torch.cat([vqcae.quantize(vqcae.encode(H[s : s + bs].to(DEVICE)))[2].cpu() for s in range(0, len(H), bs)])


# @torch.no_grad()
# def encode_ze(H, vqcae, bs=4096):
#     """row별 encoder 출력 z_e, (n, e_dim)."""
#     return torch.cat([vqcae.encode(H[s : s + bs].to(DEVICE)).cpu() for s in range(0, len(H), bs)])


# CSV --------------------------------------------------


def write_csv(records, resolved, keys, assigned, out_path):
    """배정 축들({이름: keys 순서의 id 텐서})을 CSV로 저장하고 same_* 비율 print.

    축 이름 name마다 열 3개: name(tar) / name(sub) / same_name. record당 substitute 개수만큼 행이 나온다
    (record 순서 -> 그 안에서 substitute 순서).
    """
    of_job = {name: {k: int(c) for k, c in zip(keys, ids)} for name, ids in assigned.items()}
    pairs = [(name, f"same_{name}") for name in assigned]

    cols = ["tar", "sub"]
    for name, same in pairs:
        cols += [f"{name}(tar)", f"{name}(sub)", same]
    cols.append("status")

    rows = []
    for rec, res in zip(records, resolved):
        if res["status"] is not None:
            row = dict.fromkeys(cols, "")
            row.update(tar=rec["lemma"], status=res["status"])
            rows.append(row)
            continue

        tar_key = (rec["text"], res["tok_pos"])
        tar_vals = {f"{name}(tar)": of_job[name][tar_key] for name, _ in pairs}
        for s in res["subs"]:
            row = dict.fromkeys(cols, "")
            row.update(tar=rec["lemma"], sub=s["substitute"], **tar_vals)
            if s["sub_id"] is None:
                row["status"] = "sub_untokenizable"
                rows.append(row)
                continue
            sub_key = (sub_sentence(rec["text"], res["word_pos"], s["substitute"]), s["sub_pos"])
            row["status"] = "ok"
            for name, same in pairs:
                row[f"{name}(sub)"] = of_job[name][sub_key]
                row[same] = int(of_job[name][tar_key] == of_job[name][sub_key])
            rows.append(row)

    OUT_DIR.mkdir(exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows([row[c] for c in cols] for row in rows)

    ok = [row for row in rows if row["status"] == "ok"]
    print(f"CSV -> {out_path}")
    print(f"records {len(rows):,} / ok {len(ok):,}")
    for _, same in pairs:
        print(f"{same:<16} = {sum(row[same] for row in ok) / len(ok):.4f}")