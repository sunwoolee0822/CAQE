"""EXP2: 토큰(위치)별 word-level entropy와 cluster-level semantic entropy 계산. entropy까지만 (RT 회귀는 여기서 안 함).

Farquhar et al.(semantic entropy)의 Eq.(2),(3)을 단어 레벨에서 정확히 계산한다 (샘플링/근사 없음). 논문은 생성
시퀀스 s를 의미 클러스터 C로 묶고 p(C|x) = Σ_{s∈C} p(s|x)로 클러스터 확률을 만든 뒤 그 분포의 entropy를 잰다.
우리는 s가 후보 단어 w 하나라 시퀀스 확률 계산이 없고 p(w|x)는 BERT MLM softmax가 바로 준다.

    q_x          = softmax(BERT([MASK] at x))                  word-level 분포 (VOCAB,)
    p(c|x)       = Σ_{w : cluster(w)=c} q_x[w]                  클러스터 분포 (K,)   -- hard membership
    H_word(x)    = −Σ_w q_x[w] log q_x[w]
    H_cluster(x) = −Σ_c p(c|x) log p(c|x)                       semantic entropy (nats)

K-Means의 역할은 단어→클러스터 매핑 cluster(w) 하나뿐이다 (확률의 출처는 전부 BERT의 vocab 분포).
cluster(w) = argmax_c counts[c, w] -- counts 표(cluster c에 배정된 unmasked hidden의 정답 토큰이 w였던 횟수,
cm.build_counts)에서 단어당 클러스터 하나를 고른 진짜 partition. hard partition은 vocab의 coarse-graining이라
H_cluster <= H_word가 항상 성립하고(토큰마다 assert), 논문의 Σ_{s∈C}와 형태가 같다.

클러스터 없는 단어: counts 표는 첫 토큰만 세므로('##' continuation piece 제외) 매핑에 구멍이 있다. 그 단어들의
확률 질량은 q에서 빼고 재정규화한 뒤 H_word / H_cluster를 같은 support 위에서 계산한다 (둘이 같은 분포를 단어
단위 / 의미 덩어리 단위로 본 것이라 비교가 공정하도록). 참고용으로 전체 vocab 기준 H_word_full과 버린 질량
mass_dropped도 남기고, 끝에 mass_dropped 요약 통계를 찍는다.

MASKED 플래그: True(본 실험)면 타깃 위치를 [MASK]로 치환하고 forward. False(unmasked)면 모델이 정답 토큰을
그대로 본 채 forward -- 이때 q_x가 그 토큰에 집중해 H_word, H_cluster가 0 근처로 떨어져야 정상이다. RT 예측
변수로는 쓰지 않고, "모델이 답을 보면 불확실성이 사라진다"는 파이프라인 sanity check용으로만 한 번 돌린다.

입력: data/hidden/<DATASET>/<HF_BACKBONE>/records.jsonl (추출기가 sample_id를 박아둔 문장 목록; 같은 dir의
hidden 캐시와 같은 sample_id 체계), outputs/counts_*_k{K}_*.pt (K 그리드 전부 캐시돼 있어야 함).
토큰화/마스킹은 추출기의 collate_mlm을 그대로 써서 hidden 캐시 및 RT 정렬과 토큰 grid가 같음을 보장하고,
캐시가 있으면 (sample_id, token_pos, target_id)가 row 단위로 일치하는지 대조한다.
출력: outputs/exp2_entropy_<DATASET>_<BACKBONE>_<TAG>_<masked|unmasked>.csv, 토큰 1행, K 그리드는 열로.

RT 회귀용 추가 열 (같은 forward에서 공짜로 나온다):
    surp_word_full  = −log q_x[w*]            (전체 vocab 기준, w* = 정답 토큰)
    surp_word       = −log q_x'[w*]           (valid support 재정규화 기준; 정답에 클러스터 없으면 빈칸)
    surp_cluster_k  = −log p(cluster(w*)|x)   (클러스터 surprisal; 정답에 클러스터 없으면 빈칸)
    H_rand_s{seed}_k  = H_cluster를 random partition으로 계산한 것. 클러스터 라벨 벡터를 단어 축에서 permute해 만든
                      partition이라 클러스터별 단어 수 분포는 원본과 정확히 같고 의미만 없다. coarse-graining만으로
                      생기는 기계적 효과의 통제 (RT 회귀에서 H_cluster의 비교 대상). permute 한 번은 주사위 한 번이라
                      RAND_SEEDS 개수만큼 반복해 random partition의 *분포*를 만든다.
    H_randf_s{seed}_k = 빈도 층화 random partition. plain permute는 고빈도 단어(the, of ...)가 우연히 소수 클러스터에
                      몰려 클러스터 빈도 분포가 의미 partition보다 훨씬 치우친다 (H_freq_rand << H_freq_cluster, 아래).
                      그래서 단어를 코퍼스 빈도 순위로 N_FREQ_STRATA 층으로 나누고 층 *안에서만* permute: 클러스터별
                      단어 수는 그대로, 클러스터별 빈도 질량도 근사 보존 -> 출발선(H_freq)이 맞춰진 통제.
    surp_rand*_s{seed}_k = 각 random partition 기준 클러스터 surprisal.

H_freq 열 (문맥 없는 unigram 분포의 entropy, 토큰과 무관한 스칼라라 모든 행에 같은 값 -- 위 엔트로피들의 비교 기준값):
    p̂(w) = count(w) / Σ count(w'),  H_freq = −Σ p̂(w) log p̂(w)  (nat). 문맥을 안 보므로 정상이면 H_freq > 평균 H_word.
    H_freq_ns_full        Natural Stories 빈도 (단어 표면형 = exp3 zipf와 같은 구두점 제거+소문자), 전체 타입
    H_freq_ns_valid       같은 빈도, 첫 subword에 클러스터 있는 단어만 재정규화 (H_word와 같은 조건)
    H_freq_corpus_full    학습 코퍼스 빈도 (counts 표 열 합), 전체 vocab
    H_freq_corpus_valid   같은 빈도, 클러스터 있는 단어만 재정규화. valid_w := total>0 이라 corpus_full과 정확히 같은 값
    H_freq_cluster_k      p̂(w)를 cluster(w)로 합산한 p̂(c)의 entropy (H_cluster_k의 빈도 기준 대응값)
    H_freq_rand*_s{seed}_k  같은 것을 각 random partition으로 (H_rand*_s{seed}_k의 대응값). randf는 cluster와 비슷해야 정상
"""

import csv
import json

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForMaskedLM, AutoTokenizer

import common as cm
from data.hidden import collate_mlm  # noqa: E402  (cm이 ROOT를 sys.path에 넣은 뒤 import)
from data.rt import token_words, word_table  # noqa: E402

DATASET = "naturalstories"  # data/hidden/<DATASET>/<HF_BACKBONE>/records.jsonl
K_GRID = [500, 1000, 2000, 4000, 8000, 16000]
MASKED = True  # True: 본 실험 ([MASK] 치환). False: unmasked sanity check (docstring 참고)
TOK_BS = 32  # 함께 토큰화하는 문장 수 (collate_mlm 한 번 = 문장 배치 하나, 그 안의 content 토큰마다 마스킹 복제 1행)
FWD_BS = 256  # 마스킹 복제를 한 번에 forward하는 행 수
EPS = 1e-12
TAG_MASK = "masked" if MASKED else "unmasked"
RAND_SEEDS = list(range(42, 52))  # random partition 통제의 permute seed 목록 (첫 seed 42 = 이전 단일 seed 버전과 동일)
RAND_FAMILIES = ("rand", "randf")  # plain permute / 빈도 층화 permute (docstring 참고)
N_FREQ_STRATA = 20  # randf: 코퍼스 빈도 순위로 나누는 층 수

# 문장 목록 --------------------------------------------------

cache_dir = cm.ROOT / "data" / "hidden" / DATASET / cm.HF_BACKBONE
records = [json.loads(line) for line in (cache_dir / "records.jsonl").open(encoding="utf-8")]
print(f"records <- {cache_dir / 'records.jsonl'}  {len(records):,} sentences")

# 모델 (fp32, 추출기와 같은 토큰화 설정) --------------------------------------------------

hf_id = cm.CONFIG["backbones"][cm.HF_BACKBONE]["hf_id"]
hcfg = {**cm.CONFIG["hidden"], **cm.CONFIG["backbones"][cm.HF_BACKBONE].get("hidden", {})}
tokenizer = AutoTokenizer.from_pretrained(hf_id)
model = AutoModelForMaskedLM.from_pretrained(hf_id).eval().to(cm.DEVICE)
encoder = model.base_model  # (C, L) -> (C, L, D)
head = model.cls if hasattr(model, "cls") else model.lm_head  # (C, D) -> (C, VOCAB). (C, L, VOCAB) logits는 실체화 안 함
assert model.get_output_embeddings().out_features == cm.VOCAB

# word -> cluster 매핑 --------------------------------------------------

cluster_ids = {}  # k -> (n_valid,) LongTensor, valid 단어 순서대로 그 단어의 클러스터 id
n_cluster = {}
valid_w = None
for k in K_GRID:
    counts = torch.load(cm.OUT_DIR / f"counts_{cm.BACKBONE}_k{k}_{cm.TAG}.pt", weights_only=True)  # (K, VOCAB)
    total = counts.sum(dim=0)  # (VOCAB,) 단어별 총 등장 (K와 무관)
    v = total > 0
    # 단어의 총 등장 횟수는 K와 무관하므로 클러스터가 있는 단어 집합도 K마다 같아야 한다
    if valid_w is None:
        valid_w, word_total = v, total
    assert torch.equal(word_total, total), f"word totals differ at K={k}"
    assert torch.equal(valid_w, v), f"valid word set differs at K={k}"
    cluster_ids[k] = counts.argmax(dim=0)[v].to(cm.DEVICE)  # hard: 단어당 클러스터 하나
    n_cluster[k] = counts.shape[0]  # nominal K (counts 표 크기에서 유추)
    del counts
valid_idx = valid_w.nonzero().squeeze(1).to(cm.DEVICE)  # (n_valid,) vocab id
valid_pos = torch.full((cm.VOCAB,), -1, dtype=torch.long)  # vocab id -> valid 순서 index (없으면 -1)
valid_pos[valid_idx.cpu()] = torch.arange(len(valid_idx))
valid_pos = valid_pos.to(cm.DEVICE)
print(f"membership (hard): 클러스터 있는 단어 {len(valid_idx):,} / {cm.VOCAB:,}")

# random partition 통제: 라벨 벡터를 단어 축에서 permute (클러스터별 단어 수 분포 보존, 의미 제거)
#   rand : 전체 permute.  randf: 코퍼스 빈도 순위 층 안에서만 permute (클러스터별 빈도 질량까지 근사 보존)
freq_order = torch.argsort(word_total[valid_w], descending=True, stable=True)  # valid 순서 index, 빈도 내림차순
strata = torch.tensor_split(freq_order, N_FREQ_STRATA)


def rand_perm(family, seed):
    gen = torch.Generator().manual_seed(seed)
    if family == "rand":
        return torch.randperm(len(valid_idx), generator=gen)
    perm = torch.empty(len(valid_idx), dtype=torch.long)
    for st in strata:
        perm[st] = st[torch.randperm(len(st), generator=gen)]  # 층 안에서만 섞음
    return perm


PARTITIONS = [f"{fam}_s{seed}" for fam in RAND_FAMILIES for seed in RAND_SEEDS]  # 열 이름용 태그
perms = {f"{fam}_s{seed}": rand_perm(fam, seed).to(cm.DEVICE) for fam in RAND_FAMILIES for seed in RAND_SEEDS}
rand_ids = {r: {k: cluster_ids[k][perm] for k in K_GRID} for r, perm in perms.items()}

# 토큰별 entropy --------------------------------------------------

out = {"sample_id": [], "token_pos": [], "target_id": [], "H_word_full": [], "H_word": [], "mass_dropped": [],
       "surp_word_full": [], "surp_word": []}
for k in K_GRID:
    out.update({f"H_cluster_k{k}": [], f"surp_cluster_k{k}": []})
    out.update({f"{name}_{r}_k{k}": [] for r in PARTITIONS for name in ("H", "surp")})


def entropy(p):
    return -(p * p.clamp_min(EPS).log()).sum(dim=-1)


def cluster_stats(qv, ids, n_k, tpos, rows):
    """qv (C, n_valid) -> p(c|x) (C, K)의 entropy와, 정답 토큰의 클러스터 surprisal (정답 없으면 NaN)."""
    p_c = torch.zeros(qv.shape[0], n_k, dtype=torch.float64, device=cm.DEVICE)
    p_c.index_add_(1, ids, qv)  # p(c|x) = Σ_{w: cluster(w)=c} q(w|x): 열 방향 index_add (VOCAB x K 원핫 실체화 없음)
    surp = -p_c[rows, ids[tpos.clamp_min(0)]].clamp_min(EPS).log()
    surp[tpos < 0] = float("nan")
    return entropy(p_c), surp

with torch.no_grad():
    for s in tqdm(range(0, len(records), TOK_BS), desc=f"entropy ({TAG_MASK})"):
        # 문장 배치 -> content 토큰마다 그 위치 하나만 [MASK]한 복제 (sum(M_i), L). 동시 마스킹 없음.
        batch = collate_mlm(records[s : s + TOK_BS], tokenizer, hcfg["max_length"])
        input_ids, attn = batch["input_ids"], batch["attention_mask"]
        pos, tgt = batch["token_pos"], batch["target_id"]
        if not MASKED:
            input_ids[torch.arange(len(pos)), pos] = tgt  # 마스크를 정답 토큰으로 되돌림 -- 모델이 답을 본다

        for f in range(0, input_ids.shape[0], FWD_BS):
            e = f + FWD_BS
            h = encoder(input_ids=input_ids[f:e].to(cm.DEVICE), attention_mask=attn[f:e].to(cm.DEVICE)).last_hidden_state
            rows = torch.arange(h.shape[0], device=cm.DEVICE)
            q = head(h[rows, pos[f:e].to(cm.DEVICE)]).double().softmax(dim=-1)  # (C, VOCAB) = BERT p(w|x), float64
            H_word_full = entropy(q)
            tgt_d = tgt[f:e].to(cm.DEVICE)
            tpos = valid_pos[tgt_d]  # 정답 토큰의 valid 순서 index (-1: 클러스터 없음)
            surp_word_full = -q[rows, tgt_d].clamp_min(EPS).log()

            qv = q[:, valid_idx]  # 클러스터 있는 단어만
            kept = qv.sum(dim=-1, keepdim=True)
            qv = qv / kept  # 같은 support 위에서 재정규화
            H_word = entropy(qv)
            surp_word = -qv[rows, tpos.clamp_min(0)].clamp_min(EPS).log()
            surp_word[tpos < 0] = float("nan")

            out["sample_id"].append(batch["sample_id"][f:e])
            out["token_pos"].append(pos[f:e])
            out["target_id"].append(tgt[f:e])
            out["H_word_full"].append(H_word_full.cpu())
            out["H_word"].append(H_word.cpu())
            out["mass_dropped"].append((1 - kept.squeeze(-1)).cpu())
            out["surp_word_full"].append(surp_word_full.cpu())
            out["surp_word"].append(surp_word.cpu())

            for k in K_GRID:
                H_cluster, surp_cluster = cluster_stats(qv, cluster_ids[k], n_cluster[k], tpos, rows)
                gap = (H_cluster - H_word).max().item()
                assert gap <= 1e-6, f"H_cluster > H_word by {gap:.3e} at K={k} (hard partition이면 불가능)"
                out[f"H_cluster_k{k}"].append(H_cluster.cpu())
                out[f"surp_cluster_k{k}"].append(surp_cluster.cpu())
                for r in PARTITIONS:
                    H_rand, surp_rand = cluster_stats(qv, rand_ids[r][k], n_cluster[k], tpos, rows)
                    out[f"H_{r}_k{k}"].append(H_rand.cpu())
                    out[f"surp_{r}_k{k}"].append(surp_rand.cpu())

out = {name: torch.cat(v) for name, v in out.items()}
n = out["sample_id"].shape[0]

# 토큰 grid 대조: 같은 dir의 hidden 캐시와 (sample_id, token_pos, target_id)가 row 단위로 같아야 한다
chunks = sorted(cache_dir.glob("chunk_*.pt"))
if chunks:
    parts = [torch.load(p, map_location="cpu", weights_only=True) for p in chunks]
    for name in ("sample_id", "token_pos", "target_id"):
        ref = torch.cat([d[name] for d in parts])
        assert torch.equal(out[name], ref), f"{name} differs from hidden cache ({cache_dir})"
    print(f"token grid == hidden cache ({len(chunks)} chunk(s), {n:,} rows) ✓")
else:
    print(f"(hidden 캐시 없음, token grid 대조 생략: {cache_dir})")

# H_freq: 문맥 없는 빈도 분포의 entropy (docstring 참고). 토큰별 값이 아닌 스칼라 -> CSV에 상수 열 ----------


def freq_entropy(cnt):
    p = cnt / cnt.sum()
    assert abs(p.sum().item() - 1) < 1e-9, f"확률 합 {p.sum().item()} != 1"
    return entropy(p).item()


# Natural Stories 단어: 토큰 grid -> 첫 subword -> 표면형 (exp3 zipf와 같은 정규화), valid = 첫 subword에 클러스터 있음
tok_df = pd.DataFrame({name: out[name].numpy() for name in ("sample_id", "token_pos", "target_id")})
tok_df = tok_df.merge(token_words(records, tokenizer, hcfg["max_length"]), on=["sample_id", "token_pos"], validate="one_to_one")
first = tok_df.sort_values(["sample_id", "token_pos"]).groupby(["sample_id", "word_idx"]).first().reset_index()
first = first.merge(word_table(records)[["sample_id", "word_idx", "word"]], on=["sample_id", "word_idx"], validate="one_to_one")
ns_word = first["word"].str.strip(cm._PUNCT).str.lower()
ns_valid = valid_w[torch.from_numpy(first["target_id"].to_numpy())].numpy()

H_freq = {}
H_freq["H_freq_ns_full"] = freq_entropy(torch.tensor(ns_word.value_counts().to_numpy(), dtype=torch.float64))
H_freq["H_freq_ns_valid"] = freq_entropy(torch.tensor(ns_word[ns_valid].value_counts().to_numpy(), dtype=torch.float64))
tot = word_total.double()
H_freq["H_freq_corpus_full"] = freq_entropy(tot)
H_freq["H_freq_corpus_valid"] = freq_entropy(tot[valid_w])
p_valid = (tot[valid_w] / tot[valid_w].sum()).to(cm.DEVICE)  # (n_valid,) valid 단어 순서 = cluster_ids 순서
for k in K_GRID:
    for name, ids in [("cluster", cluster_ids[k])] + [(r, rand_ids[r][k]) for r in PARTITIONS]:
        p_c = torch.zeros(n_cluster[k], dtype=torch.float64, device=cm.DEVICE).index_add_(0, ids, p_valid)
        H_freq[f"H_freq_{name}_k{k}"] = freq_entropy(p_c)
        assert H_freq[f"H_freq_{name}_k{k}"] <= H_freq["H_freq_corpus_valid"] + 1e-9, f"H_freq_{name}_k{k} > H_freq_corpus_valid"
print(f"H_freq: NS 단어 {len(first):,}개 (타입 {ns_word.nunique():,}, valid 아님 {int((~ns_valid).sum())}개), "
      f"코퍼스 총 등장 {int(tot.sum()):,}")

# CSV --------------------------------------------------

cm.OUT_DIR.mkdir(exist_ok=True)
out_path = cm.OUT_DIR / f"exp2_entropy_{DATASET}_{cm.BACKBONE}_{cm.TAG}_{TAG_MASK}.csv"
cols = ["sample_id", "token_pos", "target_id", "target_tok", "target_has_cluster", "H_word_full", "H_word", "mass_dropped",
        "surp_word_full", "surp_word"]
k_cols = [f"{name}_k{k}" for k in K_GRID for name in ("H_cluster", "surp_cluster")]
k_cols += [f"{name}_{r}_k{k}" for k in K_GRID for r in PARTITIONS for name in ("H", "surp")]
cols += k_cols + list(H_freq)
freq_row = [f"{v:.6f}" for v in H_freq.values()]  # 상수 열 (모든 행 동일)


def fmt(x):
    return "" if x != x else f"{x:.6f}"  # NaN -> 빈칸 (pandas가 NaN으로 읽음)

target_tok = tokenizer.convert_ids_to_tokens(out["target_id"].tolist())
target_has_cluster = valid_w[out["target_id"]]
with out_path.open("w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(cols)
    for i in range(n):
        row = [
            out["sample_id"][i].item(),
            out["token_pos"][i].item(),
            out["target_id"][i].item(),
            target_tok[i],
            int(target_has_cluster[i]),
            f"{out['H_word_full'][i]:.6f}",
            f"{out['H_word'][i]:.6f}",
            f"{out['mass_dropped'][i]:.6f}",
            f"{out['surp_word_full'][i]:.6f}",
            fmt(out["surp_word"][i].item()),
        ]
        row += [fmt(out[c][i].item()) for c in k_cols] + freq_row
        w.writerow(row)

# 요약 --------------------------------------------------

md = out["mass_dropped"]
qs = torch.tensor([0.5, 0.9, 0.99], dtype=md.dtype)  # quantile()은 q와 입력 dtype이 같아야 함 (md는 float64)
p50, p90, p99 = md.quantile(qs).tolist()
print(f"\nCSV -> {out_path}")
print(f"행 {n:,}개 (토큰), 타겟에 클러스터 있음 {int(target_has_cluster.sum()):,}개 "
      f"(없음 {n - int(target_has_cluster.sum()):,}개, 대부분 '##' piece)")
print(f"mass_dropped: 평균 {md.mean():.4f}  중앙값 {p50:.4f}  p90 {p90:.4f}  p99 {p99:.4f}  최대 {md.max():.4f}   "
      f">0.05: {(md > 0.05).float().mean():.1%}  >0.1: {(md > 0.1).float().mean():.1%}  >0.5: {(md > 0.5).float().mean():.1%}")
print(f"H_word_full 평균 {out['H_word_full'].mean():.4f}   H_word(valid support) 평균 {out['H_word'].mean():.4f}")
for k in K_GRID:
    hc = out[f"H_cluster_k{k}"]
    rand_means = {fam: torch.tensor([out[f"H_{fam}_s{sd}_k{k}"].mean() for sd in RAND_SEEDS]) for fam in RAND_FAMILIES}
    print(f"K={k:>6}  H_cluster 평균 {hc.mean():.4f}  (/log K = {hc.mean() / torch.log(torch.tensor(float(k))):.4f})   "
          f"H_word − H_cluster 평균 {(out['H_word'] - hc).mean():.4f}   최소 {(out['H_word'] - hc).min():.2e}   "
          + "   ".join(f"H_{fam} 평균 {m.mean():.4f} [{m.min():.4f}, {m.max():.4f}] ({len(RAND_SEEDS)} seeds)"
                       for fam, m in rand_means.items()))
sw = out["surp_word"]
print(f"surp_word_full 평균 {out['surp_word_full'].mean():.4f}   surp_word(valid) 평균 {sw[~sw.isnan()].mean():.4f}   "
      f"NaN {int(sw.isnan().sum())}개 (= 정답에 클러스터 없음)")

# H_freq는 문맥을 안 보므로 대응되는 문맥 있는 엔트로피의 평균보다 커야 정상
ref = {"H_freq_ns_full": "H_word_full", "H_freq_ns_valid": "H_word", "H_freq_corpus_full": "H_word_full", "H_freq_corpus_valid": "H_word"}
ref.update({f"H_freq_{name}_k{k}": f"H_{name}_k{k}" for k in K_GRID for name in ["cluster"] + PARTITIONS})
print("\nH_freq (문맥 없는 빈도 분포) vs 대응 exp2 평균 (random partition은 seed 평균 [min, max]):")
for c, r in ref.items():
    m = out[r].mean().item()
    if H_freq[c] <= m:
        print(f"  WARNING: {c} = {H_freq[c]:.4f} <= {r} 평균 {m:.4f} (문맥 없는 분포가 더 낮은 entropy)")
for c in ("H_freq_ns_full", "H_freq_ns_valid", "H_freq_corpus_full", "H_freq_corpus_valid"):
    print(f"  {c:<22} {H_freq[c]:.4f}   {ref[c]:<12} 평균 {out[ref[c]].mean():.4f}")
for k in K_GRID:
    line = f"  K={k:>6}  cluster {H_freq[f'H_freq_cluster_k{k}']:.4f} (H_cluster 평균 {out[f'H_cluster_k{k}'].mean():.4f})"
    for fam in RAND_FAMILIES:
        hf = torch.tensor([H_freq[f"H_freq_{fam}_s{sd}_k{k}"] for sd in RAND_SEEDS])
        line += f"   {fam} {hf.mean():.4f} [{hf.min():.4f}, {hf.max():.4f}]"
    print(line)
