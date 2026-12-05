#!/bin/bash
# 문맥 창 센트로이드를 backbone 마다 만든다 (storage 노드에서 실행):
#   G+OS ctx 히든 추출 2개 (gutenberg, opensubtitles)  ->  센트로이드 + 카운트 표 (추출이 모두 성공한 뒤 자동 시작)
#   결과: data/hidden/<ds>/<bb>_mlm_l2r_ctx<N> 또는 <bb>_ntp_ctx<N>,  playground/outputs/<bb>/cluster_ctx<N>/
#
#   ./run_ctx.sh roberta                      # 한 모델, 창 256
#   ./run_ctx.sh roberta modernbert opt       # 여러 모델 (GPU 가 차면 나머지는 PD 로 기다림)
#   CTXS="256 512" ./run_ctx.sh roberta       # 창 크기 고르기 (기본 "256")
#   DRY=1 ./run_ctx.sh roberta                # 제출하지 않고 무엇을 낼지만 출력
#
# family: MLM 은 mlm_l2r_ctx<N> (좌우 문맥), causal LM 은 ntp_ctx<N> (왼쪽 문맥만). 입력은 data/jsonl/<ds>_ctx.jsonl (playground/ctx_records.py).
# 이미 끝난 추출 (metadata.yaml 있음) 과 이미 있는 센트로이드 (summary.json 있음) 는 건너뛴다.
# 로그: logs/slurm/<작업이름>_<작업ID>.out    확인: ./gpus.sh    취소: scancel <작업ID>
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

[ $# -ge 1 ] || { echo "usage: $0 <backbone> [<backbone> ...]"; exit 1; }
mkdir -p logs/slurm
CTXS=${CTXS:-"256"}
DRY=${DRY:-0}
PY=/opt/conda/envs/caqe/bin/python

for DS in gutenberg opensubtitles; do
    [ -f "data/jsonl/${DS}_ctx.jsonl" ] || { echo "data/jsonl/${DS}_ctx.jsonl 가 없습니다. 먼저 playground 에서 python ctx_records.py"; exit 1; }
done

submit() {  # 제출하고 작업 ID 를 찍는다. DRY=1 이면 명령만 보여 주고 가짜 ID
    if [ "$DRY" = "1" ]; then echo "  (dry) sbatch $*" >&2; echo "DRY"; else sbatch --parsable "$@" </dev/null; fi
}

for BB in "$@"; do
    KIND=$($PY -c "import yaml, sys; print(yaml.safe_load(open('configs.yaml'))['backbones'][sys.argv[1]]['family'])" "$BB")
    DEPS=""; TODO=""
    for N in $CTXS; do
        if [ "$KIND" = "ntp" ]; then FAMILY="ntp_ctx$N"; else FAMILY="mlm_l2r_ctx$N"; fi
        CACHE="${BB}_${FAMILY}"
        if [ -f "playground/outputs/$BB/cluster_ctx$N/summary.json" ]; then
            echo "[$BB] ctx$N: 센트로이드 이미 있음 (playground/outputs/$BB/cluster_ctx$N), 건너뜀"
            continue
        fi
        TODO="$TODO $N"
        for DS in gutenberg opensubtitles; do
            if [ -f "data/hidden/$DS/$CACHE/metadata.yaml" ]; then
                echo "[$BB] ctx$N $DS: 추출 이미 있음 (data/hidden/$DS/$CACHE), 건너뜀"
                continue
            fi
            JID=$(submit --job-name="hid_${BB}_${DS}_ctx$N" --export="ALL,DS=$DS,BB=$BB,FAMILY=$FAMILY" slurm/extract.sbatch)
            echo "[$BB] ctx$N $DS 추출 ($FAMILY): job $JID"
            [ "$DRY" = "1" ] || DEPS="$DEPS:$JID"
        done
    done
    [ -n "$TODO" ] || continue
    JID=$(submit --job-name="ctxcl_${BB}" ${DEPS:+--dependency=afterok$DEPS} --export="ALL,BB=$BB,CTXS=${TODO# }" slurm/ctx_centroids.sbatch)
    TODO=${TODO# }; echo "[$BB] 센트로이드 ctx${TODO// /, ctx}: job $JID${DEPS:+ (추출이 모두 성공하면 시작)}"
done

echo
[ "$DRY" = "1" ] || squeue -u "$USER"
