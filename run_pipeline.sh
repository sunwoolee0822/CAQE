#!/bin/bash
# 한 backbone 의 전체 파이프라인을 Slurm 에 올린다 (storage 노드에서 실행):
#   hidden 추출 3개 (데이터셋마다 pro6000 한 장씩, 동시에)  ->  playground 1개 (추출이 모두 성공한 뒤 자동 시작)
#
#   ./run_pipeline.sh roberta                # 한 모델
#   ./run_pipeline.sh roberta modernbert     # 여러 모델 (GPU 3장이 차면 나머지는 PD 로 기다림)
#   VARIANTS="m1" ./run_pipeline.sh roberta  # 센트로이드 변형 고르기 (기본 "l2r m1")
#   LMM=0 ./run_pipeline.sh roberta          # LMM 단계 빼고 S_cluster 까지만
#
# 로그: logs/slurm/<작업이름>_<작업ID>.out    확인: squeue -u $USER    취소: scancel <작업ID>
# 이미 끝난 추출 (metadata.yaml 있음) 은 건너뛴다.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

[ $# -ge 1 ] || { echo "usage: $0 <backbone> [<backbone> ...]"; exit 1; }
mkdir -p logs/slurm

# LMM (lmm_*.py) 은 pymer4 -> R 을 쓴다. LMM=0 이면 그 단계를 빼고 S_cluster 까지만 돈다.
LMM=${LMM:-1}
if [ "$LMM" = "1" ] && ! RHOME=/opt/conda/envs/caqe/lib/R /opt/conda/envs/caqe/bin/python -c "import pymer4" >/dev/null 2>&1; then
    echo "경고: 이 계정에서 pymer4(R) 가 안 뜹니다. playground job 이 LMM 단계에서 실패합니다. LMM=0 ./run_pipeline.sh ... 로 빼고 돌릴 수 있습니다."
fi

for BB in "$@"; do
    # configs.yaml 의 기본 family: mlm 이면 mlm_l2r 로 뽑고, ntp 면 기본값 그대로 (폴더 이름은 playground/common.py cache_name 과 같은 규칙)
    DEFAULT=$(/opt/conda/envs/caqe/bin/python -c "import yaml, sys; print(yaml.safe_load(open('configs.yaml'))['backbones'][sys.argv[1]]['family'])" "$BB")
    if [ "$DEFAULT" = "ntp" ]; then FAMILY=""; CACHE="$BB"; else FAMILY="mlm_l2r"; CACHE="${BB}_mlm_l2r"; fi

    DEPS=""
    for DS in naturalstories gutenberg opensubtitles; do
        if [ -f "data/hidden/$DS/$CACHE/metadata.yaml" ]; then
            echo "[$BB] $DS: 이미 있음 (data/hidden/$DS/$CACHE), 건너뜀"
            continue
        fi
        JID=$(sbatch --parsable --job-name="hid_${BB}_${DS}" --export="ALL,DS=$DS,BB=$BB,FAMILY=$FAMILY" slurm/extract.sbatch </dev/null)
        echo "[$BB] $DS 추출: job $JID"
        DEPS="$DEPS:$JID"
    done

    JID=$(sbatch --parsable --job-name="pg_${BB}" ${DEPS:+--dependency=afterok$DEPS} --export="ALL,BB=$BB,LMM=$LMM${VARIANTS:+,VARIANTS=$VARIANTS}" slurm/playground.sbatch </dev/null)
    echo "[$BB] playground: job $JID${DEPS:+ (추출이 모두 성공하면 시작)}"
done

echo
squeue -u "$USER"
