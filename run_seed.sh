#!/bin/bash
# 시드 안정성 검사를 Slurm 에 올린다 (backbone 마다 작업 2개):
#   seed_<bb>     GPU: 시드 1,2,3 으로 센트로이드 다시 학습 + S_cluster (l2r, m1; K 500~16000 여섯 개)
#   lmmseed_<bb>  CPU: 시드별 ΔBIC vs freq -> playground/outputs/<bb>/lmm/seed_m1.csv   (앞 작업이 성공하면 시작)
#
#   ./run_seed.sh roberta modernbert
# ./run_pipeline.sh <bb> 가 LMM 까지 끝나 있어야 한다. 아직 돌고 있으면 (pg_<bb> 작업이 큐에 있으면) 그 작업이 성공한 뒤 자동으로 시작한다.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

[ $# -ge 1 ] || { echo "usage: $0 <backbone> [<backbone> ...]"; exit 1; }
mkdir -p logs/slurm

for BB in "$@"; do
    OUT=playground/outputs/$BB/
    PG=$(squeue -u "$USER" -h -n "pg_${BB}" -o "%i" | head -1)   # 이 backbone 의 파이프라인(playground+LMM)이 아직 돌거나 대기 중이면 그 뒤에 붙인다
    if [ -n "$PG" ]; then
        DEP="--dependency=afterok:$PG"
    else
        DEP=""
        for F in s_cluster.csv s_cluster_m1.csv lmm/baseline_mstar.txt; do
            [ -f "$OUT$F" ] || { echo "[$BB] $OUT$F 가 없습니다. 먼저 ./run_pipeline.sh $BB 를 끝내세요. 건너뜀"; continue 2; }
        done
    fi
    J1=$(sbatch --parsable --job-name="seed_${BB}" $DEP --export="ALL,BB=$BB" slurm/seed.sbatch </dev/null)
    J2=$(sbatch --parsable --job-name="lmmseed_${BB}" --dependency="afterok:$J1" --export="ALL,BB=$BB" slurm/lmm_seed.sbatch </dev/null)
    echo "[$BB] 센트로이드+S_cluster: job $J1${PG:+ (pg_${BB} job $PG 이 성공하면 시작)}   LMM: job $J2 (앞 작업이 성공하면 시작)"
done

echo
squeue -u "$USER"
