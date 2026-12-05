#!/bin/bash
# LMM 만 Slurm 에 올린다 (backbone 마다 CPU 작업 하나; GPU 안 씀). playground 까지 끝난 backbone 에 쓴다.
#   ./run_lmm.sh roberta
#   ./run_lmm.sh roberta modernbert opt
# 로그: logs/slurm/lmm_<backbone>_<작업ID>.out    결과: playground/outputs/<backbone>/lmm/
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
[ $# -ge 1 ] || { echo "usage: $0 <backbone> [<backbone> ...]"; exit 1; }
mkdir -p logs/slurm
for BB in "$@"; do
    OUT=playground/outputs/$BB/
    for F in words.csv s_freq.csv s_llm.csv s_cluster.csv s_cluster_m1.csv; do
        [ -f "$OUT$F" ] || { echo "[$BB] $OUT$F 가 없습니다. 먼저 ./run_pipeline.sh $BB 로 playground 까지 돌리세요. 건너뜀"; continue 2; }
    done
    JID=$(sbatch --parsable --job-name="lmm_${BB}" --export="ALL,BB=$BB" slurm/lmm.sbatch </dev/null)
    echo "[$BB] LMM: job $JID"
done
echo
squeue -u "$USER"
