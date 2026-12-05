#!/bin/bash -l
#SBATCH --job-name=lmmseed
#SBATCH --cpus-per-task=8            # GPU 없이 CPU 만 쓴다 (R lme4)
#SBATCH --mem=64G
#SBATCH --output=/home/sunwoolee/CAQE/logs/slurm/%x_%j.out

# 시드 안정성 검사의 LMM 부분: 시드별 S_cluster 를 M* 의 freq 자리에 끼워 ΔBIC vs freq 를 낸다 -> outputs/<bb>/lmm/seed_m1.csv
# slurm/seed.sbatch 가 끝난 뒤에 돈다. 보통은 run_seed.sh 가 제출한다.

source /opt/conda/etc/profile.d/conda.sh
conda activate caqe
set -eo pipefail
cd /home/sunwoolee/CAQE/playground
export PYTHONUNBUFFERED=1
export RHOME=$CONDA_PREFIX/lib/R   # Rscript 실행 파일에 옛 설치 경로가 박혀 있어 알려 줘야 한다

echo "=== $(hostname)  backbone $BB ==="
echo; echo "=== $(date '+%F %T')  lmm_seed.py bb=$BB ==="
python lmm_seed.py "bb=$BB" ${ALPHA:+a=$ALPHA} ${MODE}   # MODE=ctx 로 넘기면 문맥 창 센트로이드의 시드 검사 -> seed_m1_ctx.csv;   # ALPHA=0.01 로 넘기면 add-α 0.01 열로 -> seed_m1_a0.01.csv
echo; echo "=== $(date '+%F %T')  done ==="
