#!/bin/bash -l
#SBATCH --job-name=lmmsmooth
#SBATCH --cpus-per-task=8            # GPU 없이 CPU 만 쓴다 (R lme4)
#SBATCH --mem=64G
#SBATCH --output=/home/sunwoolee/CAQE/logs/slurm/%x_%j.out

# 스무딩 점검 (bert 에서만 돌렸다): S_freq 스무딩 유무, α 를 맞췄을 때의 ΔBIC 민감도 -> outputs/<bb>/lmm/smooth_raw.csv, smooth_alpha.csv
# lmm.sbatch (M* 선택) 가 끝난 뒤에 돈다.   sbatch --job-name=lmmsmooth_bert --export=ALL,BB=bert slurm/lmm_smooth.sbatch

source /opt/conda/etc/profile.d/conda.sh
conda activate caqe
set -eo pipefail
cd /home/sunwoolee/CAQE/playground
export PYTHONUNBUFFERED=1
export RHOME=$CONDA_PREFIX/lib/R   # Rscript 실행 파일에 옛 설치 경로가 박혀 있어 알려 줘야 한다

echo "=== $(hostname)  backbone $BB ==="
echo; echo "=== $(date '+%F %T')  lmm_smooth.py bb=$BB ==="
python lmm_smooth.py "bb=$BB"
echo; echo "=== $(date '+%F %T')  done ==="
