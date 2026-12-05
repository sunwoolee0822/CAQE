#!/bin/bash -l
#SBATCH --job-name=lmm
#SBATCH --cpus-per-task=8            # GPU 없이 CPU 만 쓴다 (R lme4)
#SBATCH --mem=64G
#SBATCH --output=/home/sunwoolee/CAQE/logs/slurm/%x_%j.out

# 한 backbone 의 LMM (M* 선택 -> swap 비교 전체 -> swap 비교 m1 = 확정 표). playground job 이 끝난 뒤에 돈다.
# 보통은 run_lmm.sh 가 제출한다. 직접 낼 때:
#   sbatch --job-name=lmm_roberta --export=ALL,BB=roberta slurm/lmm.sbatch

source /opt/conda/etc/profile.d/conda.sh   # 이 계정은 conda init 이 안 돼 있어 직접 불러온다
conda activate caqe
set -eo pipefail
cd /home/sunwoolee/CAQE/playground
export PYTHONUNBUFFERED=1
export RHOME=$CONDA_PREFIX/lib/R   # Rscript 실행 파일에 옛 설치 경로(/home/hail/...)가 박혀 있어 알려 줘야 한다 (없으면 pymer4 import 실패)

run() { echo; echo "=== $(date '+%F %T')  $* bb=$BB ==="; python "$@" "bb=$BB"; }

echo "=== $(hostname)  backbone $BB ==="
run lmm_baseline.py
run lmm_swap.py
run lmm_swap.py m1
echo; echo "=== $(date '+%F %T')  done ==="
