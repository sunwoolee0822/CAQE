#!/bin/bash -l
#SBATCH --job-name=pg
#SBATCH --gres=gpu:pro6000:1         # RTX PRO 6000 한 장
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/home/sunwoolee/CAQE/logs/slurm/%x_%j.out

# 한 backbone 의 playground 전체 (단어 표 -> S_freq, S_llm -> 센트로이드, S_cluster -> LMM). 추출이 끝난 뒤에 돈다.
# 보통은 run_pipeline.sh 가 제출한다. 직접 낼 때:
#   sbatch --job-name=pg_roberta --export=ALL,BB=roberta slurm/playground.sbatch
# LMM=0 을 주면 마지막 LMM 단계를 건너뛴다 (--export=ALL,BB=roberta,LMM=0).
# VARIANTS: 센트로이드 변형 (기본 "l2r m1"; l2r = 모든 자리, m1 = 조각 하나인 단어만 = 확정 표).

source /opt/conda/etc/profile.d/conda.sh   # 이 계정은 conda init 이 안 돼 있어 직접 불러온다
conda activate caqe
set -eo pipefail
cd /home/sunwoolee/CAQE/playground
export HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1
export RHOME=$CONDA_PREFIX/lib/R   # Rscript 실행 파일에 옛 설치 경로가 박혀 있어 알려 줘야 한다 (LMM 단계의 pymer4 용)
VARIANTS=${VARIANTS:-"l2r m1"}

run() { echo; echo "=== $(date '+%F %T')  $* bb=$BB ==="; python "$@" "bb=$BB"; }

echo "=== $(hostname)  GPU $CUDA_VISIBLE_DEVICES  backbone $BB  variants $VARIANTS ==="
run words.py
run s_freq.py
run s_llm.py
for V in $VARIANTS; do
    run cluster_centroids.py "$V"
    run s_cluster.py "$V"
done
if [ "${LMM:-1}" = "1" ]; then   # LMM=0 이면 건너뜀 (R 이 안 뜨는 계정용)
    run lmm_baseline.py
    run lmm_swap.py
    run lmm_swap.py m1
else
    echo; echo "=== LMM=0: lmm_baseline.py, lmm_swap.py 건너뜀 ==="
fi
echo; echo "=== $(date '+%F %T')  done ==="
