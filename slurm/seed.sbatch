#!/bin/bash -l
#SBATCH --job-name=seed
#SBATCH --gres=gpu:pro6000:1         # RTX PRO 6000 한 장
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/home/sunwoolee/CAQE/logs/slurm/%x_%j.out

# 시드 안정성 검사의 GPU 부분: 시드마다 센트로이드를 다시 학습하고 (l2r, m1 두 변형; K 는 KS) S_cluster 를 만든다.
#   -> outputs/<bb>/cluster{,_m1}_s<N>/, s_cluster{,_m1}_s<N>.csv      이어서 slurm/lmm_seed.sbatch 가 LMM 을 돌린다.
# 보통은 run_seed.sh 가 제출한다. 직접 낼 때:
#   sbatch --job-name=seed_roberta --export=ALL,BB=roberta slurm/seed.sbatch
# SEEDS (기본 "1 2 3"), KS (기본 500~16000 여섯 개) 는 lmm_seed.py 의 SEEDS, K_GRID 와 맞춘 값이다.

source /opt/conda/etc/profile.d/conda.sh   # 이 계정은 conda init 이 안 돼 있어 직접 불러온다
conda activate caqe
set -eo pipefail
cd /home/sunwoolee/CAQE/playground
export HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1
SEEDS=${SEEDS:-"1 2 3"}
KS=${KS:-500,1000,2000,4000,8000,16000}

run() { echo; echo "=== $(date '+%F %T')  $* bb=$BB ==="; python "$@" "bb=$BB"; }

echo "=== $(hostname)  GPU $CUDA_VISIBLE_DEVICES  backbone $BB  seeds $SEEDS  K $KS ==="
for S in $SEEDS; do
    for V in l2r m1; do
        run cluster_centroids.py "$V" "seed=$S" "k=$KS"
        run s_cluster.py "$V" "seed=$S" "k=$KS"
    done
done
echo; echo "=== $(date '+%F %T')  done ==="
