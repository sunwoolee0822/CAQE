#!/bin/bash -l
#SBATCH --job-name=ctxseed
#SBATCH --gres=gpu:pro6000:1         # RTX PRO 6000 한 장
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/home/sunwoolee/CAQE/logs/slurm/%x_%j.out

# 한 backbone 의 문맥 창 센트로이드를 시드 1, 2, 3 으로 다시 만든다 (playground/outputs/<bb>/cluster_ctx<N>_s<S>/). G+OS ctx 히든 캐시가 있어야 한다.
# 보통은 run_ctx.sh 가 제출한다. 직접 낼 때:
#   sbatch --job-name=ctxcl_roberta --export=ALL,BB=roberta,CTXS="256" slurm/ctx_centroids.sbatch

source /opt/conda/etc/profile.d/conda.sh   # 이 계정은 conda init 이 안 돼 있어 직접 불러온다
conda activate caqe
set -eo pipefail
cd /home/sunwoolee/CAQE/playground
export HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1
CTXS=${CTXS:-"256 512"}
SEEDS=${SEEDS:-"1 2 3"}

echo "=== $(hostname)  GPU $CUDA_VISIBLE_DEVICES  backbone $BB  ctx $CTXS  seeds $SEEDS ==="
for N in $CTXS; do for S in $SEEDS; do   # 문맥 창을 바깥에: 같은 히든 캐시를 시드 3개가 이어서 읽어야 두 번째부터 디스크를 다시 안 읽는다
    [ -f "outputs/$BB/cluster_ctx${N}_s$S/counts_k16000.pt" ] && { echo "skip ctx$N seed=$S (있음)"; continue; }
    echo; echo "=== $(date '+%F %T')  cluster_centroids.py ctx$N seed=$S bb=$BB ==="
    python cluster_centroids.py "ctx$N" "seed=$S" "bb=$BB"
done; done
echo; echo "=== $(date '+%F %T')  done ==="
