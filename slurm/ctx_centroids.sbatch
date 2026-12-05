#!/bin/bash -l
#SBATCH --job-name=ctxcl
#SBATCH --gres=gpu:pro6000:1         # RTX PRO 6000 한 장
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/home/sunwoolee/CAQE/logs/slurm/%x_%j.out

# 한 backbone 의 문맥 창 센트로이드 + 카운트 표 (playground/outputs/<bb>/cluster_ctx<N>/). G+OS ctx 추출이 끝난 뒤에 돈다.
# 보통은 run_ctx.sh 가 제출한다. 직접 낼 때:
#   sbatch --job-name=ctxcl_roberta --export=ALL,BB=roberta,CTXS="256" slurm/ctx_centroids.sbatch

source /opt/conda/etc/profile.d/conda.sh   # 이 계정은 conda init 이 안 돼 있어 직접 불러온다
conda activate caqe
set -eo pipefail
cd /home/sunwoolee/CAQE/playground
export HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1
CTXS=${CTXS:-"256"}

echo "=== $(hostname)  GPU $CUDA_VISIBLE_DEVICES  backbone $BB  ctx $CTXS ==="
for N in $CTXS; do
    echo; echo "=== $(date '+%F %T')  cluster_centroids.py ctx$N bb=$BB ==="
    python cluster_centroids.py "ctx$N" "bb=$BB"
done
echo; echo "=== $(date '+%F %T')  done ==="
