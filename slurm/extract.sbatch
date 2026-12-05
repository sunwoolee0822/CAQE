#!/bin/bash -l
#SBATCH --job-name=hid
#SBATCH --gres=gpu:pro6000:1         # RTX PRO 6000 한 장 (hail-pro6000-3way 의 0,1,2 중 빈 것을 Slurm 이 고름; job 안에서는 cuda:0)
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/home/sunwoolee/CAQE/logs/slurm/%x_%j.out

# hidden 추출 하나 (데이터셋 × backbone). 보통은 run_pipeline.sh 가 제출한다. 직접 낼 때:
#   sbatch --job-name=hid_roberta_gutenberg --export=ALL,DS=gutenberg,BB=roberta,FAMILY=mlm_l2r slurm/extract.sbatch
# FAMILY 를 비우면 configs.yaml 의 기본 family (opt, llama 는 ntp).

source /opt/conda/etc/profile.d/conda.sh   # 이 계정은 conda init 이 안 돼 있어 직접 불러온다
conda activate caqe
set -eo pipefail
cd /home/sunwoolee/CAQE
export HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1   # XET: ModernBERT 가중치 다운로드가 0바이트에서 멈추던 것 회피

echo "=== $(date '+%F %T')  $(hostname)  GPU $CUDA_VISIBLE_DEVICES  run_llm $DS $BB ${FAMILY:-(default family)} ==="
python main.py run_llm "$DS" "$BB" ${FAMILY:+--family "$FAMILY"}
echo "=== $(date '+%F %T')  done ==="
