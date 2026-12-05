#!/bin/bash -l
#SBATCH --job-name=coinco
#SBATCH --gres=gpu:1                 # GPU 한 장 (종류 무관: 4090 24GB 로도 llama3_8b / qwen2.5_7b 가 bf16 으로 들어간다)
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00              # 짧게 걸어 두면 다른 사람의 긴 작업 사이에 끼어들기 쉽다 (실제 계산은 모델당 십몇 분 예상)
#SBATCH --output=/home/sunwoolee/CAQE/logs/slurm/%x_%j.out

# 한 backbone 의 CoinCo ΔP 실험 (실험 1): 히든 추출 -> ΔP (시드 42, 1, 2, 3) -> 우위율 표·그림 -> lift 표·그림.
#   sbatch --job-name=coinco_gpt2_large --export=ALL,BB=gpt2_large slurm/coinco.sbatch
# 먼저 그 backbone 의 센트로이드가 있어야 한다 (playground/outputs/<bb>/cluster/, cluster_s1..3/).
# MLM 은 타겟 자리를 [MASK] 로 가린 히든, NTP 는 타겟 직전 자리의 히든을 쓴다 (playground/common.py word_hidden).
# 히든은 outputs/<bb>/coinco_hidden_<bb>_masked{,_neg}.pt 에 캐시되므로, 다시 돌리면 GPU 없이도 된다.

source /opt/conda/etc/profile.d/conda.sh   # 이 계정은 conda init 이 안 돼 있어 직접 불러온다
conda activate caqe
set -eo pipefail
cd /home/sunwoolee/CAQE/playground
export HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1
BB=${BB:?BB=<backbone> 을 넘겨야 한다}

run() { echo; echo "=== $(date '+%F %T')  $* bb=$BB ==="; python "$@" "bb=$BB"; }

echo "=== $(hostname)  GPU $CUDA_VISIBLE_DEVICES  backbone $BB ==="
run delta_p.py masked
for S in 1 2 3; do
    if [ -d "outputs/$BB/cluster_s$S" ]; then run delta_p.py masked seed=$S; fi
done
run coinco_win_rate.py
run coinco_lift.py
echo; echo "=== $(date '+%F %T')  done ==="
