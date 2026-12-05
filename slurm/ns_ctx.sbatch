#!/bin/bash -l
#SBATCH --job-name=nsctx
#SBATCH --gres=gpu:1                 # GPU 한 장 (종류 무관)
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/home/sunwoolee/CAQE/logs/slurm/%x_%j.out

# 한 backbone 의 Natural Stories 문맥 창(256, 512) 정보량: 문맥을 붙인 히든 추출 -> S_cluster_ctxN, S_llm_ctxN.
#   sbatch --job-name=nsctx_bert --export=ALL,BB=bert slurm/ns_ctx.sbatch
# 먼저 있어야 하는 것: data/jsonl/naturalstories_ctx.jsonl (playground/ctx_records.py ns), playground/outputs/<bb>/cluster_ctx{256,512}/, words.csv, s_llm.csv
# 문맥은 같은 스토리의 앞뒤 문장이다. MLM 은 앞뒤 반반, NTP 는 앞만 (센트로이드를 만든 G+OS 와 같은 규칙: data/hidden.py _ctx_batch).
# 이어서 slurm/lmm_ctx.sbatch 가 교체 비교에 문맥 창 열을 넣는다.

source /opt/conda/etc/profile.d/conda.sh   # 이 계정은 conda init 이 안 돼 있어 직접 불러온다
conda activate caqe
set -eo pipefail
export HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1
BB=${BB:?BB=<backbone> 을 넘겨야 한다}
cd /home/sunwoolee/CAQE
PFX=$(python -c "import yaml; print('ntp' if yaml.safe_load(open('configs.yaml'))['backbones']['$BB']['family'] == 'ntp' else 'mlm_l2r')")

echo "=== $(hostname)  GPU $CUDA_VISIBLE_DEVICES  backbone $BB  family ${PFX}_ctx{256,512} ==="
for N in 256 512; do
    echo; echo "=== $(date '+%F %T')  run_llm naturalstories $BB ${PFX}_ctx$N ==="
    python main.py run_llm naturalstories "$BB" --family "${PFX}_ctx$N"
done
cd playground
echo; echo "=== $(date '+%F %T')  s_llm.py cache bb=$BB (검산) ==="
python s_llm.py cache "bb=$BB"
for N in 256 512; do
    echo; echo "=== $(date '+%F %T')  s_cluster.py ctx$N bb=$BB ==="
    python s_cluster.py "ctx$N" "bb=$BB"
    echo; echo "=== $(date '+%F %T')  s_llm.py ctx$N bb=$BB ==="
    python s_llm.py "ctx$N" "bb=$BB"
done
echo; echo "=== $(date '+%F %T')  done ==="
