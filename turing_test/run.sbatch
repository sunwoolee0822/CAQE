#!/bin/bash -l
#SBATCH --job-name=tt
#SBATCH --gres=gpu:1                 # GPU 한 장 (종류 무관; 고르려면 sbatch --gres=gpu:4090:1 또는 gpu:pro6000:1)
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/home/sunwoolee/CAQE/logs/slurm/%x_%j.out

# 한 backbone 으로 튜링 테스트 발화의 S_freq / S_llm / S_cluster 를 내고 분석까지 돈다 (playground 와 같은 정의, 같은 G+OS 센트로이드·빈도표).
#   sbatch --job-name=tt_bert --export=ALL,BB=bert turing_test/run.sbatch                              # 문맥 없음 + 256 + 512, 시드 42 1 2 3
#   sbatch --job-name=tt_bert --export=ALL,BB=bert,CTXS="none",SEEDS="42" turing_test/run.sbatch       # 문맥 없음, 기본 시드만
# 먼저 그 backbone 의 playground 가 끝나 있어야 한다 (playground/outputs/<bb>/s_freq_counts.pt, cluster/, cluster_m1/; ctx 는 cluster_ctxN/; 시드 N 은 같은 이름에 _sN).
# CTXS  : 돌릴 문맥 설정. none = 발화 하나만, 256 / 512 = 같은 대화의 앞 발화를 그 토큰 수 창까지.
# SEEDS : K-means 시드. 42 가 기본 센트로이드이고 먼저 돌아야 한다 (S_freq, S_llm 과 hidden 캐시를 만든다). 다른 시드는 S_cluster 만 다시 낸다. 센트로이드 폴더가 없는 시드는 건너뛴다.

source /opt/conda/etc/profile.d/conda.sh   # 이 계정은 conda init 이 안 돼 있어 직접 불러온다
conda activate caqe
set -eo pipefail
cd /home/sunwoolee/CAQE/turing_test
export HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1
BB=${BB:-bert}
CTXS=${CTXS:-"none 256 512"}
SEEDS=${SEEDS:-"42 1 2 3"}
PG=/home/sunwoolee/CAQE/playground/outputs/$BB

run() { echo; echo "=== $(date '+%F %T')  $* bb=$BB ==="; python "$@" "bb=$BB"; }

echo "=== $(hostname)  GPU $CUDA_VISIBLE_DEVICES  backbone $BB  ctx $CTXS  seeds $SEEDS ==="
run 01_preprocess.py
for C in $CTXS; do
    if [ "$C" = "none" ]; then ARG=""; CENT=cluster; else ARG="ctx=$C"; CENT=cluster_ctx$C; fi
    for S in $SEEDS; do
        if [ "$S" = "42" ]; then
            SARG=""
            run 02_compute.py $ARG
        else
            SARG="seed=$S"
            if [ ! -d "$PG/${CENT}_s$S" ]; then echo "건너뜀: $PG/${CENT}_s$S 없음"; continue; fi
            run 02_compute.py $ARG $SARG only=cluster
        fi
        run 03_analyze.py $ARG $SARG
        run 03_analyze.py $ARG $SARG stat=sum
        if [ "$C" = "none" ] && { [ "$S" = "42" ] || [ -d "$PG/cluster_m1_s$S" ]; }; then run 04_ib_trajectory.py $SARG; fi   # IB 궤적은 문맥 없는 캐시에서만 (m1 센트로이드)
    done
done
echo; echo "=== $(date '+%F %T')  done ==="
