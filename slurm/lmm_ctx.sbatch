#!/bin/bash -l
#SBATCH --job-name=lmmctx
#SBATCH --cpus-per-task=8            # GPU 없이 CPU 만 쓴다 (R lme4)
#SBATCH --mem=32G
#SBATCH --output=/home/sunwoolee/CAQE/logs/slurm/%x_%j.out

# 문맥 창 열을 넣어 교체 비교를 다시 낸다 (전체, m1). M* 는 그대로 쓰고, 이미 한 적합은 lmm/fits.jsonl 캐시에서 읽으므로 문맥 창 적합만 새로 돈다.
# slurm/ns_ctx.sbatch (s_cluster_ctxN.csv, s_llm_ctxN.csv) 와 그 backbone 의 lmm.sbatch 가 끝난 뒤에 돈다.
#   sbatch --job-name=lmmctx_bert --export=ALL,BB=bert slurm/lmm_ctx.sbatch

source /opt/conda/etc/profile.d/conda.sh
conda activate caqe
set -eo pipefail
cd /home/sunwoolee/CAQE/playground
export PYTHONUNBUFFERED=1
export RHOME=$CONDA_PREFIX/lib/R   # Rscript 실행 파일에 옛 설치 경로가 박혀 있어 알려 줘야 한다
BB=${BB:?BB=<backbone> 을 넘겨야 한다}

echo "=== $(hostname)  backbone $BB ==="
for N in 256 512; do [ -f "outputs/$BB/s_cluster_ctx$N.csv" ] && [ -f "outputs/$BB/s_llm_ctx$N.csv" ] || { echo "outputs/$BB 에 문맥 창 $N 파일이 없다 (slurm/ns_ctx.sbatch 먼저)"; exit 1; }; done
# 캐시는 식 문자열로만 찾는다. 문맥 창 열은 값이 바뀌었을 수 있으니 (예전 bert 는 NS 에 문맥을 안 붙인 값이었다) 그 적합은 지우고 다시 한다.
python - "outputs/$BB/lmm/fits.jsonl" <<'PY'
import json, sys
p = sys.argv[1]
lines = open(p).read().splitlines()
keep = [l for l in lines if "_ctx" not in json.loads(l)["fixed"]]
open(p, "w").write("\n".join(keep) + ("\n" if keep else ""))
print(f"fits 캐시: {len(lines)} 줄 중 문맥 창 적합 {len(lines) - len(keep)} 줄 지움")
PY
echo; echo "=== $(date '+%F %T')  lmm_swap.py bb=$BB ==="
python lmm_swap.py "bb=$BB"
echo; echo "=== $(date '+%F %T')  lmm_swap.py m1 bb=$BB ==="
python lmm_swap.py m1 "bb=$BB"
echo; echo "=== $(date '+%F %T')  done ==="
