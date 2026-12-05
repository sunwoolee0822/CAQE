#!/bin/bash
# 내 Slurm 작업 전부를 한 화면에: 실행 중인 작업마다 GPU 번호·사용률·메모리·로그 마지막 줄, 그 아래 대기 중인 작업.
#   ./gpus.sh        2초마다 새로 고침 (Ctrl+C 로 닫기; 작업에는 영향 없음)
#   ./gpus.sh once   한 번만 출력
# 프로젝트와 무관: 로그 위치는 Slurm 에 물어서 (StdOut) 찾으므로 어느 폴더에서 어떤 작업을 올렸든 쓸 수 있다.
if [ "${1:-}" != "once" ]; then exec watch -t -n 2 "$(readlink -f "$0")" once; fi

echo "$(date '+%F %T')   내 Slurm 작업 ($USER)"
echo
echo "JOB   이름                         GPU         경과     사용률  메모리  로그 마지막 줄"
RUNNING=$(squeue -u "$USER" -h -t R -o "%i|%j|%M|%N" | sort -n)
[ -n "$RUNNING" ] || echo "(실행 중인 작업 없음)"
while IFS='|' read -r JID NAME ELAPSED NODE; do
    [ -n "$JID" ] || continue
    NODE=${NODE#hail-}; NODE=${NODE%-3way}   # hail-pro6000-3way -> pro6000
    INFO=$(scontrol show job -d "$JID")
    IDX=$(echo "$INFO" | grep -o "IDX:[0-9,-]*" | head -1 | cut -d: -f2)
    LOG=$(echo "$INFO" | sed -n 's/^ *StdOut=//p')
    # GPU 를 여러 장 받은 작업은 장마다 한 줄씩 나오므로 "92/88%" 처럼 / 로 잇는다
    STAT=$(timeout 10 srun --jobid="$JID" --overlap -n 1 nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null </dev/null)
    UTIL=$(echo "$STAT" | awk -F', *' 'NF==2{printf "%s%s", s, $1; s="/"}'); USED=$(echo "$STAT" | awk -F', *' 'NF==2{printf "%s%.0fG", s, $2/1024; s="/"}')
    LAST=$(tail -c 2000 "$LOG" 2>/dev/null | tr '\r' '\n' | grep -av '^\s*$' | tail -1)
    # 진행 막대 줄이면 "40%  6250/15625  남은 12:23" 로 줄이고, 아니면 화면 폭에 맞춰 자른다 (줄바꿈 방지)
    PROG=$(echo "$LAST" | sed -nE 's/.* ([0-9]+%)\|[^|]*\| *([0-9]+\/[0-9]+) \[[^<]*<([0-9:?]+).*/\1  \2  남은 \3/p')
    if [ -n "$PROG" ]; then LAST="$PROG"; else W=$(( ${COLUMNS:-100} - 72 )); [ "$W" -lt 10 ] && W=10; LAST=$(echo "$LAST" | cut -c1-"$W"); fi
    if [ -z "$IDX" ]; then GPU="$NODE(CPU)"; UTIL="-"; USED="-"; else GPU="$NODE:$IDX"; UTIL="${UTIL:-?}%"; fi   # GPU 를 안 받은 작업 (LMM 등)
    printf "%-5s %-28s %-11s %-8s %-7s %-7s %s\n" "$JID" "$NAME" "$GPU" "$ELAPSED" "$UTIL" "${USED:-?}" "$LAST"
done <<< "$RUNNING"

echo
echo "대기 중:"
squeue -u "$USER" -h -t PD -o "%i|%j|%R" | sort -n | while IFS='|' read -r JID NAME WHY; do
    case "$WHY" in
        "(Dependency)") WHY="앞 작업이 끝나길 기다림" ;;
        "(Resources)") WHY="자리 기다림" ;;
        "(None)") WHY="곧 시작" ;;
        "(Priority)") WHY="자리 기다림 (앞에 줄 있음)" ;;
        "(DependencyNeverSatisfied)") WHY="앞 작업이 실패해서 시작 못 함 -> scancel $JID 로 지우기" ;;
    esac
    printf "%-5s %-28s %s\n" "$JID" "$NAME" "$WHY"
done
[ -n "$(squeue -u "$USER" -h -t PD)" ] || echo "  (없음)"
