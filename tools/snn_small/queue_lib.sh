# 공통: GPU 여유 확인, 한 번에 1개, OOM 재시도 2번까지, 낮은 우선순위 (다른 세션 보호). source 해서 쓴다.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export MUJOCO_GL=egl TORCH_HOME=$PWD/runs/torch_cache MPLCONFIGDIR=$PWD/runs/matplotlib_cache SJ_LIF_CUDA_IMPLEMENTATION=torch
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
NEED_MIB=${NEED_MIB:-4500}     # 상한 3.2 GB + CUDA context/EGL 여유
CAP=3.2
PY=".venv/bin/python"
NICE="nice -n 10 ionice -c2 -n7"
R=runs/small
mkdir -p $R
log() { echo "[$(date '+%F %T')] $*" | tee -a $R/queue.log; }
OOM_RE="out of memory|CUDNN_STATUS_INTERNAL_ERROR|CUDNN_STATUS_ALLOC|CUBLAS_STATUS_ALLOC|CUDA error: out of memory"

wait_gpu() {   # 여유가 NEED_MIB 이상이 될 때까지 최대 60분
  for i in $(seq 1 120); do
    read used total < <(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | head -1 | tr -d ',')
    free=$((total - used))
    if [ "$free" -ge "$NEED_MIB" ]; then log "GPU free ${free} MiB (used ${used}/${total})"; return 0; fi
    [ $((i % 10)) -eq 1 ] && log "GPU free ${free} MiB < ${NEED_MIB}, 기다림"
    sleep 30
  done
  return 1
}

# run_job 이름 완료파일 로그 -- 명령...   (완료파일이 있으면 건너뜀. OOM이면 cleanup_cmd 후 재시도)
run_job() {
  name=$1; done_file=$2; logf=$3; shift 3; [ "$1" = "--" ] && shift
  if [ -e "$done_file" ]; then log "$name: cached"; return 0; fi
  for attempt in 0 1 2; do
    wait_gpu || { log "$name: GPU 여유 없음 (60분)"; return 1; }
    log "$name: start (attempt $attempt)"
    $NICE $PY tools/snn_small/capped.py $CAP "$@" > "$logf" 2>&1
    if [ -e "$done_file" ]; then log "$name: done | $(tail -n 1 "$logf" | cut -c1-200)"; return 0; fi
    if grep -qiE "$OOM_RE" "$logf"; then
      log "$name: GPU 메모리 오류 (attempt $attempt)"; cp "$logf" "$logf.oom$attempt"
      [ -n "${CLEANUP:-}" ] && eval "$CLEANUP"
      continue
    fi
    log "$name: 실패 (메모리 외 오류)"; tail -n 8 "$logf" | tee -a $R/queue.log; return 1
  done
  log "$name: 재시도 2번 모두 메모리 오류"; return 1
}

dev_eval() {   # $1 ckpt  $2 out_dir
  CLEANUP="rm -rf $2" run_job "dev $(basename $(dirname $1))/$(basename $1 .pt)" "$2/results.json" "$2.log" -- \
    eval.py --policy $3 --ckpt "$1" --seed-set dev --out "$2" --device cuda
}
