#!/bin/bash
# v1.2 절차 재평가 큐 (한 번에 1개, 평가 전 GPU 여유 확인, OOM 재시도 2번까지).
# 사용: tools/snn_v12/run_eval_queue.sh  (저장소 루트에서. 완료 시 runs/v12/QUEUE_DONE 또는 QUEUE_FAILED)
set -u
cd "$(dirname "$0")/../.."
export MUJOCO_GL=egl TORCH_HOME=$PWD/runs/torch_cache MPLCONFIGDIR=$PWD/runs/matplotlib_cache SJ_LIF_CUDA_IMPLEMENTATION=torch
NEED_MIB=${NEED_MIB:-3000}
R=runs/v12
rm -f $R/QUEUE_DONE $R/QUEUE_FAILED
log() { echo "[$(date '+%F %T')] $*" | tee -a $R/queue.log; }

wait_gpu() {   # 여유가 NEED_MIB 이상이 될 때까지 최대 30분 기다린다
  for i in $(seq 1 60); do
    read used total < <(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | head -1 | tr -d ',')
    free=$((total - used))
    if [ "$free" -ge "$NEED_MIB" ]; then log "GPU free ${free} MiB (used ${used}/${total})"; return 0; fi
    log "GPU free ${free} MiB < ${NEED_MIB}, wait 30 s"; sleep 30
  done
  return 1
}

run_one() {    # $1 = 이름, 나머지 = eval.py 인자 (--out 포함). 결과 폴더에 results.json이 생기면 성공
  name=$1; shift
  out=$(echo "$@" | sed -n 's/.*--out \([^ ]*\).*/\1/p')
  if [ -f "$out/results.json" ]; then log "$name: cached"; return 0; fi
  for attempt in 0 1 2; do
    wait_gpu || { log "$name: GPU 여유 없음 (30분)"; return 1; }
    log "$name: start (attempt $attempt)"
    uv run --frozen --extra snn python eval.py "$@" --device cuda > "$out.log" 2>&1
    if [ -f "$out/results.json" ]; then log "$name: done $(tail -n 1 $out.log)"; return 0; fi
    if grep -qiE "out of memory|CUDNN_STATUS_INTERNAL_ERROR|CUDNN_STATUS_ALLOC|CUBLAS_STATUS_ALLOC" "$out.log"; then
      log "$name: GPU 메모리 오류 (attempt $attempt)"; rm -rf "$out"; continue
    fi
    log "$name: 실패 (메모리 외 오류)"; tail -n 5 "$out.log" | tee -a $R/queue.log; return 1
  done
  log "$name: 재시도 2번 모두 메모리 오류"; return 1
}

# 1) dev 100 (선택 후보: 전달받은 체크포인트만)
for case in encoder encoder_backbone backbone_only; do
  for ck in $R/$case/step_*.pt; do
    s=$(basename $ck .pt)
    run_one "$case/$s dev" --policy spiking_act --ckpt $ck --seed-set dev --out $R/$case/eval_${s}_dev || { touch $R/QUEUE_FAILED; exit 1; }
  done
  uv run --frozen --extra snn python tools/select_ckpt.py $R/$case --jobs 1 --every 1000 > $R/$case/select.log 2>&1 \
    || { log "$case select 실패"; touch $R/QUEUE_FAILED; exit 1; }
  log "$case selected: $(tail -n 1 $R/$case/select.log)"
done
# 2) 공식 100 (선택된 체크포인트)
for case in encoder encoder_backbone backbone_only; do
  ck=$(readlink -f $R/$case/selected.pt)
  run_one "$case official" --policy spiking_act --ckpt $ck --out $R/$case/eval_official \
     --save-success 3 --save-fail-per-type 1 || { touch $R/QUEUE_FAILED; exit 1; }
done
touch $R/QUEUE_DONE
log "QUEUE_DONE"
