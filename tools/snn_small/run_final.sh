#!/bin/bash
# 최종 정리용 GPU 작업 (한 번에 하나): A2(LIF 교체만) 공식 100 -> 지연 GPU -> 지연 CPU. 완료: runs/small/FINAL_DONE
set -u
source "$(dirname "$0")/queue_lib.sh"
rm -f $R/FINAL_DONE $R/FINAL_FAILED
fail() { log "final 실패: $*"; touch $R/FINAL_FAILED; exit 1; }
OBS=runs/v12/ref/snn-act_act_baseline_v1.2/small_ann/obs_dump.pt
ANN=/media/dam2/cw_ws/spiking_act/runs/act_small_n200_s0/step_080000.pt
C0=$(readlink -f $R/c0/selected.pt)
CLEANUP="rm -rf $R/a2/eval_official" run_job "a2 official" $R/a2/eval_official/results.json $R/a2/eval_official.log -- \
  eval.py --policy spiking_act --ckpt $R/a2/step_000000.pt --out $R/a2/eval_official --device cuda || fail a2
run_job "latency cuda" $R/latency_cuda.json $R/latency_cuda.log -- tools/snn_small/latency.py \
  --model small_ann_s0=$ANN --model c0=$C0 --obs $OBS --device cuda --out $R/latency_cuda.json || fail latency_cuda
log "latency cpu: start"
$NICE $PY tools/snn_small/latency.py --model small_ann_s0=$ANN --model c0=$C0 --obs $OBS --device cpu --threads 4 \
  --out $R/latency_cpu.json > $R/latency_cpu.log 2>&1 || fail latency_cpu
log "latency cpu: done | $(grep round $R/latency_cpu.log | tr '\n' ' ' | cut -c1-300)"
touch $R/FINAL_DONE
