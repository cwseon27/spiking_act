#!/bin/bash
# 세 SNN의 후보 체크포인트 전부를 small_ann/obs_dump.pt(200개)로 CPU에서 측정. 완료 시 runs/v12/energy/ENERGY_DONE
cd "$(dirname "$0")/../.."
export SJ_LIF_CUDA_IMPLEMENTATION=torch OMP_NUM_THREADS=8
OBS=runs/v12/ref/snn-act_act_baseline_v1.2/small_ann/obs_dump.pt
for ck in runs/v12/*/step_*.pt; do
  c=$(basename $(dirname $ck)); s=$(basename $ck .pt)
  out=runs/v12/energy/${c}_${s}.json
  [ -f $out ] || uv run --frozen --extra snn python -m energy --ckpt $ck --obs $OBS --out $out --device cpu >> runs/v12/energy/energy.log 2>&1
done
touch runs/v12/energy/ENERGY_DONE
