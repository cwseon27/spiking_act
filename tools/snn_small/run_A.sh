#!/bin/bash
# A단계: 학습 없이 출발점 측정 (dev 100). 완료: runs/small/A_DONE / A_FAILED
set -u
source "$(dirname "$0")/queue_lib.sh"
REF=runs/v12/ref/snn-act_act_baseline_v1.2/small_ann
OBS=$REF/obs_dump.pt
rm -f $R/A_DONE $R/A_FAILED
mkdir -p $R/a1 $R/energy $R/diag
ln -sfn "$(readlink -f $REF/act_small_n200_s0_step080000.pt)" $R/a1/step_080000.pt
fail() { log "A 실패: $*"; touch $R/A_FAILED; exit 1; }
dev_eval $R/a1/step_080000.pt $R/a1/eval_step_080000_dev act || fail a1
for a in a2 a3; do dev_eval $R/$a/step_000000.pt $R/$a/eval_step_000000_dev spiking_act || fail $a; done
for a in a1 a2 a3; do
  ck=$(ls $R/$a/step_*.pt | head -1)
  run_job "energy $a" $R/energy/$a.json $R/energy/$a.log -- -m energy --ckpt $ck --obs $OBS --out $R/energy/$a.json --device cuda || fail energy $a
done
run_job "diag backbone A" $R/diag/backbone_A.json $R/diag/backbone_A.log -- tools/snn_v12/diag_backbone.py \
  --ref ann=$REF/act_small_n200_s0_step080000.pt --model a2=$R/a2/step_000000.pt --model a3=$R/a3/step_000000.pt \
  --obs $OBS --out $R/diag/backbone_A.json --device cuda || fail diag
touch $R/A_DONE; log "A_DONE"
