#!/bin/bash
# B 학습 1개 + C 평가: tools/snn_small/run_B.sh b1|b2 CONFIG [--distill]
# 학습 30k -> dev 100 x 6 (5k..30k) -> select_ckpt(v1.2) -> 공식 100 -> 공식 반복 -> 에너지 -> backbone CKA
# 완료: runs/small/<name>_DONE / <name>_FAILED
set -u
NAME=$1; CFG=$2; shift 2; EXTRA="$*"
source "$(dirname "$0")/queue_lib.sh"
REF=runs/v12/ref/snn-act_act_baseline_v1.2/small_ann
ANN=$REF/act_small_n200_s0_step080000.pt
OBS=$REF/obs_dump.pt
D=$R/$NAME
rm -f $R/${NAME}_DONE $R/${NAME}_FAILED
fail() { log "$NAME 실패: $*"; touch $R/${NAME}_FAILED; exit 1; }
mkdir -p $R/energy $R/diag
CLEANUP="[ -d $D ] && mv $D $D.oom\$attempt" run_job "train $NAME" $D/TRAIN_DONE $R/${NAME}_train.log -- \
  -m policy.spiking_act.train_small --config $CFG --out $D --init-ann $ANN --micro-batch-size 2 --gpu-mem-gb $CAP \
  --workers 2 --threads 4 $EXTRA || fail train
for s in 005000 010000 015000 020000 025000 030000; do
  dev_eval $D/step_$s.pt $D/eval_step_${s}_dev spiking_act || fail dev $s
done
$NICE $PY tools/select_ckpt.py $D --jobs 1 --every 5000 > $D/select.log 2>&1 || fail select
log "$NAME selected: $(tail -n 1 $D/select.log)"
ck=$(readlink -f $D/selected.pt)
CLEANUP="rm -rf $D/eval_official" run_job "$NAME official" $D/eval_official/results.json $D/eval_official.log -- \
  eval.py --policy spiking_act --ckpt $ck --out $D/eval_official --save-success 3 --save-fail-per-type 1 --device cuda || fail official
CLEANUP="rm -rf $D/eval_official_repeat" run_job "$NAME official repeat" $D/eval_official_repeat/results.json $D/eval_official_repeat.log -- \
  eval.py --policy spiking_act --ckpt $ck --out $D/eval_official_repeat --device cuda || fail repeat
run_job "energy $NAME" $R/energy/$NAME.json $R/energy/$NAME.log -- -m energy --ckpt $ck --obs $OBS \
  --results $D/eval_official/results.json --out $R/energy/$NAME.json --device cuda || fail energy
run_job "diag backbone $NAME" $R/diag/backbone_$NAME.json $R/diag/backbone_$NAME.log -- tools/snn_v12/diag_backbone.py \
  --ref ann=$ANN --model $NAME=$ck --obs $OBS --out $R/diag/backbone_$NAME.json --device cuda || fail diag
touch $R/${NAME}_DONE; log "${NAME}_DONE"
