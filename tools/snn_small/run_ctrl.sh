#!/bin/bash
# 대조군 ANN 1개: tools/snn_small/run_ctrl.sh NAME ANN_CKPT SEED
# ANN 선택 체크포인트 -> train.py(수정 없음) 30k 추가 학습 -> dev 100 x 6 -> select_ckpt(v1.2) -> 공식 100 -> 반복 -> 에너지
# 완료: runs/small/<NAME>_DONE / <NAME>_FAILED
set -u
NAME=$1; ANN=$2; SEED=$3
source "$(dirname "$0")/queue_lib.sh"
OBS=runs/v12/ref/snn-act_act_baseline_v1.2/small_ann/obs_dump.pt     # 에너지 측정용
D=$R/$NAME
rm -f $R/${NAME}_DONE $R/${NAME}_FAILED
fail() { log "$NAME 실패: $*"; touch $R/${NAME}_FAILED; exit 1; }
mkdir -p $R/energy
# train.py의 last.pt는 끝에만 저장되므로 중간에 끊기면 처음부터 다시 한다 (초기 상태를 다시 만든다).
INIT="rm -rf $D && $PY tools/snn_small/make_ann_control.py --ann $ANN --seed $SEED --out $D > $R/${NAME}_init.log 2>&1"
if [ ! -e $D/step_030000.pt ]; then eval "$INIT" || fail init; fi
CLEANUP="$INIT" run_job "train $NAME" $D/step_030000.pt $R/${NAME}_train.log -- \
  train.py --config $D/control_config.yaml --out $D --resume --steps 30000 --ckpt-every 5000 --seed $SEED \
  --workers 2 --device cuda || fail train
grep -q "재개: step 0" $R/${NAME}_train.log || fail "train: step 0 재개 기록 없음"
for s in 005000 010000 015000 020000 025000 030000; do
  dev_eval $D/step_$s.pt $D/eval_step_${s}_dev act || fail dev $s
done
$NICE $PY tools/select_ckpt.py $D --jobs 1 --every 5000 > $D/select.log 2>&1 || fail select
log "$NAME selected: $(tail -n 1 $D/select.log)"
ck=$(readlink -f $D/selected.pt)
CLEANUP="rm -rf $D/eval_official" run_job "$NAME official" $D/eval_official/results.json $D/eval_official.log -- \
  eval.py --policy act --ckpt $ck --out $D/eval_official --device cuda || fail official
CLEANUP="rm -rf $D/eval_official_repeat" run_job "$NAME official repeat" $D/eval_official_repeat/results.json $D/eval_official_repeat.log -- \
  eval.py --policy act --ckpt $ck --out $D/eval_official_repeat --device cuda || fail repeat
run_job "energy $NAME" $R/energy/$NAME.json $R/energy/$NAME.log -- -m energy --ckpt $ck --obs $OBS \
  --results $D/eval_official/results.json --out $R/energy/$NAME.json --device cuda || fail energy
touch $R/${NAME}_DONE; log "${NAME}_DONE"
