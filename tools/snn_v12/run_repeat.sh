#!/bin/bash
# 같은 체크포인트 공식 평가를 한 번 더 (평가 비결정성 크기 측정). 완료 시 runs/v12/REPEAT_DONE / REPEAT_FAILED
cd "$(dirname "$0")/../.."
source <(sed -n '/^export/p;/^NEED_MIB/p;/^R=/p;/^log()/p;/^wait_gpu()/,/^}/p;/^run_one()/,/^}/p' tools/snn_v12/run_eval_queue.sh)
rm -f $R/REPEAT_DONE $R/REPEAT_FAILED
for case in encoder_backbone backbone_only; do
  ck=$(readlink -f $R/$case/selected.pt)
  run_one "$case official repeat" --policy spiking_act --ckpt $ck --out $R/$case/eval_official_repeat || { touch $R/REPEAT_FAILED; exit 1; }
done
touch $R/REPEAT_DONE
