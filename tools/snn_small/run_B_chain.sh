#!/bin/bash
# B1 학습+평가가 끝난 뒤 B2. 완료: runs/small/B_CHAIN_DONE (B1/B2 각각 *_DONE 또는 *_FAILED)
cd "$(dirname "$0")/../.."
rm -f runs/small/B_CHAIN_DONE
tools/snn_small/run_B.sh b1 runs/small/configs/b1.yaml && tools/snn_small/run_B.sh b2 runs/small/configs/b2.yaml --distill
touch runs/small/B_CHAIN_DONE
