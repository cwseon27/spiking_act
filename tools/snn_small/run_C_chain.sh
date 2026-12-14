#!/bin/bash
# C0 -> C1 -> C2 (각각 학습+평가가 끝난 뒤 다음). 완료: runs/small/C_CHAIN_DONE
cd "$(dirname "$0")/../.."
O=/media/dam2/cw_ws/spiking_act/runs      # 원본 저장소 (읽기만)
rm -f runs/small/C_CHAIN_DONE
tools/snn_small/run_C.sh c0 runs/small/configs/c0.yaml $O/act_small_n200_s0/step_080000.pt && \
tools/snn_small/run_C.sh c1 runs/small/configs/c1.yaml $O/act_small_n200_s1/step_100000.pt && \
tools/snn_small/run_C.sh c2 runs/small/configs/c2.yaml $O/act_small_n200_s2/step_080000.pt
touch runs/small/C_CHAIN_DONE
