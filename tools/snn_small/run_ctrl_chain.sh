#!/bin/bash
# 대조군 3개 (작은 ANN s0/s1/s2의 v1.2 선택 체크포인트, 원본 저장소는 읽기만) -> runs/small/CTRL_CHAIN_DONE
set -u
cd "$(dirname "$0")/../.."
O=/media/dam2/cw_ws/spiking_act/runs
rm -f runs/small/CTRL_CHAIN_DONE runs/small/CTRL_CHAIN_FAILED
tools/snn_small/run_ctrl.sh ctrl_s0 $O/act_small_n200_s0/step_080000.pt 0 || { touch runs/small/CTRL_CHAIN_FAILED; exit 1; }
tools/snn_small/run_ctrl.sh ctrl_s1 $O/act_small_n200_s1/step_100000.pt 1 || { touch runs/small/CTRL_CHAIN_FAILED; exit 1; }
tools/snn_small/run_ctrl.sh ctrl_s2 $O/act_small_n200_s2/step_080000.pt 2 || { touch runs/small/CTRL_CHAIN_FAILED; exit 1; }
touch runs/small/CTRL_CHAIN_DONE
