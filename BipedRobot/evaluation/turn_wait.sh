#!/bin/bash
# 21 Nov 2026 (WORKING_RULES 21 Nov, F17b): when r18bT2 seeds 11-13 have finished, run turn_eval.py on them (same rule as r18bT). CPU.
R=$(cd "$(dirname "$0")/.." && pwd); V=$R/evaluation
for s in 11 12 13; do until [ -f $R/checkpoints/fast_deploylong7mr18bT2_20261102_seed$s/seed_$s/sb3_her_final.pt ]; do sleep 300; done; done
cd $(cd "$(dirname "$0")/../.." && pwd) && CUDA_VISIBLE_DEVICES="" nice -n 15 ${PY:-python3} $V/turn_eval.py $V/results_turn2_r18bT2.json r18bT2 > $V/turn_eval2.log 2>&1
echo "TURN2 DONE $(date '+%d %b %H:%M')"
