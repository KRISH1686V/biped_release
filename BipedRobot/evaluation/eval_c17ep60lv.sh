#!/bin/bash
# 19 Dec 2026: Evaluate natively retrained c17ep60LV (seeds 11-15) across 10s (500), 30s (1500), 60s (3000), and 60s 1->0 switch, plus r17wLV at 10s and 30s for matched comparison.
set -u
V=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python3}
OUT=compare_long60_retrain
mkdir -p $V/$OUT/logs

cd $(cd "$(dirname "$0")/../.." && pwd)
for s in 11 12 13 14 15; do
  # 60-s, 30-s, and 10-s constant-budget walks with c17ep60LV + r17wLV
  for spec in \
    "deploylong7mc17ep60LV|3000|_60s|" \
    "deploylong7mc17ep60LV|1500|_30s|" \
    "deploylong7mc17ep60LV|1500|_30s_a3000|--episode_allowance 3000" \
    "deploylong7mc17ep60LV|500|_10s|" \
    "deploylong7mc17ep60LV|500|_10s_a3000|--episode_allowance 3000" \
    "deploylong7mr17wLV|1500|_30s|" \
    "deploylong7mr17wLV|500|_10s|"; do
    IFS='|' read -r arm steps tag extra <<< "$spec"
    while [ $(pgrep -fc "compare_eval.py") -ge 6 ]; do sleep 5; done
    CUDA_VISIBLE_DEVICES="" nice -n 15 $PY $V/compare_eval.py "$arm" "$s" --walks 30 --seed0 10000 --steps "$steps" --outdir "$OUT" --tag "$tag" --exact --u 0.5,0.5,0.5 0,0,0 $extra > "$V/$OUT/logs/${arm}_s${s}${tag}.log" 2>&1 &
  done
  # 60-s 1->0 mid-walk switch on c17ep60LV (cumulative & reset)
  for swspec in \
    "_ep60_cum|--keep_cumulative" \
    "_ep60_rst|"; do
    IFS='|' read -r tag extra <<< "$swspec"
    while [ $(pgrep -fc "long60_switch_eval.py") -ge 4 ]; do sleep 5; done
    CUDA_VISIBLE_DEVICES="" nice -n 15 $PY $V/long60_switch_eval.py deploylong7mc17ep60LV "$s" --walks 30 --seed0 10000 --steps 3000 --switch_step 1000 --outdir compare_long60_sw --tag "$tag" $extra > "$V/compare_long60_sw/logs/deploylong7mc17ep60LV_s${s}${tag}.log" 2>&1 &
  done
done
wait
echo "L2B_EVAL_DONE $(date '+%H:%M:%S')"
