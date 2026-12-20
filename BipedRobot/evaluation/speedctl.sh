#!/bin/bash
# Speed-matched control (12 Nov 2026, Q1 review): budgets-off policies at lower commands, screening only (20 walks, seeds 9800-9819), one at a time.
V=$(cd "$(dirname "$0")" && pwd); PY=${PY:-python3}
cd $(cd "$(dirname "$0")/../.." && pwd)
for s in 11 12 13 14; do for c in 0.04 0.06 0.08; do
  CUDA_VISIBLE_DEVICES="" nice -n 15 $PY $V/compare_eval.py deploylong7mc17plain $s --command $c --tag _cmd$c >> $V/compare/speedctl.log 2>&1
done; done
echo "speed control done $(date '+%d %b %H:%M')" >> $V/compare/speedctl.log
