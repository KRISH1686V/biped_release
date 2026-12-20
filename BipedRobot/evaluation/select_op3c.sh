#!/bin/bash
# 17 Nov 08:03: OP3 with a gait clock (WORKING_RULES 17 Nov, same time). Waits for the three seed-11 screens (budgets off) op3c125off, op3c167off and op3c125hoff, then applies
# the registered rule and, if a setting passes, queues its seeds (budgets on 11-15, budgets off 12-15) in queue_op3seeds.txt and runs them. Training curves plus a CPU rollout check.
V=$(cd "$(dirname "$0")" && pwd); R=$(cd "$(dirname "$0")/.." && pwd); PY=${PY:-python3}
cd $V
for t in c125 c167 c125h; do f=$R/checkpoints/fast_deploylong7mop3${t}off_20261102_seed11/seed_11/sb3_her_final.pt; while [ ! -f $f ]; do sleep 120; done; done
sleep 30
for t in c125 c167 c125h; do (cd $(cd "$(dirname "$0")/../.." && pwd); CUDA_VISIBLE_DEVICES="" nice -n 15 $PY $R/diagnostics/op3/rollout_check.py deploylong7mop3${t}off 11 full 0 20 0.15 > $R/diagnostics/op3/rollout_op3${t}off_s11.log 2>&1) & done; wait
CHOSEN=$($PY - <<'PYEOF'
import json, pandas as pd
R = "$(cd "$(dirname "$0")/.." && pwd)"
rows = []
for t in ("c125", "c167", "c125h"):
    p = pd.read_csv(f"{R}/runs/fast_deploylong7mop3{t}off_20261102_seed11/seed_11/progress.csv"); s = p.steps.iloc[-1]; L = float(p[p.steps > s - 1e6].ep_len_mean.mean())
    j = json.load(open(f"{R}/diagnostics/op3/rollout_deploylong7mop3{t}off_s11_full_p0.json"))
    ok = L >= 450 and j["upright"] >= 18 and j["mean_speed"] >= 0.10
    rows.append((t, L, j["upright"], j["mean_speed"], ok))
    print(f"op3{t}off s11: episode length over the last 1M {L:.1f}; rollout full realism, no pushes, 0.15 m/s, 20 walks: upright {j['upright']}/20, mean speed {j['mean_speed']:.3f}; passes {ok}", file=open(f"{R}/evaluation/select_op3c.detail", "a"))
ok = [r for r in rows if r[4]]
if not ok:
    print("none")
else:
    best = max(r[1] for r in ok)
    print(next(r[0] for r in ok if r[1] >= best - 5))  # ties within 5 steps go to the earlier setting: c125, c167, c125h
PYEOF
)
T=$(date '+%-d %b %H:%M'); DETAIL=$(tr '\n' ';' < select_op3c.detail)
if [ "$CHOSEN" = "none" ] || [ -z "$CHOSEN" ]; then
  printf '\n%s (from the clock; written by select_op3c.sh). OP3 gait-clock screen: %s Result: none passes, so no OP3 seeds are queued; diagnose again.\n' "$T" "$DETAIL" >> $R/diagnostics/WORKING_RULES.md
  exit 0
fi
{ echo "# $T: OP3 seeds for op3$CHOSEN, chosen by select_op3c.sh (WORKING_RULES 17 Nov)."
  echo "deploylong7mop3${CHOSEN}w config/op3${CHOSEN}_budget_r17wS.yaml 11"
  for s in 12 13 14 15; do echo "deploylong7mop3${CHOSEN}w config/op3${CHOSEN}_budget_r17wS.yaml $s"; echo "deploylong7mop3${CHOSEN}off config/op3${CHOSEN}_budget_off.yaml $s"; done; } > queue_op3seeds.txt
printf '\n%s (from the clock; written by select_op3c.sh). OP3 gait-clock screen: %s Result: op3%s CHOSEN by the registered rule; queued budgets on 11-15 and budgets off 12-15 in queue_op3seeds.txt.\n' "$T" "$DETAIL" "$CHOSEN" >> $R/diagnostics/WORKING_RULES.md
echo "selected $CHOSEN $T"
exec ./run_queue.sh queue_op3seeds.txt 5
