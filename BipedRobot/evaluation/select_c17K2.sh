#!/bin/bash
# 16 Nov 2026: round 2 (WORKING_RULES 16 Nov): the 15 Nov rule over all six tuning runs c17K1a-c and c17K2a-c (seed 11), as soon as c17K2a/b/c
# have their final checkpoint; if a round-2 setting wins, writes config c17lagK2 from it, records the choice in WORKING_RULES (clock time) and runs
# queue_c17K3.txt (c17lagK2 seeds 11-15). If round 1 (c17K1c) still wins or none reaches 450, records that and queues nothing. Training curves only.
V=$(cd "$(dirname "$0")" && pwd); R=$(cd "$(dirname "$0")/.." && pwd); PY=${PY:-python3}
cd $V
for c in a b c; do f=$R/checkpoints/fast_deploylong7mc17K2${c}_20261102_seed11/seed_11/sb3_her_final.pt; while [ ! -f $f ]; do sleep 120; done; done
sleep 30
CHOSEN=$($PY - <<'EOF'
import pandas as pd
R = "$(cd "$(dirname "$0")/.." && pwd)"
rows = []
for c, cap in (("1a", "10 lr 0.003"), ("1b", "1.0 lr 0.003"), ("1c", "0.3 lr 0.003"), ("2a", "0.1 lr 0.003"), ("2b", "1.0 lr 0.0003"), ("2c", "0.3 no budget relabeling")):
    p = pd.read_csv(f"{R}/runs/fast_deploylong7mc17K{c}_20261102_seed11/seed_11/progress.csv")
    s = p.steps.iloc[-1]; w = p[p.steps > s - 1e6]
    L = float(w.ep_len_mean.mean())
    nc = [float(w["ncost_" + k].mean()) for k in ("flight", "slip", "jshake")]
    ex = sum(max(0.0, x - 1.0) for x in nc)
    rows.append((c, cap, L, nc, ex))
    print(f"c17K{c} cap {cap}: steps {s / 1e6:.2f}M, episode length over the last 1M {L:.1f}, mean cost / r(u) {[round(x, 2) for x in nc]}, summed excess {ex:.2f}", file=open("select_c17K2.detail", "a"))
ok = [r for r in rows if r[2] >= 450]
if not ok:
    print("none")
else:
    ok.sort(key=lambda r: (round(r[4], 2), -r[2]))
    print(ok[0][0])
EOF
)
T=$(date '+%d %b %H:%M')
DETAIL=$(cat select_c17K2.detail | tr '\n' ';')
if [ "$CHOSEN" = "none" ] || [ -z "$CHOSEN" ] || [ "$CHOSEN" = "1c" ] || [ "${CHOSEN:0:1}" = "1" ]; then
  printf '\n%s (from the clock; written by select_c17K2.sh). Conditioned Lagrangian tuning, training curves only: %s Six-way selection result: %s. No round-2 setting won, so by the registered rule there are no new runs; c17lagK stays the conditioned baseline.\n' "$T" "$DETAIL" "$CHOSEN" >> $R/diagnostics/WORKING_RULES.md
  : > queue_c17K3.txt
else
  SRC=$R/config/v2_deploy_budget_alpha30_c17K${CHOSEN}_fit.yaml; DST=$R/config/v2_deploy_budget_alpha30_c17lagK2_fit.yaml
  { echo "# COMPARISON c17lagK2 ($T): the limit-conditioned Lagrangian, setting c17K${CHOSEN} chosen by select_c17K2.sh (six-way, round 2) with the rule registered in WORKING_RULES 15 Nov"
    echo "# (training curves of seed 11 only). Seeds 11-15. Otherwise identical to c17K${CHOSEN}."
    tail -n +4 $SRC; } > $DST
  printf '\n%s (from the clock; written by select_c17K2.sh). Conditioned Lagrangian tuning, training curves only: %s By the registered six-way rule c17K%s is CHOSEN; config c17lagK2 written from it, seeds 11-15 queued in queue_c17K3.txt.\n' "$T" "$DETAIL" "$CHOSEN" >> $R/diagnostics/WORKING_RULES.md
  { for s in 11 12 13 14 15; do echo "deploylong7mc17lagK2 config/v2_deploy_budget_alpha30_c17lagK2_fit.yaml $s"; done; } > queue_c17K3.txt
fi
echo "selected '$CHOSEN' $T"
if [ -s queue_c17K3.txt ]; then (setsid nohup ./primary_eval7.sh >> primary_eval7.log 2>&1 &); exec ./run_queue.sh queue_c17K3.txt 5; fi
