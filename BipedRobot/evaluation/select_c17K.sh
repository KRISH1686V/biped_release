#!/bin/bash
# 15 Nov 2026: applies the selection rule registered in WORKING_RULES (15 Nov, conditioned Lagrangian) as soon as the three tuning runs c17K1a/b/c (seed 11)
# have their final checkpoint, writes config c17lagK from the chosen setting, records the choice in WORKING_RULES (clock time), and starts the follow-up queue
# queue_c17K2.txt: c17lagK seeds 11-15 first, then r17wL seeds 13-15. Training curves only. If none reaches 450, only the r17wL lines are queued.
V=$(cd "$(dirname "$0")" && pwd); R=$(cd "$(dirname "$0")/.." && pwd); PY=${PY:-python3}
cd $V
for c in a b c; do f=$R/checkpoints/fast_deploylong7mc17K1${c}_20261102_seed11/seed_11/sb3_her_final.pt; while [ ! -f $f ]; do sleep 120; done; done
sleep 30
CHOSEN=$($PY - <<'EOF'
import pandas as pd
R = "$(cd "$(dirname "$0")/.." && pwd)"
rows = []
for c, cap in (("a", 10.0), ("b", 1.0), ("c", 0.3)):
    p = pd.read_csv(f"{R}/runs/fast_deploylong7mc17K1{c}_20261102_seed11/seed_11/progress.csv")
    s = p.steps.iloc[-1]; w = p[p.steps > s - 1e6]
    L = float(w.ep_len_mean.mean())
    nc = [float(w["ncost_" + k].mean()) for k in ("flight", "slip", "jshake")]
    ex = sum(max(0.0, x - 1.0) for x in nc)
    rows.append((c, cap, L, nc, ex))
    print(f"c17K1{c} cap {cap}: steps {s / 1e6:.2f}M, episode length over the last 1M {L:.1f}, mean cost / r(u) {[round(x, 2) for x in nc]}, summed excess {ex:.2f}", file=open("select_c17K.detail", "a"))
ok = [r for r in rows if r[2] >= 450]
if not ok:
    print("none")
else:
    ok.sort(key=lambda r: (round(r[4], 2), -r[2]))
    print(ok[0][0])
EOF
)
T=$(date '+%d %b %H:%M')
DETAIL=$(cat select_c17K.detail | tr '\n' ';')
if [ "$CHOSEN" = "none" ] || [ -z "$CHOSEN" ]; then
  printf '\n%s (from the clock; written by select_c17K.sh). Conditioned Lagrangian tuning, training curves only: %s No setting reached 450, so by the registered rule there are no c17lagK runs; the collapse is the result. Queued r17wL seeds 13-15 only.\n' "$T" "$DETAIL" >> $R/diagnostics/WORKING_RULES.md
  : > queue_c17K2.txt
else
  SRC=$R/config/v2_deploy_budget_alpha30_c17K1${CHOSEN}_fit.yaml; DST=$R/config/v2_deploy_budget_alpha30_c17lagK_fit.yaml
  { echo "# COMPARISON c17lagK ($T): the limit-conditioned Lagrangian, setting c17K1${CHOSEN} chosen by select_c17K.sh with the rule registered in WORKING_RULES 15 Nov"
    echo "# (training curves of seed 11 only). Seeds 11-15. Otherwise identical to c17K1${CHOSEN}."
    tail -n +4 $SRC; } > $DST
  printf '\n%s (from the clock; written by select_c17K.sh). Conditioned Lagrangian tuning, training curves only: %s By the registered rule c17K1%s is CHOSEN; config c17lagK written from it, seeds 11-15 queued first in queue_c17K2.txt, then r17wL seeds 13-15.\n' "$T" "$DETAIL" "$CHOSEN" >> $R/diagnostics/WORKING_RULES.md
  { for s in 11 12 13 14 15; do echo "deploylong7mc17lagK config/v2_deploy_budget_alpha30_c17lagK_fit.yaml $s"; done; } > queue_c17K2.txt
fi
for s in 13 14 15; do echo "deploylong21mr17wL config/v2_deploy_budget_alpha30_r17wL_fit.yaml $s" >> queue_c17K2.txt; done
echo "selected '$CHOSEN' $T"
exec ./run_queue.sh queue_c17K2.txt 5
