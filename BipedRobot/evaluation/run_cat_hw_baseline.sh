#!/bin/bash
# Standalone two-stage CaT hardware baseline trainer + evaluator (seeds 11, 12, 13).
# Leaves run_budget_deploy.sh and all existing experiments untouched.
set -euo pipefail

R=$(cd "$(dirname "$0")/.." && pwd)
V="$R/evaluation"
PY=${PY:-python3}

mkdir -p "$V/dial/logs" "$V/gaitlim" "$V/gaitcheck" "$V/hest/logs" "$V/cat_logs"

run_seed() {
  local S="$1"
  local A1="deploylong7mr18bGcapsCATMIN"
  local N1="fast_${A1}_20261102_seed${S}"
  local A2="deploylong7mr18bGRcapsftA2W90CATMIN"
  local N2="fast_${A2}_20261102_seed${S}"
  local FLAGS="--n_envs 8 --realism full --mode graph --log_dir runs --checkpoint_dir checkpoints --plain_ckpt --layer_norm --avg_q --ema_tau 0.002 --asym --mirror --actor_hide achieved,levels --save_critic --caps_t 0.03 --caps_s 0.14 --caps_sigma 0.01"

  local INIT="$R/checkpoints/${N1}/seed_${S}/sb3_her_final.pt"
  cd "$R"
  if [ -f "$INIT" ]; then
    echo "[seed $S] stage 1 already complete ($INIT); skipping stage 1"
  else
    rm -rf "$R/runs/${N1}" "$R/checkpoints/${N1}"
    echo "[seed $S] starting stage 1 ($N1) at $(date '+%F %T')"
    nice -n 5 "$PY" fast/train.py \
      --config config/v2_deploy_budget_alpha30_r18bGCATMIN_fit.yaml \
      --exp_name "$N1" --seed "$S" --total_steps 7200000 \
      --difficulty_ramp 0.26666666666666666 --save_every 400000 $FLAGS \
      > "runs/${N1}.log" 2>&1
    echo "[seed $S] finished stage 1 at $(date '+%F %T')"
  fi

  local IALPHA
  IALPHA=$(awk -F, 'NR==1{for(i=1;i<=NF;i++) if($i=="alpha") c=i} END{print $c}' "$R/runs/${N1}/seed_${S}/progress.csv")
  [ -f "$INIT" ] && [ -n "$IALPHA" ] || { echo "[seed $S] FAIL missing init or alpha"; return 1; }

  local FINAL2="$R/checkpoints/${N2}/seed_${S}/sb3_her_final.pt"
  if [ -f "$FINAL2" ]; then
    echo "[seed $S] stage 2 already complete ($FINAL2); skipping stage 2"
  else
    rm -rf "$R/runs/${N2}" "$R/checkpoints/${N2}"
    echo "[seed $S] starting stage 2 ($N2, init_alpha=$IALPHA) at $(date '+%F %T')"
    nice -n 5 "$PY" fast/train.py \
      --config config/v2_deploy_budget_alpha30_r18bGRftW90CATMIN_fit.yaml \
      --exp_name "$N2" --seed "$S" --total_steps 2400000 \
      --difficulty_ramp 0.3333333333333333 --save_every 400000 $FLAGS \
      --init_from "$INIT" --init_alpha "$IALPHA" --anchor 2 \
      > "runs/${N2}.log" 2>&1
    echo "[seed $S] finished stage 2 at $(date '+%F %T')"
  fi

  echo "[seed $S] evaluating stage 1 & 2 on CPU at $(date '+%F %T')"
  (
    export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    cd "$V"
    nice -n 10 "$PY" dial_robust_eval.py r18bGcapsCATMIN "$S" > "dial/logs/r18bGcapsCATMIN_s${S}.log" 2>&1 || true
    nice -n 10 "$PY" dial_robust_eval.py r18bGRcapsftA2W90CATMIN "$S" > "dial/logs/r18bGRcapsftA2W90CATMIN_s${S}.log" 2>&1 || true
    (cd $(cd "$(dirname "$0")/../.." && pwd) && nice -n 10 "$PY" "$V/gait_limits.py" "r18bGRcapsftA2W90CATMIN:${S}" > "$V/gaitlim/r18bGRcapsftA2W90CATMIN_s${S}.txt" 2>&1) || true
    nice -n 10 "$PY" gait_check.py r18bGRcapsftA2W90CATMIN "$S" robot > "gaitcheck/r18bGRcapsftA2W90CATMIN_s${S}_robot.log" 2>&1 || true
    nice -n 10 "$PY" heading_estimate_eval.py r18bGRcapsftA2W90CATMIN "$S" true 9800 60 robot 0 > "hest/logs/r18bGRcapsftA2W90CATMIN_s${S}_true.log" 2>&1 || true
  )
  echo "[seed $S] ALL DONE at $(date '+%F %T')"
}

for S in 13; do
  run_seed "$S" > "$V/cat_logs/seed_${S}.log" 2>&1
  echo "SEED $S FINISHED at $(date '+%F %T'); running summary/export..."
  "$PY" "$V/finalize_cat_hw_baseline.py" | tee "$V/cat_logs/FINAL_SUMMARY.txt"
done
echo "ALL CATMIN SEEDS (11-13) FINISHED at $(date '+%F %T')"
