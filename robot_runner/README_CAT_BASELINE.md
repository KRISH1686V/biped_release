# CaT Hardware Baseline (`walker_cat`)

> **Safety / Deployment Note:** Following Seed 13 completion (`task-2314`), **Seed 13** was automatically selected over Seeds 11–12 by `finalize_cat_hw_baseline.py` (`within_L1=True`, `strict_u1 = 10/10`, `gap_p1 = 80 mm`) and exported to `walker_cat.npz`. However, in 20-s robot-like checks with a 2-s startup ramp (`robot_compare_eval.py`), Seed 13 fell at `2.2–2.7 s` in `8/10` runs (`2/10` upright at `cmd=0.1` and `cmd=0.04`), whereas `walker_main` (`u=0`) stays `10/10` upright across both 20-s (`cmd 0.04–0.1`) and 60-s tests. Use [README_MAIN_STEADY.md](README_MAIN_STEADY.md) (`walker_main`) for steady walking, and run `walker_cat` under harness/supported conditions.

Selected from all completed independent seeds (`11, 12, 13`) of `r18bGRcapsftA2W90CATMIN` (Stage 1: `7.2M` fitted-servo steps -> Stage 2: `2.4M` anchored gear-play fine-tuning with `w=2`, `90 mm` min foot gap), applying CaT (`cat_pmax: 0.05 -> 0.25`, `tau_c: 0.95`) at `walker_main`'s exact `u = 0` limits (`[0.008, 0.012, 0.0001]`). Note: fixed-limit training keeps `u = 1` in `desired_goal`, so deploy/evaluate this specialist with `--budget 1,1,1` (`u=0.5` and `u=0` are out-of-distribution and fall `0/10`).

- **Policy (Seed 13, active on disk):** `walker_cat.npz` (sha256 `3ba554bcdb60`, `220` policy inputs of `226`, `reads truth inputs: False`)
- **Replay file (Seed 13, active on disk):** `walker_cat_replay.npz` (sha256 `5e24b44b9049`, `500` steps at `0.02 s` at `u=1.0`, `0.1 m/s`)
- **Heading offset (60-s IMU, seeds `9960–9969`):** `--heading-source imu --heading-offset-deg 0.43` (`10/10` upright, `1.2°` median yaw, `max 3.9°`, `0.19 m` median `|sideways|`, `5.78 m` forward)

## Simulator Summary (Seeds 11–13)
- **Seed 13 (selected):**
  - `strict_u1`: `10/10` upright (`0/10` at `u=0.5, 0`)
  - `gaitlim`: `WITHIN` (`10/10` upright, foot gap `p1 = 80 / p99 = 96 mm`, `99%` in `80–120 mm`, tilt `p99 = 7.6°`, worst `9.8°`, `2.19 steps/s`, `0.095 m/s`)
  - `rcomp` (`20 s`, 2-s ramp, `9850–9859`): `2/10` upright at `cmd=0.1` (`0.089 m/s`, meas win `0.405°`, all-steps `0.391°`) and `2/10` at `cmd=0.04` (`0.074 m/s`, meas win `0.389°`, all-steps `0.392°`); `walker_main (u=0)` cuts measured shake against Seed 13 (`-8%` to `-12%`, `p=0.0152` on window nearest-speed `v0.04` and `p<0.0001` on all-steps) and commanded shake (`-25%` to `-27%`, `p=0.0462` / `<0.0001`).
- **Seeds 11–12 (prior completed seeds):** `5/10` and `9/10` strict-line upright; both `OUTSIDE` `gaitlim` (`p1 = 77` and `75 mm < 80 mm`, worst tilt `35.4°` and `36.6°`). At `cmd=0.1` (`rcomp`, `10/10` up for Seed 12), `walker_main (u=0)` cut shake `-9%` meas (`p=0.0003`) / `-32%` cmd (`p<0.0001`) while holding `gap_p1_min = 80.8 mm`.

## Pi Command for Side-by-Side Comparison Run (Seed 13, Active File)
```bash
cd ~/robot_final_29nov
W="--clear-accel-cap --servo-accel 0 --imu-mount x,y,z --biped-ws ~/biped_ws/src/biped_ws"

python3 run_policy.py walker_cat.npz --stage supported --speed 0.1 --budget 1,1,1 --seconds 20 \
  --heading-source imu --heading-offset-deg 0.43 $W
```
