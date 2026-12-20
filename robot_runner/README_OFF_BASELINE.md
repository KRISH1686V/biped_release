# Budgets-Off Hardware Baseline (`walker_off`)

Exported from the Nov 30 budgets-off hardware baseline (`r18bGRcapsftA2W90OFF`, seed 11), selected by the pre-registered candidate rule (`9/10` strict-line walks upright at `u=1`; `10/10` robot-like upright, `1.5%` stride asymmetry).

- **Policy:** `walker_off.npz` (sha256 `ddc791d01a07`)
- **Replay file:** `walker_off_replay.npz` (sha256 `5056144f1afc`)
- **Heading offset (60-s IMU):** `--heading-source imu --heading-offset-deg -2.38` (`2.4°` median yaw on held-out seeds `9960–9969`, `10/10` upright)

## Pre-Registered Simulator Comparison (`robot_compare_eval.py`, 20-s walks, seeds `9850–9859`)
Comparing `walker_main` (`u = 0,0,0`) against `walker_off` (`u = 1,1,1`):
- **At `command = 0.1` (`0.074` vs `0.100 m/s`):**
  - Upright: `10/10` (`walker_main`) vs `7/10` (`walker_off`)
  - Measured shake (`7–12 s`): `0.357°` vs `0.555°` (`-36%`, one-sided Welch `p < 0.0001`)
  - Commanded shake (`7–12 s`): `0.562°` vs `1.051°` (`-47%`, `p < 0.0001`)
- **At nearest speed (`command = 0.04`, `0.074` vs `0.094 m/s`):**
  - Upright: `10/10` vs `6/10`
  - Measured shake (`7–12 s`): `0.357°` vs `0.579°` (`-38%`, `p < 0.0001`)

## Pi Commands for Side-by-Side Comparison Runs
Alternate `walker_main` (at `--budget 0,0,0`) and `walker_off` (at `--budget 1,1,1`) for 20-s ground walks (target `>= 5` counted runs each):

```bash
cd ~/robot_final_29nov
W="--clear-accel-cap --servo-accel 0 --imu-mount x,y,z --biped-ws ~/biped_ws/src/biped_ws"

# 1) walker_main at tight budget u = 0
python3 run_policy.py walker_main.npz --stage ground --speed 0.1 --budget 0,0,0 --seconds 20 \
  --heading-source imu --heading-offset-by-knob 1:-3.8,0.5:-3.0,0:-1.3 --hold-heading $W

# 2) walker_off (budgets-off baseline) at u = 1
python3 run_policy.py walker_off.npz --stage ground --speed 0.1 --budget 1,1,1 --seconds 20 \
  --heading-source imu --heading-offset-deg -2.38 $W
```
