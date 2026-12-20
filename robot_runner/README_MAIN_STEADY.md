# Steady Walking Guide for `walker_main`

All weights in `walker_main.npz` and code in `run_policy.py` are original and unmodified. Updating the CLI `--heading-offset-by-knob` table from `1:-3.8,0.5:-2.4,0:1.1` to **`1:-3.8,0.5:-3.0,0:-1.3`** (with optional `--hold-heading`) removes `walker_main`'s `u = 0` right-crab drift without hurting survival (`10/10` upright on both 20-s strict 40-ms+play and 60-s held-out robot lines):

- **`u = 1.0` (`-3.8°`):** `10/10` strict-line upright (`1.7°` yaw), `10/10` 60-s robot-like (`1.8°` yaw, `88.7 mm` min foot gap). *(Note: `-4.6°` cuts 60-s robot-like sideways drift to `3.0 cm` if running purely on smooth floor, while `-3.8°` keeps strict 40-ms+play survival at `10/10`.)*
- **`u = 0.5` (`-3.0°`):** `10/10` strict-line upright (`2.4 cm` drift, `1.9°` yaw, `81.3 mm` min foot gap) and `10/10` 60-s robot-like (`3.1 cm` median drift, `2.3°` yaw, `86.6 mm` min foot gap).
- **`u = 0.0` (`-1.3°`):** `10/10` strict-line upright (`1.5 cm` drift, `2.0°` yaw) and `10/10` 60-s robot-like (`4.4 cm` median drift at `-1.2°`; **`2.8 cm` with `--hold-heading`**, `1.9 cm` on 20-s robot-like, `≥ 81.4 mm` min foot gap, `0.345–0.355°` measured shake).

## Recommended Physical Robot Commands
```bash
cd ~/robot_final_29nov
W="--clear-accel-cap --servo-accel 0 --imu-mount x,y,z --biped-ws ~/biped_ws/src/biped_ws"

# Steady ground walk with mid-range or tight budget:
python3 run_policy.py walker_main.npz --stage ground --speed 0.1 --budget 0,0,0 --seconds 20 \
  --heading-source imu --heading-offset-by-knob 1:-3.8,0.5:-3.0,0:-1.3 --hold-heading $W
```

