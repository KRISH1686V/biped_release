# Overnight Real-Robot Fine-Tune Tournament Report

**Selected Winner:** `walker_main_real_lift_s11` -> copied to `BEST_walker_main_real.npz` (+ `BEST_walker_main_real_replay.npz`)

| Candidate | Total Up | Slick (mu=0.14) | Matte (mu=0.50) | Gear-Play Plant | 1->0 Shake | 0->1 Shake | Med |y| (m) | Med |yaw| (deg) | FootZ Sym | Score |
|---|---|---|---|---|---|---|---|---|---|---|
| walker_main_real_lift_s11 | 17/17 | 4/4 | 4/4 | 6/6 | 0.269->0.201 | 0.193->0.234 | 0.073 | 2.3 | 0.93 | 309.1 |
| walker_main_real_v1_s13 | 17/17 | 4/4 | 4/4 | 6/6 | 0.298->0.259 | 0.259->0.298 | 0.064 | 4.0 | 0.95 | 308.1 |
| walker_main_real_lift_s13 | 17/17 | 4/4 | 4/4 | 6/6 | 0.261->0.259 | 0.259->0.260 | 0.101 | 3.8 | 0.93 | 306.8 |
| walker_main_orig_off0 | 17/17 | 4/4 | 4/4 | 6/6 | 0.256->0.231 | 0.210->0.245 | 0.192 | 5.0 | 0.92 | 302.6 |
| walker_main_sym_off0 | 17/17 | 4/4 | 4/4 | 6/6 | 0.204->0.206 | 0.197->0.217 | 0.057 | 3.3 | 0.96 | 289.1 |
| walker_main_real_v1_s12 | 17/17 | 4/4 | 4/4 | 6/6 | 0.264->0.262 | 0.255->0.222 | 0.083 | 3.3 | 0.94 | 287.9 |
| walker_main_real_v1_s11 | 17/17 | 4/4 | 4/4 | 6/6 | 0.214->0.236 | 0.236->0.211 | 0.042 | 2.6 | 0.93 | 284.8 |
| walker_main_real_v2_s11 | 17/17 | 4/4 | 4/4 | 6/6 | 0.270->0.296 | 0.295->0.271 | 0.068 | 3.6 | 0.97 | 283.6 |

## Pi Copy & Run Command (Zero Offset First!)
```bash
# On workstation:
scp -r robot_runner <pi-user>@<pi-host>:~/
# On Pi:
cd ~/robot_real_v2 && python3 run_policy.py BEST_walker_main_real.npz --stage ground --speed 0.1 --budget 1,1,1 --budget-switch 15:0,0,0 --seconds 45 --action-scale 0.9 --torque-limit 700 --heading-source imu --clear-accel-cap --servo-accel 0 --imu-mount x,y,z --biped-ws ~/biped_ws/src/biped_ws
```
