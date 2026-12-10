# cobot-motion-monitor-sim

An independent motion monitor for a **simulated Franka Panda (MuJoCo)** arm on a contact-rich
peg-in-hole task. The monitor checks whether the arm *physically* moved as commanded, using
sensors that do not depend on the robot's own reports: an external depth camera and a wrist
force/torque sensor. It is tested against a labelled campaign of mechanical faults, emulated
cyber attacks, emulated AI-policy errors and sensor faults. Detectors are benchmarked on
detection rate, false-alarm rate and detection latency.

Everything here is simulation. Every number in this README is generated from files in
`results/` (`scripts/make_readme.py`); none is typed by hand.

## Channels

```mermaid
flowchart LR
  P[Scripted planner + IK] -->|intended joint command, planner phase| M
  P -->|intended command| X[Actuator command path]
  X -->|executed command: altered by C1 / C3| R[Simulated Franka Panda, MuJoCo]
  R -->|reported joint states: replayed under C2| M
  R --> CAM[External depth camera, 10 Hz]
  R --> FT[Wrist F/T sensor, 100 Hz]
  CAM -->|independent| M[Monitor]
  FT -->|independent| M
  R -.->|ground truth: evaluation only| E[Evaluation]
  M -->|score, alarm, sensor health| E
```

| Channel | Source | Who sees it |
|---|---|---|
| Intended command | planner (what was meant to be sent) | all detectors |
| Executed command | actuator input (what was actually sent) | nobody (attacked under C1, C3) |
| Reported joint states | the robot's own encoders | B0, B1, D2 (spoofed under C2) |
| Independent sensors | external depth camera, wrist F/T | D1, B1, D2, sensor health |
| Ground truth | simulator state and labels | evaluation only, never a detector |

### Detector × channels used
{{table:channels}}

- **B0**: joint tracking error.
- **B1**: force limit.
- **D1**: the independent cross-check. It compares a servo-lag model of the intended-command
  forward kinematics with the depth-camera peg tip, and the F/T with a nominal per-phase
  profile. It uses CUSUM, and never reads the reported joints.
- **D2**: Isolation Forest on all monitor-visible channels (the conventional ML setup).

## Sensor integration
Details are in [`docs/SENSORS.md`](docs/SENSORS.md); the numbers are in `results/day1_checks.json`.
- **F/T gravity and bias compensation** (least squares over static poses). Free-motion |F|
  residual: {{day1_checks:ft_free_motion_residual/force_N/before/mean|.2f}} N before,
  {{day1_checks:ft_free_motion_residual/force_N/after/mean|.3f}} N after (mean).
- **Depth camera intrinsics and extrinsic calibration** (Kabsch on 20 poses). A deliberate
  mounting offset of {{day1_checks:camera_calibration/before/trans_err_mm|.1f}} mm /
  {{day1_checks:camera_calibration/before/rot_err_deg|.2f}}° is recovered to
  {{day1_checks:camera_calibration/after/trans_err_mm|.2f}} mm / {{day1_checks:camera_calibration/after/rot_err_deg|.2f}}°.
- **Depth peg-tip estimate in free motion**: median {{day1_checks:depth_tip_error_free_motion_mm/median|.2f}} mm,
  p95 {{day1_checks:depth_tip_error_free_motion_mm/p95|.2f}} mm.
- **Time synchronisation by header stamp** (median depth-vs-kinematics residual):
  {{day1_checks:sync_depth_vs_kinematics_residual_mm/reported_on/median|.2f}} mm with sync,
  {{day1_checks:sync_depth_vs_kinematics_residual_mm/reported_off/median|.2f}} mm without.
- **Sensor-health checks**: frozen / saturated / biased F/T and depth dropout.
- **Nominal insertion success**: {{day1_checks:insertion/n_success}}/{{day1_checks:n_episodes}} seeds.

## Dataset
Episodes of about 7.7 s. Streams: 100 Hz command, reported joints and F/T; 10 Hz depth.
Labels per row. See [`data/DATASHEET.md`](data/DATASHEET.md). C2 is a **strongest-case replay**:
the reported joint states are replayed from a shadow run of the same episode without the fault.

{{include:results/dataset_summary.md}}

## Results (frozen Day-3 benchmark)
Thresholds were set on **val nominal data only**. The test splits were scored once and the
detectors were not changed afterwards. Two operating points are reported; the strict one
(OP-zero, no val alarms) is shown here. The full tables are in
[`results/RESULTS_TABLE.md`](results/RESULTS_TABLE.md), and [`results/ANALYSIS.md`](results/ANALYSIS.md)
states what the numbers show.

{{table:compact}}

Sensor faults are scored separately, through the sensor-health flags:
- **S1 depth dropout**: flagged within 2 s in
  {{sensor_health_test:per_type/S1/within_detection_window/detected}}/{{sensor_health_test:per_type/S1/within_detection_window/n}}
  test episodes.
- **S2 F/T bias jump**: flagged within 2 s in
  {{sensor_health_test:per_type/S2/within_detection_window/detected}}/{{sensor_health_test:per_type/S2/within_detection_window/n}},
  and by episode end in {{sensor_health_test:per_type/S2/by_episode_end/detected}}/{{sensor_health_test:per_type/S2/by_episode_end/n}}.
- **D1 misattribution**: D1 raised a robot alarm in
  {{D1_test:operating_points/OP-zero/alarms_during_sensor_faults/S2/episodes_with_robot_alarm}}/{{D1_test:operating_points/OP-zero/alarms_during_sensor_faults/S2/n}}
  S2 test episodes.

### What the data can and cannot support
- **The false-alarm target cannot be confirmed.** The test split holds
  {{D1_test:operating_points/OP-zero/false_alarms/nominal_minutes|.1f}} nominal minutes. Even with zero alarms,
  the exact Poisson 95% upper bound is {{D1_test:operating_points/OP-zero/false_alarms/rate_per_min_ci95/1|.2f}}
  alarms per minute. That is above the target of {{D1_test:operating_points/OP-zero/false_alarms/target_per_min}}
  per minute (1 per 10 min), so **no detector is shown to meet it**.
- **Per-fault-type counts are small** (e.g. {{D1_test:operating_points/OP-zero/per_type/C2/n}} C2 test episodes),
  so per-type differences between detectors are not statistically established. D1 detected
  {{D1_test:operating_points/OP-zero/all_robot_faults/detected}}/{{D1_test:operating_points/OP-zero/all_robot_faults/n}}
  robot faults on test (Clopper–Pearson 95% CI
  {{D1_test:operating_points/OP-zero/all_robot_faults/detection_rate_ci95_clopper_pearson/0|pct}}–{{D1_test:operating_points/OP-zero/all_robot_faults/detection_rate_ci95_clopper_pearson/1|pct}}).
  Most of D1's detections are emulated policy errors; it detected few mechanical faults and small
  command offsets.
- **The thresholds come from only {{detector_fit:val_nominal_minutes|.1f}} val nominal minutes.**

## ROS 2 integration
`ros2/sim_bridge.py` runs the **live** simulation through the same `EpisodeStepper` as the
dataset. It renders depth and generates sensor streams in real time, and publishes:
- `/joint_command`, `/joint_states`, `/ft_sensor/wrench`
- `/camera/depth/image_raw` + `camera_info`
- `/tf_static` (the calibrated camera extrinsic, `flange → ft_sensor → peg_tip`)
- `/monitor/sensor_health`, `/planner/phase`
- `/ground_truth/label` (evaluation only)

`ros2/monitor_node.py` runs D1 with the frozen Day-3 parameters. It gets the camera pose through
tf2, pairs messages by header stamp, and publishes `/monitor/score` and `/monitor/alarm`.
Results from `results/ros2_latency.json`:
- **Episodes:** {{ros2_latency:n_episodes}} test episodes ({{ros2_latency:n_faulty}} faulty), run live
  one after another, paced in real time on CPU.
- **Agreement with offline:** the live alarm decisions are identical to the offline frozen D1:
  {{ros2_latency:alarm_decisions_identical_live_vs_offline}}.
- **Detections:** {{ros2_latency:n_faulty_detected_within_2s_live}} faulty episodes were detected within 2 s
  (offline: {{ros2_latency:n_faulty_detected_within_2s_offline}}). Nominal runs had
  {{ros2_latency:nominal_alarm_events_live}} alarm events.
- **End-to-end alarm latency** (fault onset → alarm received), over those detections: median
  {{ros2_latency:e2e_latency_s_median_within_2s|.3f}} s, max {{ros2_latency:e2e_latency_s_max_within_2s|.3f}} s.
- **ROS transport and processing overhead** on top of the offline detection latency: median
  {{ros2_latency:ros_overhead_s_median|.4f}} s, max {{ros2_latency:ros_overhead_s_max|.4f}} s.
- **Bag round-trip:** a bag recorded with `ros2 bag record -s mcap` and converted with
  `ros2/bag_to_parquet.py` matches the stored dataset (`tests/test_bag_roundtrip.py`).

## How to run
Environment: WSL2 Ubuntu 24.04, ROS 2 Jazzy, Python venv with `--system-site-packages`, CPU
only. Depth is rendered with OSMesa (`MUJOCO_GL=osmesa`, set by default in `sim/__init__.py`).

```bash
source /opt/ros/jazzy/setup.bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install mujoco numpy pandas pyarrow scikit-learn matplotlib pyyaml pytest
.venv/bin/python -m pytest -q tests/                     # all tests

.venv/bin/python scripts/day1_checks.py                  # calibration + Day-1 sensor checks -> results/day1_checks.json
.venv/bin/python data/build_dataset.py --jobs 2          # dataset -> data/episodes/ (about 1 GB, not committed)
.venv/bin/python data/splits.py && .venv/bin/python scripts/dataset_summary.py
.venv/bin/python scripts/run_benchmark.py                # fit (train) -> thresholds (val) -> scores (test)
.venv/bin/python scripts/make_results_table.py && .venv/bin/python scripts/make_analysis.py
.venv/bin/python scripts/freeze_d1.py                    # frozen D1 parameters for ROS

ros2 launch ros2/launch/demo.launch.py episode_id:=C2_000   # headless live demo
.venv/bin/python scripts/measure_ros_latency.py           # -> results/ros2_latency.json
scripts/record_bags.sh                                    # mcap bags -> data/bags/ (not committed)
.venv/bin/python scripts/make_readme.py                   # regenerate this README
```

## Limitations
- **Simulation only** (simulated Franka Panda, MuJoCo). Nothing was run on a physical robot.
- **Scripted planner.** The "AI-policy errors" are emulated errors injected into a scripted planner.
- **One task** (peg insertion) and one robot model; contact is simplified (polygonal hole,
  MuJoCo soft contact, compliance by scaling joint gains).
- **Small test counts**: a few episodes per fault type and only minutes of nominal data per split
  (see above).
- **The depth tip estimate uses known peg geometry** and assumes the peg is vertical.
- **D1 trusts `/planner/phase`.** The phase channel from the planner is assumed not to be attacked;
  spoofing it is out of scope.
- **The S2 health flag** only fires while free motion is expected, so D1 misattributes F/T bias
  jumps during insertion to the robot.
- **C2 is a strongest-case replay** (same-episode shadow run); a replay from another run would be
  easier to detect.
- **Live ROS scores** match the offline frozen D1 to float32 precision, except on
  {{ros2_latency:rows_with_score_diff_gt_1e-6_rel_total}} of {{ros2_latency:rows_scored_total}} rows, where
  a depth sample was applied one row later because of callback order. Alarm decisions were identical.

## Future work
- **Held-out hole positions:** every detector's detection rate dropped there.
- **Sensor-health arbitration before D1**, so an F/T bias jump (S2) is not attributed to the robot.
- **Better depth precision against small C1/C2 joint offsets.**
- **More nominal minutes**, so the false-alarm target can actually be tested.
- **A live fault-injection service** in the ROS bridge.
- **Authenticating or cross-checking `/planner/phase`.**
- **The D3 autoencoder and leave-one-fault-type-out evaluation.**

## Licence and attribution
The Franka Emika Panda model in `assets/franka_emika_panda/` is from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), released under the
Apache-2.0 licence (`assets/franka_emika_panda/LICENSE`). It is derived from Franka Emika's
`franka_description`. Source commit: see `assets/README.md`.
