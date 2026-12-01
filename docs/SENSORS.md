# Sensor integration (simulated Franka Panda, MuJoCo)

Everything here runs in simulation. Numbers are **not** written in this document; they are
produced by `scripts/day1_checks.py` into `results/day1_checks.json` (key names given below).
Defaults are the values in `configs/sensors.yaml` and `configs/task.yaml`.

Sensor streams and rates:

| Stream | Rate | Frame / units | Source |
|---|---|---|---|
| Reported joint positions / velocities | 100 Hz | rad, rad/s | true state + encoder noise (`sim/sensors/noise.py`) |
| Wrist F/T wrench | 100 Hz | N, N m, `ft_site` frame | MJCF `<force>`/`<torque>` at the flange/peg interface |
| Depth image | 10 Hz, delayed | m, 128x128, fovy 30 deg | `mujoco.Renderer` depth, fixed external camera |
| Intended joint command | 100 Hz | rad | planner + DLS IK (`sim/controller.py`) |
| Ground truth (never given to detectors) | 100 Hz | | true qpos, tip pose, contacts, contact wrench, label |

F/T sign convention: the wrench is the load the tool exerts on the sensor, so a hanging peg
reads its weight and an upward contact force on the peg reads upward. MuJoCo reports the
parent-on-child wrench, and `sim/sensors/ft.py` negates it.

## 1. F/T gravity and bias compensation (`sim/sensors/ft_calibration.py`)

- **Method.** The arm holds the peg in `calibration.ft_n_poses` (12) static poses: tilts of 0 to
  about 57 degrees at spread azimuths, plus spins about the tool axis. Readings are averaged over
  0.3 s per pose. The model in the sensor frame is `F = m R^T g + b_f` and
  `tau = c x (m R^T g) + b_t`. Both are linear, so ordinary least squares gives the mass `m`,
  the centre of mass `c` and the biases `b_f` and `b_t`. Compensation subtracts the gravity
  wrench and the biases. The rotation `R` comes from forward kinematics of the reported joints.
- **Results.** `results/calibration.json` → `ft` holds the estimate.
  `results/day1_checks.json` → `ft_calibration` compares the estimate with the simulator truth,
  and `ft_free_motion_residual` gives |F| and |tau| in free motion before and after
  compensation (mean, median, p95, max).
- **Limitation.** The compensation is quasi-static. Inertial loads from the peg's own
  acceleration are not removed, so they stay in the free-motion residual.

## 2. F/T frame transform (`sim/sensors/ft.py`)

`wrench_at_point` moves the compensated wrench from the sensor origin to the peg tip, which is
the contact point: `tau_tip = tau - r_tip x F`. `rotate_wrench` expresses it in the base
frame. `tests/test_ft_transform.py` presses the peg on the fixture and checks the tip wrench
against the sum of MuJoCo contact forces on the peg (`mj_contactForce`).

## 3. Depth camera intrinsics and extrinsics (`sim/sensors/depth.py`, `camera_calibration.py`)

- **Intrinsics.** `f = (H/2) / tan(fovy/2)`, principal point at the image centre, square
  pixels. This matches MuJoCo's pinhole camera. `tests/test_scene.py` checks it: floor pixels
  back-project to z = 0.
- **Peg-tip estimate.** Foreground is the set of pixels closer than a background depth image
  of the static scene by more than max(6 mm, 4 sigma_noise(z)). Isolated foreground pixels (no
  4-connected foreground neighbour) are removed as noise speckle. The remaining pixels are
  back-projected and kept only inside a workspace region of interest. The peg is taken as the lowest cluster.
  The axis is a known-radius circle fit, and the tip z is the lowest visible rim (median of the 5
  lowest points). When the peg is partly inside the hole (the visible length is shorter than the
  peg), the tip z is found from the adapter disc's lower rim minus the peg length. Rim candidates
  must lie at least 15 mm above the lowest point, and the rim is a median.
- **Outlier fix (Day 2 morning).** The first 50-seed run had 5 of 1,588 free-motion frames above
  5 mm (max 63 mm). Two causes were found. (1) A single speckle pixel from the depth-noise tail on
  the fixture became the "lowest point". (2) One off-axis peg point was taken as the adapter rim
  and triggered the occluded branch. Both were pipeline bugs, fixed by the speckle filter and the
  robust statistics above. Regression tests are in `tests/test_camera_calibration.py`. The
  re-run's outlier count and worst frames are in `depth_tip_error_free_motion_mm.frac_over_5mm`
  and `worst_frames`. The method uses the known peg geometry and
  assumes the peg is kept vertical.
- **Extrinsics.** The true camera pose equals the nominal (believed) pose plus a deliberate
  offset (`depth.true_offset_pos`, `depth.true_offset_rpy_deg`). The calibration uses
  `calibration.cam_n_poses` (20) peg-tip positions in a box. Each pairs the depth-estimated
  tip (camera frame) with FK of the reported joints (base frame). Kabsch/SVD fits the transform.
  The process repeats 3 times, because the tip estimate uses the current extrinsic to decide
  which direction is "down".
- **Results.** `results/day1_checks.json` → `camera_calibration.before/after`
  (translation error in mm, rotation error in degrees, compared with the true simulated pose)
  and `fit_residual_mm`. `depth_tip_error_free_motion_mm` gives the error against ground truth
  in nominal episodes (median, p95).

## 4. Sensor noise models (`sim/sensors/noise.py`)

| Model | Default | Config key |
|---|---|---|
| F/T Gaussian noise | 0.05 N, 0.003 N m per axis | `ft.force_noise_std`, `ft.torque_noise_std` |
| F/T constant bias | (0.8, -0.5, 1.2) N; (0.03, 0.02, -0.04) N m | `ft.force_bias`, `ft.torque_bias` |
| F/T bias drift (random walk) | 0.002 N/sqrt(s); 1e-4 N m/sqrt(s) | `ft.force_drift_std`, `ft.torque_drift_std` |
| F/T saturation (per axis) | 100 N, 8 N m | `ft.force_limit`, `ft.torque_limit` |
| F/T anti-aliasing | mean over the 5 physics substeps of each 10 ms sample | `sim/episode.py: Rig.tick` |
| Depth noise | sigma = 0.002 z^2 (m) | `depth.noise_k` |
| Depth pixel dropout (reads 0) | 0.5 % | `depth.dropout_prob` |
| Encoder noise | 1e-4 rad, 1e-3 rad/s | `encoder.*` |

Each episode has independent `np.random.Generator` streams (task, F/T noise, encoder noise, depth
noise, fault) spawned from `SeedSequence([seed, index])`. The same seed gives identical streams
(`tests/test_nominal_insertion.py`), and a faulty episode shares every noise sample with the
nominal run of the same index.

Simulation note: with MuJoCo's `implicitfast` integrator, acceleration-based sensors are
evaluated with the explicit joint acceleration. That acceleration ignores the implicitly
integrated actuator damping, so the sensor shows inertial loads the arm never has. `Rig`
therefore re-evaluates `<force>`/`<torque>` from the acceleration actually achieved over each
physics step (`Rig._sync_acc_sensors`).

## 5. Time synchronisation (`sim/sensors/sync.py`)

Joint, F/T and command streams run at 100 Hz. A depth frame captured at `t_c` arrives at
`t_c + depth.delay` (default 50 ms). `sync.py` is the only place where streams are paired by
time:

- **sync on:** each depth sample is compared with kinematics interpolated at its capture stamp.
- **sync off:** each depth sample is compared with the latest kinematics at its arrival time.

`results/day1_checks.json` → `sync_depth_vs_kinematics_residual_mm` reports the residual for
both modes. It compares against FK of the intended command (what detector D1 will use) and
against FK of the reported joints, which isolates the sensor timing effect. The comparison
against the intended command also includes the arm's tracking lag, so its tail is large in
both modes. The effect of misalignment on D1 itself will be measured once D1 exists (Day 3).

## 6. Sensor-health checks (`sim/sensors/health.py`)

| Check | Rule (default) | Code |
|---|---|---|
| Frozen F/T | std of every channel over 20 samples (0.2 s) < 1e-9 | 1 |
| F/T saturation | any channel >= 98 % of its limit | 2 |
| Depth dropout | fraction of zero pixels in a frame > 10 % | 4 |
| F/T bias | \|compensated F\| > 1 N for 10 consecutive samples while the planner expects free motion (planned tip > 20 mm above the hole top in settle, approach, align or retract) | 8 |

The flags are reported as `sensor_fault`, separate from robot anomaly scores: per-tick code
`ft_health` and per-frame code `depth.health`. `results/day1_checks.json` →
`sensor_health_nominal` counts flags raised in nominal episodes (false sensor-fault alarms).
The sensor-side campaign faults S1 (depth dropout burst, caught by code 4) and S2 (F/T bias
jump, caught by code 8) are in `sim/faults.py`. Because the bias check needs expected free
motion, a bias jump during insertion is flagged only after the peg leaves the hole.

## Simulation simplifications

- The peg is mounted directly on the flange (`panda_nohand.xml`), with no gripper.
- The round hole is a 24-sided polygon of boxes with a 2 mm 45-degree chamfer (MuJoCo has no
  concave primitives).
- Insertion uses a compliant mode: joint servo gains are scaled by
  `insertion.stiffness_scale` during align, insert, hold and retract.
- The planner's hole estimate has up to ±1 mm error (`insertion.planner_xy_error`), standing in
  for perception error.
