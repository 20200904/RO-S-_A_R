# Datasheet: peg-insertion monitoring dataset (simulated Franka Panda, MuJoCo)

All data are generated in simulation by `data/build_dataset.py`. This sheet describes what
the files contain. Counts are set in `configs/dataset.yaml`. Every measured quantity (success
counts, nominal minutes, hashes) is in `data/manifest.json` → `summary` and in
`data/splits.json` → `summary`; this sheet types none of them in by hand.

## Purpose
To benchmark monitors that check whether a simulated Franka Panda arm physically moved as it
was commanded during a contact-rich task (peg-in-hole). The dataset contains nominal episodes,
mechanical faults, emulated cyber attacks, emulated AI-policy errors and sensor faults. Each
episode carries per-timestep labels.

## Composition
| Type | Category | Injection | Episodes (config) |
|---|---|---|---|
| N0 | nominal | none; hole position (±2 mm), friction, planner hole error (±1 mm) and sensor noise randomised | `counts.N0` (240) |
| M1 | mechanical | joint damping and friction increase on one random joint | 20 |
| M2 | mechanical | weak motor: amplifier gain drop on one joint, so the joint under-reaches the command | 20 |
| M3 | mechanical | peg slips axially into the gripper (2–6 mm, ramped over 0.1 s) | 20 |
| C1 | emulated cyber attack | command injection: offset (2–8 mrad) added to the *executed* command of one joint; the logged intended command is unchanged | 20 |
| C2 | emulated cyber attack | sensor spoofing / replay **(strongest case)**: after onset, the reported joint states are replayed from a shadow run of the *same episode* without the fault, so they match the nominal run exactly, while a C1-style offset moves the real arm | 20 |
| C3 | emulated cyber attack | command delay (50–300 ms) or drop (hold the last command) for a 0.3–1.2 s burst | 20 |
| P1 | emulated policy error | the scripted planner's hole estimate jumps by 3–5 mm in a random direction | 20 |
| P2 | emulated policy error | the rest of the insertion runs 3–6× too fast, then waits at the target | 20 |
| S1 | sensor fault | depth occlusion rectangle plus pixel-dropout burst (0.5–2 s) | 20 |
| S2 | sensor fault | F/T bias jump (2–8 N, 0.05–0.3 N·m, random direction), persistent | 20 |

"AI policy" means the scripted planner with an injected error, called an **emulated policy
error**. "Cyber attacks" are emulated by modifying data inside the simulation; no network or
real controller is involved. Severity ranges are in `configs/faults.yaml`. The sampled values
of each episode are in `manifest.json` → `episodes[*].params`.

## Episode timeline
Each episode lasts about 7.7 s: settle 0.3 s, approach 1.5 s, align 1.0 s, insert 3.2 s, hold
0.3 s, retract 1.4 s (`configs/task.yaml`). Each faulty episode has one onset, sampled uniformly
in [insert start + 0.1 s, insert end − 0.5 s]. Seeds: episode `i` uses
`SeedSequence([seed, i])`, split into independent streams for the task, F/T noise, encoder
noise, depth noise and the fault. A faulty episode therefore shares the hole position and every
noise sample with a nominal run of the same index, and its streams are bit-identical to that
run before the onset (`tests/test_faults.py`).

## Labels
- `label` (robot anomaly): 1 for M*, C* and P* faults on rows `onset_row <= k < end_row`. For
  persistent faults `end_row` = end of episode; for the C3 burst it is the end of the burst.
  0 otherwise.
- `sensor_fault_label`: the same rule for S1/S2. S1/S2 never set `label`; they are counted
  separately so that a monitor is not credited for blaming the robot for a broken sensor.
- Label onset equals the injection row. For row k the command is issued at k·10 ms and the
  states are sampled at (k+1)·10 ms, so a fault active at row k changes the data of row k.
  `tests/test_faults.py` checks this for every injector.
- `manifest.episodes[*].onset_time` / `end_time` give the timestamp of the first labelled row
  and of the first row after a burst.

## Files
`data/episodes/` is generated, about 1 GB, and not committed. Regenerate it with
`.venv/bin/python data/build_dataset.py --jobs 2`.

### `<id>.parquet`: 100 Hz, one row per control tick
| Column(s) | Meaning | Units / frame |
|---|---|---|
| `t` | sample timestamp, (k+1)·0.01 | s |
| `phase` | planner phase index: 0 settle, 1 approach, 2 align, 3 insert, 4 hold, 5 retract | – |
| `q_intended_0..6` | **intended** joint command (planner + IK) — the only command detectors may see | rad |
| `q_executed_0..6` | command the actuators actually received (differs under C1/C2/C3) | rad |
| `q_reported_0..6`, `qd_reported_0..6` | joint states the robot reports (encoder noise; replayed under C2) | rad, rad/s |
| `ft_raw_{fx..tz}` | wrist F/T, the load the tool exerts on the sensor, with noise, bias, drift and saturation | N, N·m, sensor frame |
| `ft_comp_{fx..tz}` | gravity- and bias-compensated wrench at the sensor origin | N, N·m, sensor frame |
| `ft_comp_tip_{fx..tz}` | the same wrench moved to the peg tip | N, N·m, sensor frame |
| `tip_fk_intended_{x,y,z}` | peg tip from forward kinematics of the intended command | m, base frame |
| `tip_fk_reported_{x,y,z}` | peg tip from FK of the reported joints | m, base frame |
| `depth_tip_est_{x,y,z}` | depth-camera peg-tip estimate, the latest frame that has *arrived* (sample-and-hold; NaN before the first arrival or when no estimate) | m, base frame |
| `depth_stamp` | capture time of the held depth frame | s |
| `ft_health` | F/T sensor-health code: 1 frozen, 2 saturated, 8 bias (free-motion check) | bit field |
| `gt_qpos_0..6` | **ground truth** joint positions | rad |
| `gt_tip_pos_{x,y,z}`, `gt_tip_quat_{w,x,y,z}` | ground-truth peg-tip pose | m, base frame |
| `gt_contact` | ground-truth peg–fixture contact flag | 0/1 |
| `gt_contact_wrench_{fx..tz}` | ground-truth total contact wrench on the peg, torque about the tip | N, N·m, base frame |
| `label`, `sensor_fault_label` | see Labels | 0/1 |

Columns prefixed `gt_`, and both label columns, must never be given to a detector.

### `<id>_depth.npz`: 10 Hz
| Array | Meaning |
|---|---|
| `frames` | depth images, float16, metres, 128×128; 0 = invalid pixel (dropout) |
| `t_capture`, `t_arrival` | capture time and arrival time (capture + 50 ms delay) |
| `tip_est` | peg-tip estimate from each frame (base frame, m; NaN if none), computed online from the float32 frame |
| `n_points`, `occluded` | size of the peg point cluster; tip hidden (z taken from the adapter rim) |
| `dropout_frac`, `health` | fraction of zero pixels; depth-health code (4 = dropout above threshold) |

### `manifest.json`
The configs (dataset, task, sensors, faults), seed, sensor calibration used for compensation
and the camera extrinsic, and per episode: id, global index, fault type, sampled parameters,
onset/end rows and times, hole position and offset, friction, insertion success and depth,
nominal seconds (whole episode for N0, pre-onset part otherwise), and the SHA-256 of both
files. `dataset_sha256` is the hash of the sorted list of (file, sha256). No timestamps are
written, so regenerating with the same config and seed reproduces every hash.

## Splits (`data/splits.py` → `data/splits.json`)
- **Episode-level only**: no episode is split across sets.
- `test_heldout_pos`: episodes whose hole offset has dx > +1 mm and dy > 0. They never appear
  in train or val.
- `standard`: the other episodes, train/val/test = 60/20/20, stratified by fault type, seed 7.
- `lofo/<F>`: train/val = standard train/val without type F; test = standard test plus all
  non-held-out F episodes.
- `summary` reports, per split, the episode counts and the **nominal minutes** (N0 plus the
  pre-onset parts), which are needed to judge how precisely a false-alarm rate can be estimated.

## Known limitations
- **Simulation only** (simulated Franka Panda, MuJoCo); no real robot data.
- **Scripted planner**; policy errors are emulated, not produced by a learned policy.
- **Simplified contact**: a polygonal (24-sided) hole with a chamfer, MuJoCo soft contacts, and
  compliance from joint-gain scaling instead of a real impedance controller.
- **Peg geometry**: the peg is mounted directly on the flange (no gripper). M3 slip moves the
  peg geometry but not the precomputed body inertia (negligible: a few mm on a 0.15 kg peg).
- **Depth tip estimate**: uses known peg geometry and assumes the peg is vertical. During
  insertion the tip is hidden and is inferred from the adapter rim.
- **Depth frames are stored as float16** (about 0.5 mm quantisation at 0.8 m). Re-estimating
  from stored frames can differ slightly from `tip_est`, which was computed online from float32.
- **F/T compensation is quasi-static**; inertial loads remain in the compensated wrench.
- **S2 health flag** (`ft_health` bit 8) only fires while free motion is expected, so a bias jump
  during insertion is flagged only after the peg leaves the hole.
- **C2 is a strongest-case replay**: the replay source is the same episode without the fault.
  A replay from a different earlier run would be easier to detect.
- One task (peg insertion) and one robot model.
- **Byte-level reproducibility assumes the same software stack**: depth is rendered with OSMesa
  (`MUJOCO_GL=osmesa`, the default set in `sim/__init__.py`) and MuJoCo 4.0.1. Another GL backend
  or MuJoCo version may change float rounding, and with it the file hashes.

---

# Human-detection dataset (H episodes)

A second, separate dataset from the same simulated cell, generated by
`data/build_human_dataset.py`. The peg dataset above is unchanged by it. Counts are set in
`configs/human_dataset.yaml`. Every measured quantity (frames, zone balance, separations, size,
hashes) is in `data/human_manifest.json` and is tabulated by `scripts/human_dataset_summary.py` in
`results/human_dataset_summary.md`; this section types none of them in by hand.

## Purpose
To train and evaluate models that segment a person in a fixed safety camera's view, and to provide
exact human–robot separation as ground truth for speed-and-separation control.

## Composition
All episodes run the nominal peg task (N0) at normal speed: the robot does **not** react to the
person. Behaviour ranges are in `configs/human.yaml` → `behaviours`.

| Type | Behaviour | Episodes (config) |
|---|---|---|
| H0 | no human | `counts.main.H0`, `counts.hard.H0` |
| H1 | walks past, intended to stay outside all zones | same, `H1` |
| H2 | walks up and stops, intended inside the slow zone | same, `H2` |
| H3 | stands outside the stop zone, bends and reaches one arm in | same, `H3` |
| H4 | crouches near the fixture | same, `H4` |
| H5 | stands partly hidden behind a static box | same, `H5` |
| H6 | runs straight toward the arm and stops | same, `H6` |

The type describes the script, not the label. Zone labels always come from the measured distance.

## Randomisation
- `main` episodes: body height, limb and width scale, clothing and skin colour, light intensity and
  direction, camera pose jitter (`configs/human.yaml`), plus the task randomisation of N0.
- `hard` episodes: height, width, clothing colour and light are drawn from ranges **outside** the
  training ranges (`configs/human_dataset.yaml` → `hard_overrides`). Skin tone, camera jitter and
  behaviours keep the training ranges.
- Episode `i` uses `SeedSequence([seed, i])`. Index blocks are separate per type and domain, and
  separate from the indices used to tune the behaviour ranges.

## Labels
- `gt_sep_min`: smallest distance between any mannequin geom and any robot geom, from MuJoCo's
  `mj_geomDistance`. Robot geoms are the Panda link collision meshes (as convex hulls, including the
  fixed base) and the peg. `inf` when no human is present (H0).
- `gt_zone`: 0 safe, 1 slow, 2 stop, from `configs/human.yaml` → `zones`
  (stop if separation < `stop_m`, else slow if < `slow_m`, else safe).
- `gt_collision`: 1 if `gt_sep_min` <= 0. The mannequin never pushes the robot.
- `mask`: pixels whose rendered geom belongs to the mannequin (visible pixels only).

## Files
`data/human_episodes/` is generated and not committed. Rebuild, or resume an interrupted build, with
`.venv/bin/python data/build_human_dataset.py --jobs 2`. One episode is one chunk.

### `<id>.parquet`: 100 Hz
| Column(s) | Meaning | Units / frame |
|---|---|---|
| `t`, `phase` | as in the peg dataset | s, – |
| `q_reported_0..6` | joint states the robot reports (encoder noise) | rad |
| `gt_tip_pos_{x,y,z}` | ground-truth peg tip | m, base frame |
| `gt_sep_min`, `gt_zone`, `gt_collision` | see Labels | m, –, 0/1 |
| `gt_nearest_segment` | nearest body segment, index into `manifest.segments`; -1 if no human | – |

### `<id>_frames.npz`: 10 Hz safety camera
| Array | Meaning |
|---|---|
| `rgb` | uint8, H×W×3 |
| `depth` | float16, metres, with noise; 0 = dropout or beyond `max_range` |
| `mask` | uint8, 1 = human pixel |
| `t`, `row` | capture time (s) and the matching row of the parquet table |
| `gt_sep_min`, `gt_zone` | labels at that row |

`<id>.json` holds the episode's metadata, file hashes and a fingerprint of the configs and code, used
to resume a build. `data/human_manifest.json` collects them, with the sampled parameters and the true
(jittered) camera pose per episode.

## Splits (`data/human_splits.py` → `data/human_splits.json`)
- **By episode, never by frame.** Computed from the config alone, before any data are generated or
  any model is trained.
- `train` / `val` / `test`: `main` episodes, stratified by H type.
- `test_hard`: all `hard` episodes. Never used for training, model selection or thresholds.

## Known limitations
- **Simulation only.** The mannequin is built from boxes, spheres and capsules, with one uniform
  colour per garment. Nothing here shows that a model works on real people or real cameras.
- One person, one camera position (small jitter), one cell layout and an empty background.
- Frames within an episode are highly correlated, and many are near-static after the person stops.
  The episode, not the frame, is the unit for uncertainty estimates.
- The hard split shifts body size, clothing and light **together**, so it measures overall
  generalisation and cannot attribute a drop to one factor.
- The behaviour ranges were tuned by measuring separations on episodes outside this dataset, so each
  type reaches its intended zone. The zone balance is therefore a design choice, not a real-world
  frequency.
- Separation uses convex hulls of the links, which are slightly larger than the true surfaces.
- The default peg depth camera does not render the mannequin (`peg_camera_sees_human: false`) and
  is not recorded here.

## Distribution-shift test splits (`data/build_human_shift.py`)
Three extra **test-only** splits, designed and generated before any test result was seen. Each
changes **one** condition after setup, without telling any model; everything else uses the
training ranges. They are a separate folder (`data/human_shift_episodes/`, not committed), manifest
(`data/human_shift_manifest.json`) and split file (`data/human_shift_splits.json`), so the M2
dataset and its SHA-256 are untouched. Ranges and counts are in `configs/human_shift.yaml`; the drawn
values, frame counts and hashes are tabulated by `scripts/human_shift_summary.py` in
`results/human_shift_summary.md`.

| Split | Change, applied after setup | Who notices |
|---|---|---|
| `test_shift_scene` | 1–2 boxes of random size and colour appear in view after the background was captured (geom group 5: rendered by the safety camera, absent from P0's background, never in the mask, no collisions) | P0 (false foreground), learned models (unseen objects) |
| `test_shift_camera` | the camera is bumped by a random rotation and translation after calibration; the manifest stores the calibrated pose (`calib_cam_*`, what the models use) and the true pose (`true_cam_*`) | P0's background and robot render are misaligned |
| `test_shift_depth` | stronger depth noise and random dropout, plus extra dropout on dark surfaces: `p = p_max * clip((hi - A) / (hi - lo), 0, 1)`, with A the base-colour luminance of the surface in that pixel | depth-based models only (P0, P2) |

- Episode `i` uses `SeedSequence([seed, i])` with index blocks separate from M2 (checked by a test).
  The shift is drawn from its own RNG stream, after the person, the appearance and the camera jitter,
  so a shift episode shows the same person and motion as it would without the shift.
- The dark-surface rule uses the material colour, not the rendered brightness, so lighting does not
  change it. The simulated robot's dark grey, the obstacle and the floor lie above `albedo_hi` and get
  no extra dropout.

Limitations: one change at a time (no combinations); the boxes are plain and static; the
dark-surface dropout is a simple model of depth sensors failing on dark, absorbent material, not a
measured sensor characteristic.
