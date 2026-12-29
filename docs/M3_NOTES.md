# Milestone 3 notes: human detection (simulated Franka Panda, MuJoCo)

Process log for M3. No measured number is typed here: every figure lives in a
`results/perception_*.json` file written by a script, and the tables are made from those by
`scripts/make_perception_tables.py`.

## Models
| Name | What | Trained on | Chosen on val |
|---|---|---|---|
| P0 | depth background subtraction, robot pixels removed with a depth image rendered from the reported joints at the calibrated camera pose | nothing (classical) | 5 parameters from a grid in `configs/perception.yaml` |
| P1 | small U-Net, RGB | train split (240 episodes) | probability threshold |
| P1_jitter | P1 with colour jitter 0.25 (set a priori, 2026-12-28, not tuned) | train split | probability threshold |
| P3 | torchvision LR-ASPP MobileNetV3-Large, COCO weights, `person` class, zero-shot | nothing from the sim | input upscale factor and probability threshold |
| P2 | RGB-D U-Net | deferred | |

Every model's "human present" rule is the smallest pixel count with val false-present rate at or
below `evaluation.present_fpr_target`. Both P1 variants are reported on every test split as an
ablation; neither is selected using any test result.

## Training-loader bug in the first P1 run (found 2026-12-28)
- **Bug.** `scripts/train_perception.py` built the training DataLoader with
  `persistent_workers=True`. `FrameStream.set_epoch()` changes the dataset object in the main
  process, but persistent workers keep the copy they received in epoch 0. With `num_workers: 2`
  (the Colab run) every epoch therefore used the epoch-0 episode order, buffer shuffle and
  horizontal-flip decisions. Each frame was flipped or not at random, but the same way every
  epoch. Colour jitter would also have been frozen per frame.
- **How found.** While preparing the colour-jitter run: a check recorded the epoch seen inside
  the workers, which stayed 0 for every epoch with persistent workers.
- **Fix.** The training DataLoader uses `persistent_workers=False`, so workers are recreated
  each epoch with the current epoch number. Regression test:
  `tests/test_perception.py::test_epoch_reaches_loader_workers`. Only
  `scripts/train_perception.py` changed for training; the same edit added a `--colour-jitter`
  override that is recorded in `curves.json`.
- **Consequence.** The first run is kept, not deleted, as `runs/perception/P1_buggy_loader/`, and
  its val evaluation as `results/perception_P1_buggy_loader_val.json`. It is superseded and is
  not scored on any test split.
- **Retrain.** P1 is retrained on Colab with the fixed script and the same config and seed. That
  run is the official P1 (`runs/perception/P1/`). The colour-jitter run uses the same fixed
  script (`runs/perception/P1_jitter/`).

## Order of work (test results are seen last)
1. P0 tuned on val.
2. P1 (fixed loader) and P1_jitter trained on Colab, each evaluated on val.
3. P3 evaluated on val.
4. test_shift splits designed and generated before any test result was seen
   (`configs/human_shift.yaml`, `data/build_human_shift.py`).
5. Final scoring, once, of P0, P1, P1_jitter and P3 on test, test_hard, test_shift_scene,
   test_shift_camera and test_shift_depth (`--final`; the scripts refuse to score a split twice).

## P3 threshold grid extended (val only, 2026-12-28)
The first P3 val run used the shared probability grid 0.1–0.9 and chose 0.1, the lowest value,
with IoU still rising as the threshold fell. The grid for P3 was extended downward
(`P3.prob_threshold_grid` in `configs/perception.yaml`) and P3 was re-evaluated on val. This is a
val-only choice made before any test split was scored. The first run's output is not kept in
`results/`.

## test_shift build
`test_shift_scene` and `test_shift_camera` were generated on 2026-12-28; `test_shift_depth` the
same day, after the dark-surface dropout rule was approved as proposed (one change per split: clothing
keeps the training colours). Counts, drawn values and the SHA-256 are in
`results/human_shift_summary.md`. Code changes for the shift splits are config-gated;
one M2 episode per domain and H type (14 episodes, 28 files) was rebuilt after the change and all
files are byte-identical to `data/human_manifest.json`. The code fingerprint stored in each M2
sidecar changed with the code, so resuming the M2 build into the existing folder would report the
episodes as stale; a fresh build produces the same files.

## CPU timing in the final report
Timings measured during val runs were sometimes taken while other jobs (dataset builds) shared the
CPU. The final scoring run measures every model's CPU time again, one model at a time, after
checking that the 1-minute load average is at most 1.0 (`perception/quiet.py`; the observed load is
stored in each `results/perception_*_final.json`). Only those final-run timings are reported.

## P3 and the sim-to-real gap (for the write-up)
P3 is a person segmenter trained on real photographs (COCO), applied unchanged to the simulated
camera. Its low score is a measured gap between the simple-shapes mannequin and real people. It
is not a defect of P3. Read the other way, the gap limits what can be claimed about P1: P1 was
trained and tested only on the mannequin, so its high scores say nothing about real cameras or real
people.

## Run records
`scripts/record_perception_runs.py` writes `results/perception_runs.json`: SHA-256 of every
checkpoint, curves and normalisation file, the config differences from `configs/perception.yaml`,
and the training-curve summary, for P1, P1_jitter and P1_buggy_loader. Hashes reported from Colab
are checked with `--expect`. P1_jitter was received on 2026-12-29 and its `best.pt` and `last.pt`
hashes match the Colab values; its config contains the evaluation key added on 2026-12-28, so it
was trained from the repackaged bundle with the fixed loader.
The official P1 was received on 2026-12-29 (copied first into `runs/perception/fixed/`, moved to
`runs/perception/P1/`); all four file hashes match the Colab values, and its config equals the
repo's apart from evaluation-only keys added later.
