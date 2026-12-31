# M3 post-hoc error analysis: plan and hypotheses

Written on 2026-12-30, before any post-hoc script was run. Analysis only: no model,
threshold or "present" rule changes, `results/perception_*_final.json` and
`results/perception_test_table.md` are not modified, and every number this analysis produces is
labelled post-hoc. The M3 test numbers remain those in the test table.

Models and settings are those scored once at commit da34b62 (code unchanged at 169cc10):
P0, P1, P1_jitter, P3 on test, test_hard, test_shift_scene, test_shift_camera, test_shift_depth.

## What the final runs saved
Aggregates only (`perception_<model>_final.json`) and one failure image per H type and split.
No per-frame masks, probabilities, blob sizes or per-frame counts were kept. The datasets and
manifests (per-frame ground truth, reported joints, shift parameters, appearance) are on disk.

## Stages
- **A. Per-frame predictions** (`scripts/posthoc_dump_predictions.py`). The only re-run of the
  models, with the settings and present rule read from each final JSON. Requires unchanged tracked
  files and matching checkpoint or weights SHA-256. Saves bit-packed masks and per-frame counts to
  `runs/posthoc/` (git-ignored). Recomputes each split's summary and stops if it differs from the
  final JSON (consistency check; the final JSON is never written). About 55 min, under 80 MB.
- **B. Pixel classes** (`scripts/posthoc_scene_labels.py`). No model. MuJoCo segmentation at the
  true camera pose, robot at the reported joints, person hidden: each pixel is robot, obstacle,
  inserted box, floor, other or none. About 8 min, 30–60 MB.
- **C. Analyses** (`scripts/posthoc_analysis.py`). Reads A and B, writes `results/posthoc/*.json`,
  figures, and `results/M3_POSTHOC_ANALYSIS.md`, which states for each item whether its
  hypothesis held.

Every output records the commit, the tracked-file state and the SHA-256 of each post-hoc script
(the scripts are not committed before the run).

Definitions used below: a false-positive (FP) pixel is predicted person where the ground-truth mask
is empty; a false-present frame has no person pixel in the ground truth but meets the model's
present rule; "missed slow-or-stop" counts frames in the slow or stop zone where the present rule is
not met, including frames where the person is hidden, as in the test table.

## Items and hypotheses
Each hypothesis has a numeric criterion fixed here; the report evaluates exactly that criterion.

1. **Scene shift: false positives on the inserted boxes.** Share of FP pixels per class (box,
   robot, obstacle, floor, other), per model; per-episode FPR and FP area against box edge size,
   box colour (luminance, hue), image position and distance from the camera.
   - *H1a:* for P0, P1 and P1_jitter, at least 80% of FP pixels in frames without a person lie on
     the boxes.
   - *H1b:* for P0, P1 and P1_jitter, the per-episode false-present rate is at least 0.9 in at least
     90% of the episodes that have frames without a person, so box size, colour and position do not
     matter for the frame-level outcome.
   - *H1c:* P3 has fewer than 1% of its FP pixels on the boxes.
2. **Present-rule sensitivity (reference only; nothing is selected with it).** FPR, present recall
   and missed slow-or-stop counts for two rules at 1/10/50/100/300 px: total predicted pixels, and
   size of the largest 8-connected component.
   - *H2a:* raising the threshold to 100 px (either rule) leaves P0's FPR above 0.5 on all three
     shift splits.
   - *H2b:* on test_hard, a 50 px largest-component rule removes at least 80% of P1's false-present
     frames.
   - *H2c:* at every threshold, the largest-component rule gives an FPR no higher than the
     total-pixel rule (true by construction at 1 px; the test is whether it is strictly lower at
     10–100 px for P0 and P1 on at least one split).
3. **Camera shift (P0).** Per-episode FP area against the bump angle and translation (Spearman
   rank correlation); FP pixels by class; share of FP pixels within 3 px of a depth edge of the
   calibrated background (edge: depth step above 0.05 m between neighbouring pixels).
   - *H3a:* Spearman ρ between bump angle and mean FP area per frame is at least 0.5.
   - *H3b:* ρ with the translation is lower than with the angle.
   - *H3c:* more than half of the FP pixels lie within 3 px of a background depth edge.
4. **Depth shift (P0).** Per-episode FPR and mean FP area per frame against the noise level and the
   dropout rate; P0's per-episode IoU on the person against the darkest garment's luminance.
   - *H4a:* P0's false-present rate is 1.0 in every episode with frames without a person.
   - *H4b:* Spearman ρ between noise level and mean FP area is at least 0.5, and larger than ρ with
     the dropout rate.
   - *H4c:* P0's person IoU is positively correlated with garment luminance (ρ at least 0.3).
5. **test_hard.**
   - **5a. P0's 44 missed stop frames.** Episodes, frame indices, run lengths, visible person
     pixels, gt_sep_min, nearest body segment, appearance, share of person pixels within 3 px of
     robot pixels, and occlusion (1 − visible / full in-image silhouette) from a mannequin-only
     replay of the affected episodes (no model involved).
     - *H5a-i:* the 44 frames come from at most 3 episodes.
     - *H5a-ii:* in the missed frames, the median share of person pixels within 3 px of robot
       pixels is at least 0.5, and higher than in P0's detected stop frames on test_hard (robot
       removal swallows a person who touches the robot in the image).
   - **5b. P1's 180 false-present frames.** Episodes, H types, run lengths, blob count and size,
     FP pixels by class, light level.
     - *H5b-i:* at least 50% of P1's FP pixels in these frames lie on the robot.
     - *H5b-ii:* at least 70% of the frames come from episodes with light below the test_hard median
       light level.
6. **Temporal structure.** Longest run (frames, and seconds at 10 Hz) of missed slow-or-stop frames
   and of false-present frames per model and split, and the run-length distribution.
   - *H6a:* P0, P1 and P1_jitter have no missed slow-or-stop run longer than 5 frames on test.
   - *H6b:* P0's longest false-present run on every shift split is at least 20 frames (2 s).
   - *H6c:* P3's longest missed slow-or-stop run is at least 10 frames on every split.
7. **Localisation.** Estimated minimum person–robot distance per frame: person side = predicted
   mask pixels with valid depth, back-projected with the calibrated camera (visible surface only);
   robot side = all robot collision geoms (link convex hulls, base, peg) placed by forward kinematics
   at the reported joints, distance computed with `mj_geomDistance` from a point (candidates from a
   surface-sample k-d tree, refined exactly). Compared with gt_sep_min; zones from
   `configs/human.yaml`; a frame with no predicted person pixel is "safe". Also reported: the same
   estimate from the ground-truth mask (oracle, isolates depth and visibility from segmentation),
   and a secondary version whose robot side is the robot's visible depth surface.
   Bias stated in the output: the person's hidden side, mixed edge pixels and depth dropout make the
   estimate an approximation; the visible-surface robot version can only overestimate.
   - *H7a:* with the ground-truth mask and full robot geometry, the median error
     (estimate − gt_sep_min) on test is between 0 and +0.05 m (small, positive: the camera sees the
     person's near side only from one direction).
   - *H7b:* for P0 and P1 on test, zone accuracy from the estimated distance is at least 0.90, and the
     most common error among true-stop frames is "estimated slow".
   - *H7c:* the visible-surface robot version has a larger median error than the full-geometry
     version for every model on test.
8. **Bootstrap.** 2,000 resamples of episodes within each split (seed 0): 95% percentile intervals
   for pooled IoU, present recall, FPR, recall slow, recall stop and missed slow-or-stop count; paired
   P1 − P1_jitter differences using the same resampled episodes for both.
   - *H8a:* on test, the paired P1 − P1_jitter pooled-IoU interval lies above 0.
   - *H8b:* on test_hard, the paired P1 − P1_jitter FPR interval lies above 0 (jitter has fewer false
     detections).
   - *H8c:* on test_shift_scene, the paired FPR interval includes 0.
9. **P3.** FP pixels by class; misses (person visible, present rule not met) by visible pixel count,
   H type, distance, garment luminance and whether the person touches the image border.
   - *H9a:* at least 80% of P3's FP pixels, pooled over all splits, lie on the robot.
   - *H9b:* P3's miss rate is at least twice as high for frames where the person touches the image
     border as for frames where they do not (test split).
   - *H9c:* P3's miss rate falls as visible person pixels grow: lowest-quartile miss rate at least 3×
     the highest-quartile miss rate (test split).
