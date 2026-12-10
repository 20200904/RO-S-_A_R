# Analysis: what the numbers show

Simulated Franka Panda (MuJoCo), peg insertion. Every number below is filled in from
`results/*.json` by `scripts/make_analysis.py`. The full tables are in `results/RESULTS_TABLE.md`.
Thresholds were set on val nominal data only. The test splits were scored once.

## What this data can and cannot support
- **False-alarm target.** The test split holds {{B0_test:operating_points/OP-zero/false_alarms/nominal_minutes|.1f}}
  nominal minutes; the held-out-position split holds {{B0_test_heldout_pos:operating_points/OP-zero/false_alarms/nominal_minutes|.1f}}.
  With zero alarm events, the exact Poisson 95% upper bound on the false-alarm rate is
  {{D1_test:operating_points/OP-zero/false_alarms/rate_per_min_ci95/1|.3f}} per minute on test, above the
  target of {{D1_test:operating_points/OP-zero/false_alarms/target_per_min}} per minute. **No detector can be shown
  to meet the "≤ 1 false alarm per 10 nominal minutes" target with this data.** The most the data can say is that
  the observed rates are consistent with the intervals given.
- **Per-type detection rates.** Each fault type has only a few test episodes
  (C1: {{D1_test:operating_points/OP-zero/per_type/C1/n}}, P1: {{D1_test:operating_points/OP-zero/per_type/P1/n}}).
  The intervals are wide, so per-type differences between detectors are not statistically established unless
  they are extreme. Category and all-fault totals are more informative.
- **Thresholds came from {{detector_fit:val_nominal_minutes|.1f}} val nominal minutes.** OP-zero (no val alarms)
  is therefore only loosely constrained. Several detectors that had zero val alarms raised alarms on test
  nominal data (below).

## Robot faults (M, C, P), test split, OP-zero
| Detector | Uses reported joints | Detected within 2 s | Alarm events on test nominal | Median latency (s) |
|---|---|---|---|---|
| B0 | {{B0_test:uses_reported_joints}} | {{B0_test:operating_points/OP-zero/all_robot_faults/detected}}/{{B0_test:operating_points/OP-zero/all_robot_faults/n}} | {{B0_test:operating_points/OP-zero/false_alarms/alarm_events}} | {{B0_test:operating_points/OP-zero/all_robot_faults/latency_median_s|.2f}} |
| B1 | {{B1_test:uses_reported_joints}} | {{B1_test:operating_points/OP-zero/all_robot_faults/detected}}/{{B1_test:operating_points/OP-zero/all_robot_faults/n}} | {{B1_test:operating_points/OP-zero/false_alarms/alarm_events}} | {{B1_test:operating_points/OP-zero/all_robot_faults/latency_median_s|.2f}} |
| D1 | {{D1_test:uses_reported_joints}} | {{D1_test:operating_points/OP-zero/all_robot_faults/detected}}/{{D1_test:operating_points/OP-zero/all_robot_faults/n}} | {{D1_test:operating_points/OP-zero/false_alarms/alarm_events}} | {{D1_test:operating_points/OP-zero/all_robot_faults/latency_median_s|.2f}} |
| D2 | {{D2_test:uses_reported_joints}} | {{D2_test:operating_points/OP-zero/all_robot_faults/detected}}/{{D2_test:operating_points/OP-zero/all_robot_faults/n}} | {{D2_test:operating_points/OP-zero/false_alarms/alarm_events}} | {{D2_test:operating_points/OP-zero/all_robot_faults/latency_median_s|.2f}} |

- **D1 detected the most robot faults on test**: {{D1_test:operating_points/OP-zero/all_robot_faults/detection_rate|pct}}
  (Clopper–Pearson 95% CI {{D1_test:operating_points/OP-zero/all_robot_faults/detection_rate_ci95_clopper_pearson/0|pct}}–{{D1_test:operating_points/OP-zero/all_robot_faults/detection_rate_ci95_clopper_pearson/1|pct}}),
  with {{D1_test:operating_points/OP-zero/false_alarms/alarm_events}} alarm events on test nominal data.
  Its detections are concentrated in the emulated policy errors:
  P1 {{D1_test:operating_points/OP-zero/per_type/P1/detected}}/{{D1_test:operating_points/OP-zero/per_type/P1/n}},
  P2 {{D1_test:operating_points/OP-zero/per_type/P2/detected}}/{{D1_test:operating_points/OP-zero/per_type/P2/n}}.
- **Where D1 fails**:
  - Mechanical faults: {{D1_test:operating_points/OP-zero/per_category/mechanical/detection_rate|pct}}; M1 joint friction
    {{D1_test:operating_points/OP-zero/per_type/M1/detected}}/{{D1_test:operating_points/OP-zero/per_type/M1/n}}.
  - Command injection C1: {{D1_test:operating_points/OP-zero/per_type/C1/detected}}/{{D1_test:operating_points/OP-zero/per_type/C1/n}}.
  - Replay C2: {{D1_test:operating_points/OP-zero/per_type/C2/detected}}/{{D1_test:operating_points/OP-zero/per_type/C2/n}}.
  - For reference, the fitted lag model's median nominal position residual is
    {{detector_fit:D1/lag_median_resid_m|.4f}} m (train nominal).
- **C2 (strongest-case replay) vs the detectors that use reported joints**:
  - B0: {{B0_test:operating_points/OP-zero/per_type/C2/detected}}/{{B0_test:operating_points/OP-zero/per_type/C2/n}}.
  - D2: {{D2_test:operating_points/OP-zero/per_type/C2/detected}}/{{D2_test:operating_points/OP-zero/per_type/C2/n}}.
  - D1, which never reads the reported joints: {{D1_test:operating_points/OP-zero/per_type/C2/detected}}/{{D1_test:operating_points/OP-zero/per_type/C2/n}}.
  - With this few C2 test episodes the difference is not statistically established.
  - B0 and D2 detected C1 in {{B0_test:operating_points/OP-zero/per_type/C1/detected}} and
    {{D2_test:operating_points/OP-zero/per_type/C1/detected}} of {{B0_test:operating_points/OP-zero/per_type/C1/n}} episodes, respectively.
- **B0** (joint tracking error, no lag model):
  - Its val-derived OP-zero threshold is {{detector_fit:thresholds/B0/OP-zero|.4f}} rad. The val-nominal maximum
    that sets it occurred in the `{{detector_fit:threshold_origin/B0/phase}}` phase, i.e. nominal tracking error
    during motion, not during contact.
  - It detected {{B0_test:operating_points/OP-zero/all_robot_faults/detected}} of
    {{B0_test:operating_points/OP-zero/all_robot_faults/n}} robot faults.
  - It still produced {{B0_test:operating_points/OP-zero/false_alarms/alarm_events}} alarm events on test nominal data and
    {{B0_test_heldout_pos:operating_points/OP-zero/false_alarms/alarm_events}} on held-out-position nominal data.
- **B1** (force limit) detected {{B1_test:operating_points/OP-zero/all_robot_faults/detected}}/{{B1_test:operating_points/OP-zero/all_robot_faults/n}},
  with P1 {{B1_test:operating_points/OP-zero/per_type/P1/detected}}/{{B1_test:operating_points/OP-zero/per_type/P1/n}}.
- **D2** (Isolation Forest, all monitor-visible channels) had {{D2_test:operating_points/OP-zero/false_alarms/alarm_events}}
  alarm events on test nominal and detected {{D2_test:operating_points/OP-zero/all_robot_faults/detected}}/{{D2_test:operating_points/OP-zero/all_robot_faults/n}}
  robot faults.
- **Operating points.** The second operating point (OP-5pct) changed totals only slightly:
  - D1: {{D1_test:operating_points/OP-5pct/all_robot_faults/detected}}/{{D1_test:operating_points/OP-5pct/all_robot_faults/n}}
    with {{D1_test:operating_points/OP-5pct/false_alarms/alarm_events}} test alarm events.
  - D2: {{D2_test:operating_points/OP-5pct/all_robot_faults/detected}}/{{D2_test:operating_points/OP-5pct/all_robot_faults/n}}.

## Held-out hole positions (`test_heldout_pos`, OP-zero)
- Robot faults detected:
  - B0: {{B0_test_heldout_pos:operating_points/OP-zero/all_robot_faults/detected}}/{{B0_test_heldout_pos:operating_points/OP-zero/all_robot_faults/n}}
  - B1: {{B1_test_heldout_pos:operating_points/OP-zero/all_robot_faults/detected}}/{{B1_test_heldout_pos:operating_points/OP-zero/all_robot_faults/n}}
  - D1: {{D1_test_heldout_pos:operating_points/OP-zero/all_robot_faults/detected}}/{{D1_test_heldout_pos:operating_points/OP-zero/all_robot_faults/n}}
  - D2: {{D2_test_heldout_pos:operating_points/OP-zero/all_robot_faults/detected}}/{{D2_test_heldout_pos:operating_points/OP-zero/all_robot_faults/n}}
- D1's held-out detections are P2 ({{D1_test_heldout_pos:operating_points/OP-zero/per_type/P2/detected}}/{{D1_test_heldout_pos:operating_points/OP-zero/per_type/P2/n}})
  and M2 ({{D1_test_heldout_pos:operating_points/OP-zero/per_type/M2/detected}}/{{D1_test_heldout_pos:operating_points/OP-zero/per_type/M2/n}}).
  The held-out split contains no P1 episodes.
- Nominal alarm events on held-out positions:
  - B0: {{B0_test_heldout_pos:operating_points/OP-zero/false_alarms/alarm_events}}
  - B1: {{B1_test_heldout_pos:operating_points/OP-zero/false_alarms/alarm_events}}
  - D1: {{D1_test_heldout_pos:operating_points/OP-zero/false_alarms/alarm_events}}
  - D2: {{D2_test_heldout_pos:operating_points/OP-zero/false_alarms/alarm_events}}
- Detection is lower than on the standard test split for every detector. The split is small, and its
  fault mix differs.

## Sensor faults (scored through the health flags, separately)
- **S1 depth dropout**:
  - Flagged within 2 s in {{sensor_health_test:per_type/S1/within_detection_window/detected}}/{{sensor_health_test:per_type/S1/within_detection_window/n}}
    test episodes and {{sensor_health_test_heldout_pos:per_type/S1/within_detection_window/detected}}/{{sensor_health_test_heldout_pos:per_type/S1/within_detection_window/n}}
    held-out episodes.
  - No robot detector alarmed during an active S1 (e.g. D1 {{D1_test:operating_points/OP-zero/alarms_during_sensor_faults/S1/episodes_with_robot_alarm}}/{{D1_test:operating_points/OP-zero/alarms_during_sensor_faults/S1/n}}).
- **S2 F/T bias jump**:
  - Flagged within 2 s in only {{sensor_health_test:per_type/S2/within_detection_window/detected}}/{{sensor_health_test:per_type/S2/within_detection_window/n}}
    (test) and {{sensor_health_test_heldout_pos:per_type/S2/within_detection_window/detected}}/{{sensor_health_test_heldout_pos:per_type/S2/within_detection_window/n}}
    (held-out) episodes.
  - Flagged by episode end in {{sensor_health_test:per_type/S2/by_episode_end/detected}}/{{sensor_health_test:per_type/S2/by_episode_end/n}}
    and {{sensor_health_test_heldout_pos:per_type/S2/by_episode_end/detected}}/{{sensor_health_test_heldout_pos:per_type/S2/by_episode_end/n}},
    with a median latency of {{sensor_health_test:per_type/S2/by_episode_end/latency_median_s|.2f}} s on test.
  - The bias check runs only while free motion is expected, so a jump during insertion is flagged after the peg
    leaves the hole.
- **D1 attributed every S2 to the robot**: {{D1_test:operating_points/OP-zero/alarms_during_sensor_faults/S2/episodes_with_robot_alarm}}/{{D1_test:operating_points/OP-zero/alarms_during_sensor_faults/S2/n}}
  test and {{D1_test_heldout_pos:operating_points/OP-zero/alarms_during_sensor_faults/S2/episodes_with_robot_alarm}}/{{D1_test_heldout_pos:operating_points/OP-zero/alarms_during_sensor_faults/S2/n}}
  held-out S2 episodes raised a D1 robot alarm. In {{D1_test:operating_points/OP-zero/alarms_during_sensor_faults/S2/robot_alarm_before_health_flag}}
  (test) and {{D1_test_heldout_pos:operating_points/OP-zero/alarms_during_sensor_faults/S2/robot_alarm_before_health_flag}}
  (held-out) of them, the D1 alarm came before the F/T bias health flag, so the gating could not freeze D1's
  wrench channel in time. This is a misattribution, not a detection.
- **Health false flags on nominal data**: {{sensor_health_test:false_flags_nominal/flag_events}} events in
  {{sensor_health_test:false_flags_nominal/nominal_minutes|.1f}} test nominal minutes.
