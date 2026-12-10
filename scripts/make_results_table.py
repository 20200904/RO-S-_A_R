"""results/*.json -> results/RESULTS_TABLE.md (fully generated, no hand-typed numbers)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DETECTORS = ["B0", "B1", "D1", "D2"]
TYPES = ["M1", "M2", "M3", "C1", "C2", "C3", "P1", "P2"]
CATS = ["mechanical", "cyber_attack", "policy_error"]


def load(det, split):
    return json.loads((RESULTS / f"{det}_{split}.json").read_text())


def pct(x):
    return "n/a" if x != x else f"{100 * x:.0f}%"


def ci_pct(c):
    return "n/a" if c[0] != c[0] else f"[{100 * c[0]:.0f}, {100 * c[1]:.0f}]"


def sec(x):
    return "–" if x != x else f"{x:.2f}"


def split_section(split: str) -> list[str]:
    R = {d: load(d, split) for d in DETECTORS}
    ops = list(R["B0"]["operating_points"])
    L = [f"## Split: `{split}` ({R['B0']['n_episodes']} episodes)", ""]
    L += ["### False alarms on nominal time (N0 episodes + pre-onset rows)", "",
          "| Detector | OP | Nominal min | Alarm events | Rate /min [exact Poisson 95% CI] | Data supports ≤ target? | "
          "N0 episodes with alarm [Clopper–Pearson 95% CI] |", "|---|---|---|---|---|---|---|"]
    for d in DETECTORS:
        for op in ops:
            f = R[d]["operating_points"][op]["false_alarms"]
            L.append(f"| {d} | {op} | {f['nominal_minutes']:.1f} | {f['alarm_events']} | {f['rate_per_min']:.3f} "
                     f"[{f['rate_per_min_ci95'][0]:.3f}, {f['rate_per_min_ci95'][1]:.3f}] | "
                     f"{'yes' if f['target_supported_by_data'] else 'no'} (target {f['target_per_min']}/min) | "
                     f"{f['n0_episodes_with_alarm']}/{f['n0_episodes']} = {pct(f['n0_episode_alarm_fraction'])} "
                     f"{ci_pct(f['n0_episode_alarm_fraction_ci95'])} |")
    L += ["", "### Detection rate within 2 s of onset, per fault type: detected/n [Clopper–Pearson 95% CI]", "",
          "With only a few episodes per type the percentile bootstrap collapses to [0, 0] or [100, 100] for 0/n or n/n, "
          "so exact Clopper–Pearson intervals are shown here; bootstrap CIs are in the JSON.", ""]
    hdr = "| Type | " + " | ".join(f"{d} {op}" for d in DETECTORS for op in ops) + " |"
    L += [hdr, "|---" * (1 + len(DETECTORS) * len(ops)) + "|"]
    for t in TYPES + ["__all__"]:
        cells = []
        for d in DETECTORS:
            for op in ops:
                o = R[d]["operating_points"][op]
                s = o["all_robot_faults"] if t == "__all__" else o["per_type"].get(t)
                cells.append("–" if s is None else f"{s['detected']}/{s['n']} {ci_pct(s['detection_rate_ci95_clopper_pearson'])}")
        L.append(f"| {'all robot faults' if t == '__all__' else t} | " + " | ".join(cells) + " |")
    L += ["", "### Detection rate per category: rate, bootstrap 95% CI / Clopper–Pearson 95% CI", "", hdr, "|---" * (1 + len(DETECTORS) * len(ops)) + "|"]
    for c in CATS:
        cells = []
        for d in DETECTORS:
            for op in ops:
                s = R[d]["operating_points"][op]["per_category"].get(c)
                cells.append("–" if s is None else f"{pct(s['detection_rate'])} {ci_pct(s['detection_rate_ci95_bootstrap'])} / "
                             f"{ci_pct(s['detection_rate_ci95_clopper_pearson'])}")
        L.append(f"| {c} | " + " | ".join(cells) + " |")
    L += ["", "### Detection latency, all robot faults (detected episodes only), seconds", "",
          "| Detector | OP | Detected | Median [95% CI] | p90 [95% CI] |", "|---|---|---|---|---|"]
    for d in DETECTORS:
        for op in ops:
            s = R[d]["operating_points"][op]["all_robot_faults"]
            L.append(f"| {d} | {op} | {s['detected']}/{s['n']} | {sec(s['latency_median_s'])} "
                     f"[{sec(s['latency_median_s_ci95'][0])}, {sec(s['latency_median_s_ci95'][1])}] | "
                     f"{sec(s['latency_p90_s'])} [{sec(s['latency_p90_s_ci95'][0])}, {sec(s['latency_p90_s_ci95'][1])}] |")
    L += ["", "### Robot-detector alarms while a sensor fault is active (misattribution)", "",
          "| Detector | OP | S1 episodes with robot alarm | S2 episodes with robot alarm |", "|---|---|---|---|"]
    for d in DETECTORS:
        for op in ops:
            m = R[d]["operating_points"][op]["alarms_during_sensor_faults"]
            L.append(f"| {d} | {op} | {m['S1']['episodes_with_robot_alarm']}/{m['S1']['n']} | "
                     f"{m['S2']['episodes_with_robot_alarm']}/{m['S2']['n']} |")
    sh = json.loads((RESULTS / f"sensor_health_{split}.json").read_text())
    L += ["", "### Sensor-health flags (S1/S2 scored separately)", "",
          "| Fault | Flagged within 2 s | Flagged by episode end | Median latency (s, by end) |", "|---|---|---|---|"]
    for k, v in sh["per_type"].items():
        w, e = v["within_detection_window"], v["by_episode_end"]
        L.append(f"| {k} | {w['detected']}/{w['n']} | {e['detected']}/{e['n']} | {sec(e['latency_median_s'])} |")
    f = sh["false_flags_nominal"]
    L += ["", f"Health false flags on nominal time: {f['flag_events']} events in {f['nominal_minutes']:.1f} min "
          f"(rate {f['rate_per_min']:.3f}/min, 95% CI [{f['rate_per_min_ci95'][0]:.3f}, {f['rate_per_min_ci95'][1]:.3f}]).", ""]
    return L


def main() -> str:
    fit = json.loads((RESULTS / "detector_fit.json").read_text())
    b = load("B0", "test")
    ch = b["config"]["channels"]
    L = ["<!-- generated by scripts/make_results_table.py from results/*.json; do not edit by hand -->",
         "# Results: simulated Franka Panda (MuJoCo) motion monitor", "",
         f"Dataset `{b['dataset_sha256'][:12]}…`, seed {b['seed']}, generated {b['timestamp_utc']}. Thresholds "
         f"from val nominal only ({fit['val_nominal_minutes']:.1f} nominal minutes); fitting on "
         f"{fit['train_nominal_episodes']} train-nominal episodes.", "",
         "## Detector × channels used", "",
         "| Detector | Channels | Uses reported joint states | Description |", "|---|---|---|---|"]
    for d in DETECTORS + ["sensor_health"]:
        L.append(f"| {d} | {', '.join(ch[d]['inputs'])} | {'yes' if ch[d]['uses_reported_joints'] else 'no'} | {ch[d]['description']} |")
    L += ["", "Operating points: **OP-zero** = smallest threshold with zero alarm events on val nominal; "
          "**OP-5pct** = 95th percentile of per-episode max score over val N0 episodes.", ""]
    for split in b["config"]["splits_to_score"]:
        L += split_section(split)
    text = "\n".join(L) + "\n"
    (RESULTS / "RESULTS_TABLE.md").write_text(text)
    return text


if __name__ == "__main__":
    sys.stdout.write(main())
