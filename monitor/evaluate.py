"""Thresholds (val nominal only) and metrics with confidence intervals.

Alarm = score > threshold (NaN scores never alarm). An alarm *event* is a rising edge;
an alarm already active at the start of a nominal segment counts as one event.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import beta, chi2

ROBOT_CATEGORY = {"M1": "mechanical", "M2": "mechanical", "M3": "mechanical",
                  "C1": "cyber_attack", "C2": "cyber_attack", "C3": "cyber_attack",
                  "P1": "policy_error", "P2": "policy_error"}


# ------------------------------------------------------------------ confidence intervals
def poisson_ci(k: int, exposure: float, conf: float = 0.95) -> tuple[float, float]:
    """Exact (Garwood) CI for a Poisson rate: k events over `exposure` units."""
    a = 1 - conf
    lo = 0.0 if k == 0 else chi2.ppf(a / 2, 2 * k) / 2
    hi = chi2.ppf(1 - a / 2, 2 * k + 2) / 2
    return lo / exposure, hi / exposure


def clopper_pearson(x: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    a = 1 - conf
    lo = 0.0 if x == 0 else float(beta.ppf(a / 2, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(1 - a / 2, x + 1, n - x))
    return lo, hi


def bootstrap_ci(values: list, stat, n_boot: int, rng: np.random.Generator, conf: float = 0.95):
    """Percentile bootstrap over episodes. `values` is a list of per-episode items."""
    if len(values) == 0:
        return float("nan"), float("nan")
    arr = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, len(values), len(values))
        arr[b] = stat([values[i] for i in idx])
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan")
    return float(np.percentile(arr, 100 * (1 - conf) / 2)), float(np.percentile(arr, 100 * (1 + conf) / 2))


# ------------------------------------------------------------------ alarms
def alarms(score: np.ndarray, thr: float) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return np.nan_to_num(score, nan=-np.inf) > thr


def count_events(a: np.ndarray) -> int:
    """Rising edges in a boolean segment (active at start counts as one)."""
    if len(a) == 0:
        return 0
    return int(a[0]) + int(np.sum(a[1:] & ~a[:-1]))


# ------------------------------------------------------------------ thresholds
def check_val_only(ids: list[str], val_ids: set[str]) -> None:
    bad = [i for i in ids if i not in val_ids]
    if bad:
        raise ValueError(f"thresholds may only use val episodes; got {bad[:3]}...")


def thresholds(val_eps: list, scores: dict, val_ids: set[str], op_cfg: dict) -> dict:
    """val_eps: Episode objects of the val split; scores: id -> per-row score."""
    check_val_only([e.id for e in val_eps], val_ids)
    nominal = np.concatenate([scores[e.id][e.nominal_mask()] for e in val_eps])
    nominal = nominal[~np.isnan(nominal)]
    out = {}
    for name, c in op_cfg.items():
        if c["kind"] == "max_nominal":
            m = float(nominal.max())
            out[name] = m + 1e-9 * max(1.0, abs(m))
        elif c["kind"] == "episode_max_quantile":
            ep_max = [np.nanmax(scores[e.id]) for e in val_eps if e.fault_type == "N0"]
            out[name] = float(np.quantile(ep_max, c["q"]))
        else:
            raise ValueError(c["kind"])
    return out


# ------------------------------------------------------------------ metrics
def false_alarms(eps: list, scores: dict, thr: float, dt: float, target_per_min: float) -> dict:
    k, rows = 0, 0
    n0_any = []
    for e in eps:
        m = e.nominal_mask()
        a = alarms(scores[e.id], thr)[m]
        k += count_events(a)
        rows += int(m.sum())
        if e.fault_type == "N0":
            n0_any.append(bool(a.any()))
    minutes = rows * dt / 60.0
    lo, hi = poisson_ci(k, minutes)
    x, n = int(sum(n0_any)), len(n0_any)
    plo, phi = clopper_pearson(x, n)
    return {"nominal_minutes": minutes, "alarm_events": k, "rate_per_min": k / minutes if minutes else float("nan"),
            "rate_per_min_ci95": [lo, hi], "target_per_min": target_per_min,
            "target_supported_by_data": bool(hi <= target_per_min),
            "n0_episodes": n, "n0_episodes_with_alarm": x,
            "n0_episode_alarm_fraction": x / n if n else float("nan"), "n0_episode_alarm_fraction_ci95": [plo, phi]}


def detect(e, flag: np.ndarray, window_rows: int | None, dt: float) -> tuple[bool, float]:
    """Detected if the flag is set at any row in [onset, onset + window) (or until episode end)."""
    lo = e.onset_row
    hi = len(flag) if window_rows is None else min(len(flag), lo + window_rows)
    idx = np.nonzero(flag[lo:hi])[0]
    return (True, float(idx[0] * dt)) if len(idx) else (False, float("nan"))


def _lat_stat(q):
    def f(items):
        lat = [l for d, l in items if d]
        return float(np.percentile(lat, q)) if lat else float("nan")
    return f


def summarize_detection(items: list[tuple[bool, float]], n_boot: int, rng) -> dict:
    n = len(items)
    x = sum(d for d, _ in items)
    lat = [l for d, l in items if d]
    return {"n": n, "detected": int(x), "detection_rate": x / n if n else float("nan"),
            "detection_rate_ci95_bootstrap": list(bootstrap_ci(items, lambda v: float(np.mean([d for d, _ in v])), n_boot, rng)),
            "detection_rate_ci95_clopper_pearson": list(clopper_pearson(int(x), n)),
            "latency_median_s": float(np.median(lat)) if lat else float("nan"),
            "latency_median_s_ci95": list(bootstrap_ci(items, _lat_stat(50), n_boot, rng)),
            "latency_p90_s": float(np.percentile(lat, 90)) if lat else float("nan"),
            "latency_p90_s_ci95": list(bootstrap_ci(items, _lat_stat(90), n_boot, rng))}


def robot_detection(eps: list, scores: dict, thr: float, window_rows: int, dt: float, n_boot: int, seed: int) -> dict:
    per = {}
    for e in eps:
        if e.fault_type in ROBOT_CATEGORY:
            per.setdefault(e.fault_type, []).append(detect(e, alarms(scores[e.id], thr), window_rows, dt))
    rng = np.random.default_rng(seed)
    out = {"per_type": {k: summarize_detection(v, n_boot, rng) for k, v in sorted(per.items())}}
    cats: dict = {}
    for k, v in per.items():
        cats.setdefault(ROBOT_CATEGORY[k], []).extend(v)
    out["per_category"] = {k: summarize_detection(v, n_boot, rng) for k, v in sorted(cats.items())}
    out["all_robot_faults"] = summarize_detection([i for v in per.values() for i in v], n_boot, rng)
    return out


HEALTH_BIT = {"S1": ("depth_health", 4), "S2": ("ft_health", 8)}


def misattribution(eps: list, scores: dict, thr: float) -> dict:
    """Robot-detector alarms while a sensor fault (S1/S2) is active, and whether the first such
    alarm came before the matching sensor-health flag."""
    out = {}
    for kind in ("S1", "S2"):
        ek = [e for e in eps if e.fault_type == kind]
        hits, before = [], 0
        for e in ek:
            m = e.labels["sensor_fault_label"].astype(bool)
            a = alarms(scores[e.id], thr) & m
            hits.append(bool(a.any()))
            if a.any():
                key, bit = HEALTH_BIT[kind]
                f = np.nonzero((e.x[key] & bit) > 0)[0]
                before += int(len(f) == 0 or np.argmax(a) < f[0])
        x, n = int(sum(hits)), len(hits)
        out[kind] = {"n": n, "episodes_with_robot_alarm": x, "fraction": x / n if n else float("nan"),
                     "fraction_ci95": list(clopper_pearson(x, n)), "robot_alarm_before_health_flag": before}
    return out


def threshold_origin(val_eps: list, score: dict) -> dict:
    """Phase (name) and episode where the val-nominal maximum score occurs (sets OP-zero)."""
    best = (-np.inf, None, None)
    for e in val_eps:
        s = np.where(e.nominal_mask(), np.nan_to_num(score[e.id], nan=-np.inf), -np.inf)
        k = int(np.argmax(s))
        if s[k] > best[0]:
            best = (float(s[k]), e.id, int(e.x["phase"][k]))
    names = ["settle", "approach", "align", "insert", "hold", "retract"]
    return {"val_nominal_max": best[0], "episode": best[1], "phase": names[best[2]]}
