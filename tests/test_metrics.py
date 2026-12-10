"""Metric functions on hand-made toy inputs with known answers."""
import numpy as np
import pytest

from monitor.data import Episode
from monitor.evaluate import (alarms, bootstrap_ci, check_val_only, clopper_pearson, count_events, detect,
                              false_alarms, poisson_ci, robot_detection, thresholds)


def _ep(i, kind, n=100, onset=None):
    return Episode(i, kind, onset, None, {"t": np.arange(1, n + 1) * 0.01},
                   {"label": np.zeros(n, np.int8), "sensor_fault_label": np.zeros(n, np.int8)})


def test_poisson_ci_known_values():
    lo, hi = poisson_ci(0, 1.0)
    assert lo == 0.0 and hi == pytest.approx(3.6889, abs=1e-3)
    lo, hi = poisson_ci(5, 2.0)
    assert lo == pytest.approx(1.6235 / 2, abs=1e-3) and hi == pytest.approx(11.6683 / 2, abs=1e-3)


def test_clopper_pearson_known_values():
    assert clopper_pearson(0, 10) == (0.0, pytest.approx(0.3085, abs=1e-3))
    lo, hi = clopper_pearson(5, 10)
    assert lo == pytest.approx(0.1871, abs=1e-3) and hi == pytest.approx(0.8129, abs=1e-3)
    assert clopper_pearson(10, 10)[1] == 1.0


def test_count_events_rising_edges_and_nan():
    a = alarms(np.array([np.nan, 2, 2, 0, 3, 0, 0, 5]), 1.0)
    assert count_events(a) == 3
    assert count_events(np.array([True, True, False])) == 1


def test_detection_and_latency_toy():
    e = _ep("x", "C1", n=500, onset=100)
    flag = np.zeros(500, bool)
    flag[130] = True
    assert detect(e, flag, 200, 0.01) == (True, pytest.approx(0.30))
    flag[:] = False
    flag[350] = True                         # 2.5 s after onset: outside the 2 s window
    assert detect(e, flag, 200, 0.01)[0] is False
    assert detect(e, flag, None, 0.01)[0] is True


def test_false_alarm_rate_and_episode_fraction_toy():
    eps = [_ep(f"n{i}", "N0", n=6000) for i in range(4)] + [_ep("f", "C1", n=6000, onset=3000)]
    sc = {e.id: np.zeros(6000) for e in eps}
    sc["n0"][[10, 11, 500]] = 5              # two events in one N0 episode
    sc["f"][[100, 4000]] = 5                 # pre-onset alarm counts, post-onset does not
    fa = false_alarms(eps, sc, 1.0, 0.01, 0.1)
    assert fa["nominal_minutes"] == pytest.approx(4 * 1.0 + 0.5)
    assert fa["alarm_events"] == 3 and fa["rate_per_min"] == pytest.approx(3 / 4.5)
    assert fa["n0_episodes_with_alarm"] == 1 and fa["n0_episodes"] == 4
    assert fa["target_supported_by_data"] is False


def test_detection_rate_known():
    eps = [_ep(f"c{i}", "C1", n=500, onset=100) for i in range(4)]
    sc = {e.id: np.zeros(500) for e in eps}
    sc["c0"][150], sc["c1"][120] = 9, 9
    r = robot_detection(eps, sc, 1.0, 200, 0.01, 200, 0)
    s = r["per_type"]["C1"]
    assert s["detected"] == 2 and s["detection_rate"] == 0.5
    assert s["latency_median_s"] == pytest.approx(0.35)
    assert r["per_category"]["cyber_attack"]["n"] == 4


def test_bootstrap_seeded():
    v = list(range(20))
    a = bootstrap_ci(v, np.mean, 300, np.random.default_rng(1))
    b = bootstrap_ci(v, np.mean, 300, np.random.default_rng(1))
    assert a == b and a[0] < np.mean(v) < a[1]


def test_threshold_guard_rejects_non_val():
    eps = [_ep("a", "N0"), _ep("b", "N0")]
    with pytest.raises(ValueError):
        check_val_only([e.id for e in eps], {"a"})
    sc = {"a": np.linspace(0, 1, 100), "b": np.linspace(0, 2, 100)}
    th = thresholds(eps, sc, {"a", "b"}, {"z": {"kind": "max_nominal"}, "q": {"kind": "episode_max_quantile", "q": 0.5}})
    assert th["z"] > 2.0 and th["q"] == pytest.approx(1.5)
    assert not alarms(sc["b"], th["z"]).any()
