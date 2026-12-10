import ast
from pathlib import Path

import numpy as np

from monitor.baselines import b0_score, causal_mean
from monitor.residual import Profile, lag_predict

ROOT = Path(__file__).resolve().parents[1]


def test_lag_fit_recovers_synthetic_lag():
    from monitor.residual import D1
    dt = 0.01
    t = np.arange(600) * dt
    eps = []
    for s in range(3):
        tip = np.column_stack([0.1 * np.sin(1.3 * t + s), 0.05 * np.cos(0.7 * t), 0.2 - 0.02 * t])
        true = lag_predict(tip, 0.07, 0.03, dt)
        stamp = np.full(600, np.nan)
        est = np.full((600, 3), np.nan)
        for k in range(9, 600, 10):          # frames captured at row k, arrive 5 rows later
            a = min(k + 5, 599)
            stamp[a:] = (k + 1) * dt
            est[a:] = true[k]
        phase = np.minimum(t // 1.0, 5).astype(int)
        eps.append({"t": t + dt, "phase": phase, "tip_fk_intended": tip, "depth_stamp": stamp, "depth_tip_est": est,
                    "ft_raw": np.zeros((600, 6)), "R_intended": np.tile(np.eye(3), (600, 1, 1))})
    cfg = {"lag_T_grid": [0.0, 0.15, 0.01], "lag_d_grid": [0.0, 0.06, 0.01], "time_bins": 4,
           "pos_std_floor": 0.001, "force_std_floor": 0.3, "cusum_k_percentile": 99}
    cal = {"mass": 0.0, "com": [0, 0, 0], "force_bias": [0, 0, 0], "torque_bias": [0, 0, 0]}
    d1 = D1(cfg, [1.0] * 6, cal, dt).fit(eps)
    assert abs(d1.T - 0.07) < 0.011 and abs(d1.d - 0.03) < 0.011


def test_cusum_alarms_on_step_not_on_noise():
    from monitor.residual import D1
    d1 = D1({"time_bins": 1}, [10.0] * 6, {"mass": 0.0, "com": [0, 0, 0], "force_bias": [0, 0, 0],
                                          "torque_bias": [0, 0, 0]}, 0.01)
    d1.T = d1.d = 0.0
    d1.pos_prof = Profile().fit(np.zeros(10, int), np.zeros((10, 3)), 6, 0.001)
    rng = np.random.default_rng(0)
    d1.wr_prof = Profile().fit(np.zeros(1000, int), rng.normal(0, 1, (1000, 3)), 6, 0.3)
    d1.k_pos = d1.k_wr = 3.0
    n = 400
    ft = np.zeros((n, 6))
    ft[:, :3] = rng.normal(0, 1, (n, 3))
    ft[200:, 2] += 8.0                                   # step in Fz
    x = {"t": np.arange(n) * 0.01, "phase": np.zeros(n, int), "tip_fk_intended": np.zeros((n, 3)),
         "depth_stamp": np.full(n, np.nan), "depth_tip_est": np.full((n, 3), np.nan), "ft_raw": ft,
         "R_intended": np.tile(np.eye(3), (n, 1, 1)), "depth_health": np.zeros(n, int), "ft_health": np.zeros(n, int)}
    s = d1.score(x)
    assert s[:200].max() < 10 and s[210] > 30
    x["ft_health"][200:] = 8                             # broken F/T: channel frozen, no robot alarm
    assert d1.score(x)[-1] == s[199]


def test_b0_and_causal_mean():
    np.testing.assert_allclose(causal_mean(np.array([1.0, 3.0, 5.0]), 2), [1.0, 2.0, 4.0])
    x = {"q_intended": np.zeros((3, 7)), "q_reported": np.zeros((3, 7))}
    x["q_reported"][2, 4] = 0.01
    assert b0_score(x, {"smooth_s": 0.01})[2] == 0.01


def test_detectors_never_read_ground_truth():
    """No monitor module may reference gt_* columns."""
    for f in (ROOT / "monitor").glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert not node.value.startswith("gt_"), f"{f.name} references {node.value}"
