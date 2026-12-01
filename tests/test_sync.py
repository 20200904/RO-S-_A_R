import numpy as np

from sim.sensors.sync import depth_kin_residual, hold_latest


def test_sync_on_removes_delay_error():
    v, delay = 0.2, 0.05                               # m/s, s
    t = np.arange(0, 2, 0.01)
    kin = np.column_stack([v * t, np.zeros_like(t), np.zeros_like(t)])
    tc = np.arange(0.1, 1.9, 0.1)
    depth = np.column_stack([v * tc, np.zeros_like(tc), np.zeros_like(tc)])   # perfect measurement
    on = depth_kin_residual(t, kin, tc, tc + delay, depth, "on")
    off = depth_kin_residual(t, kin, tc, tc + delay, depth, "off")
    assert on.max() < 1e-9
    np.testing.assert_allclose(off, v * delay, atol=1e-9)


def test_hold_latest_uses_arrival_time():
    grid = np.array([0.0, 0.1, 0.15, 0.2, 0.25])
    vals, stamp = hold_latest(grid, np.array([0.15, 0.25]), np.array([[1.0], [2.0]]), np.array([0.1, 0.2]))
    assert np.isnan(vals[0, 0]) and np.isnan(vals[1, 0])
    np.testing.assert_array_equal(vals[2:, 0], [1.0, 1.0, 2.0])
    np.testing.assert_array_equal(stamp[2:], [0.1, 0.1, 0.2])
