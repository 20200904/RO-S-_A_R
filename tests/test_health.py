import numpy as np

from sim.sensors.health import SensorHealth


def _h(scene):
    return SensorHealth(scene.sensor_cfg["health"], scene.sensor_cfg["ft"])


def test_frozen_ft_detected_but_not_live_noise(scene, rng):
    h = _h(scene)
    flags = [h.update_ft(rng.normal(0, 0.05, 6)) for _ in range(50)]
    assert not any(f["ft_frozen"] for f in flags)
    flags = [h.update_ft(np.full(6, 0.3)) for _ in range(scene.sensor_cfg["health"]["frozen_window"])]
    assert flags[-1]["ft_frozen"] and not flags[0]["ft_frozen"]


def test_saturation_detected(scene):
    h = _h(scene)
    lim = scene.sensor_cfg["ft"]["force_limit"]
    assert not h.update_ft(np.array([0.5 * lim, 0, 0, 0, 0, 0]))["ft_saturated"]
    assert h.update_ft(np.array([0, lim, 0, 0, 0, 0]))["ft_saturated"]


def test_depth_dropout_detected(scene):
    h = _h(scene)
    img = np.ones((64, 64), np.float32)
    assert not h.update_depth(img)["depth_dropout"]
    img[:32] = 0
    f = h.update_depth(img)
    assert f["depth_dropout"] and abs(f["depth_dropout_frac"] - 0.5) < 1e-9
    assert SensorHealth.code(f) == 4
