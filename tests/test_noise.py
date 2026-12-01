import numpy as np

from sim.sensors.noise import DepthNoise, EncoderNoise, FTNoise


def _ft_cfg(**kw):
    c = {"force_noise_std": 0.05, "torque_noise_std": 0.003, "force_bias": [0, 0, 0], "torque_bias": [0, 0, 0],
         "force_drift_std": 0.0, "torque_drift_std": 0.0, "force_limit": 10.0, "torque_limit": 1.0}
    c.update(kw)
    return c


def test_ft_noise_stats_and_seed():
    a = FTNoise(_ft_cfg(), np.random.default_rng(1), 0.01).apply(np.zeros(6))
    b = FTNoise(_ft_cfg(), np.random.default_rng(1), 0.01).apply(np.zeros(6))
    np.testing.assert_array_equal(a, b)
    n = FTNoise(_ft_cfg(), np.random.default_rng(2), 0.01)
    x = np.array([n.apply(np.zeros(6)) for _ in range(4000)])
    assert abs(x[:, 0].std() - 0.05) < 0.005 and abs(x[:, 3].std() - 0.003) < 0.0003


def test_ft_bias_drift_and_saturation():
    n = FTNoise(_ft_cfg(force_noise_std=0.0, torque_noise_std=0.0, force_drift_std=0.1, force_bias=[1, 0, 0]),
                np.random.default_rng(3), 0.01)
    x = np.array([n.apply(np.zeros(6)) for _ in range(1000)])
    assert np.std(x[:, 1]) > 0.01                      # random walk moved
    assert np.all(n.apply(np.full(6, 100.0)) <= np.array([10, 10, 10, 1, 1, 1]) + 1e-12)


def test_depth_noise_grows_with_distance_and_dropout():
    cfg = {"noise_k": 0.002, "dropout_prob": 0.05}
    dn = DepthNoise(cfg, np.random.default_rng(4))
    near = dn.apply(np.full((200, 200), 0.5, np.float32))
    far = dn.apply(np.full((200, 200), 2.0, np.float32))
    assert abs(np.mean(near == 0) - 0.05) < 0.01
    sn, sf = near[near > 0].std(), far[far > 0].std()
    assert abs(sn - 0.002 * 0.25) < 1e-4 and abs(sf - 0.002 * 4) < 4e-4


def test_encoder_noise():
    e = EncoderNoise({"q_noise_std": 1e-4, "qd_noise_std": 1e-3}, np.random.default_rng(5))
    q = np.array([e.apply(np.zeros(7), np.zeros(7))[0] for _ in range(2000)])
    assert abs(q.std() - 1e-4) < 1e-5
