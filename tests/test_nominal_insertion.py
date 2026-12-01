import numpy as np

from sim.episode import run_episode


def test_nominal_insertion_fixed_seed(scene, truth_calib):
    ep = run_episode(scene, truth_calib, base_seed=99, index=0, camera=None)
    S, M = ep["streams"], ep["meta"]
    assert M["success"], M
    n = len(S["t"])
    assert S["q_intended"].shape == (n, 7) and S["ft_raw"].shape == (n, 6)
    np.testing.assert_array_equal(S["q_intended"], S["q_executed"])    # nominal: no command tampering
    assert np.all(S["label"] == 0)
    # F/T rises at contact: compensated force in contact > free-motion level
    f = np.linalg.norm(S["ft_comp"][:, :3], axis=1)
    c = S["gt_contact"].astype(bool)
    assert c.any() and f[c].max() > 5 * np.median(f[~c])


def test_same_seed_same_episode(scene, truth_calib):
    a = run_episode(scene, truth_calib, 5, 1, None)["streams"]
    b = run_episode(scene, truth_calib, 5, 1, None)["streams"]
    for k in ("q_reported", "ft_raw", "gt_tip_pos"):
        np.testing.assert_array_equal(a[k], b[k])
