"""Day-2 acceptance: each injector changes only what it should, and label onset == injection row."""
import numpy as np
import pytest

from sim.episode import run_episode
from sim.faults import ROBOT_FAULTS, SENSOR_FAULTS

IDX = 3
ROBOT_STREAMS = ["q_intended", "q_executed", "q_reported", "qd_reported", "gt_qpos", "gt_tip_pos",
                 "gt_contact_wrench", "ft_raw", "tip_fk_intended"]
FT_STREAMS = {"ft_raw", "ft_comp", "ft_comp_tip", "ft_health"}


@pytest.fixture(scope="module")
def nominal(scene, truth_calib):
    return run_episode(scene, truth_calib, 1234, IDX, None)


@pytest.fixture(scope="module")
def nominal_cam(scene, truth_calib, camera):
    return run_episode(scene, truth_calib, 1234, IDX, camera)


def _first_diff(a, b):
    d = np.any(a != b, axis=tuple(range(1, a.ndim))) if a.ndim > 1 else (a != b)
    return int(np.argmax(d)) if d.any() else None


def _run(scene, truth_calib, kind, nominal, camera=None):
    rec = nominal["streams"] if kind == "C2" else None
    return run_episode(scene, truth_calib, 1234, IDX, camera, kind, recording=rec)


@pytest.mark.parametrize("kind", ROBOT_FAULTS + ("S2",))
def test_pre_onset_identical_and_label_onset(scene, truth_calib, nominal, kind):
    ep = _run(scene, truth_calib, kind, nominal)
    S, N, k_on = ep["streams"], nominal["streams"], ep["meta"]["onset_row"]
    for key in N:
        np.testing.assert_array_equal(S[key][:k_on], N[key][:k_on], err_msg=f"{kind}: {key} changed before onset")
    lab = S["sensor_fault_label"] if kind in SENSOR_FAULTS else S["label"]
    other = S["label"] if kind in SENSOR_FAULTS else S["sensor_fault_label"]
    assert int(np.argmax(lab)) == k_on and lab[k_on - 1] == 0 and not other.any()
    # the injected effect starts on the labelled row: some stream differs at exactly k_on
    assert min(d for d in (_first_diff(S[k], N[k]) for k in ROBOT_STREAMS) if d is not None) == k_on
    k_end = ep["meta"]["end_row"]
    if k_end is not None:
        assert lab[k_on:k_end].all() and not lab[k_end:].any()
    else:
        assert lab[k_on:].all()


EXPECT = {  # kind: (streams that must stay identical to nominal over the whole episode, stream that must change at k_on)
    "M1": (["q_intended", "q_executed"], "gt_qpos"),
    "M2": (["q_intended", "q_executed"], "gt_qpos"),
    "M3": (["q_intended", "q_executed"], "gt_tip_pos"),
    "C1": (["q_intended"], "q_executed"),
    "C2": (["q_intended", "q_reported", "qd_reported"], "q_executed"),
    "C3": (["q_intended"], "q_executed"),
    "P1": ([], "q_intended"),
    "P2": ([], "q_intended"),
    "S2": ([k for k in ["q_intended", "q_executed", "q_reported", "qd_reported", "gt_qpos", "gt_tip_pos",
                        "gt_contact_wrench", "tip_fk_intended", "tip_fk_reported"]], "ft_raw"),
}


@pytest.mark.parametrize("kind", list(EXPECT))
def test_injector_changes_only_its_channel(scene, truth_calib, nominal, kind):
    ep = _run(scene, truth_calib, kind, nominal)
    S, N, k_on = ep["streams"], nominal["streams"], ep["meta"]["onset_row"]
    same, changed = EXPECT[kind]
    for key in same:
        np.testing.assert_array_equal(S[key], N[key], err_msg=f"{kind} changed {key}")
    assert _first_diff(S[changed], N[changed]) == k_on
    if kind == "C1":
        j = ep["meta"]["params"]["joint"]
        d = S["q_executed"] - S["q_intended"]
        assert np.all(np.delete(d, j, axis=1) == 0) and abs(d[-1, j]) == pytest.approx(abs(ep["meta"]["params"]["offset"]))
    if kind == "S2":
        jump = np.concatenate([ep["meta"]["params"]["force_jump"], ep["meta"]["params"]["torque_jump"]])
        np.testing.assert_allclose(S["ft_raw"][k_on:] - N["ft_raw"][k_on:], np.tile(jump, (len(S["t"]) - k_on, 1)),
                                   atol=1e-9)


def test_s1_changes_only_depth_during_burst(scene, truth_calib, nominal_cam, camera):
    ep = _run(scene, truth_calib, "S1", nominal_cam, camera)
    S, N = ep["streams"], nominal_cam["streams"]
    D, ND = ep["depth"], nominal_cam["depth"]
    k_on, k_end = ep["meta"]["onset_row"], ep["meta"]["end_row"]
    for key in N:
        if key in ("depth_tip_est", "depth_stamp", "sensor_fault_label"):
            continue
        np.testing.assert_array_equal(S[key], N[key], err_msg=f"S1 changed {key}")
    row = np.round(D["t_capture"] / 0.01).astype(int) - 1
    in_burst = (row >= k_on) & (row < k_end)
    assert in_burst.any()
    for i in np.nonzero(~in_burst)[0]:
        np.testing.assert_array_equal(D["frame"][i], ND["frame"][i])
    assert np.all(D["dropout_frac"][in_burst] > ND["dropout_frac"][in_burst])
    assert np.all(D["health"][in_burst] & 4)        # sensor-health flags the dropout
    assert int(np.argmax(S["sensor_fault_label"])) == k_on and not S["label"].any()


def test_nominal_has_no_labels_or_health_flags(nominal):
    S = nominal["streams"]
    assert not S["label"].any() and not S["sensor_fault_label"].any() and not S["ft_health"].any()


def test_s2_raises_ft_bias_health_flag(scene, truth_calib, nominal):
    ep = _run(scene, truth_calib, "S2", nominal)
    assert np.any(ep["streams"]["ft_health"] & 8)
