"""Perception (M3): metrics, P0 on a synthetic scene, U-Net shapes, streaming loader."""
import json

import numpy as np
import pytest

from perception.metrics import Records, pooled_iou, present_threshold, summarise
from perception.p0_depth import detect, detect_grid, param_grid


def test_records_and_metrics():
    r = Records(1)
    gt = np.zeros((3, 4, 4), bool)
    gt[0, :2, :2] = True                       # 4 px human, frame 0
    gt[1, 0, 0] = True                         # 1 px human, frame 1
    pred = np.zeros((1, 3, 4, 4), bool)
    pred[0, 0, :2, :1] = True                  # half of frame 0
    pred[0, 2, 3, 3] = True                    # false pixel on frame 2 (no human)
    r.add("e", "H3", np.array([2, 1, 0]), gt, pred)
    a = r.arrays()
    assert pooled_iou(a)[0] == pytest.approx(2 / 6)
    m = summarise(a, 0, 1)["overall"]
    assert m["present_recall"] == 0.5 and m["present_precision"] == 0.5 and m["false_present_rate"] == 1.0
    assert m["recall_stop"] == 1.0 and m["recall_slow"] == 0.0 and m["recall_slow_or_stop"] == 0.5
    assert present_threshold(a["pred_px"][:, 0], a["gt_px"], [1, 2, 3], 0.0) == (2, 0.0)


def _scene():
    bg = np.full((40, 50), 3.0, np.float32)
    rd = np.zeros_like(bg)
    rd[5:15, 5:15] = 2.0                       # robot block
    d = bg.copy()
    d[5:15, 5:15] = 2.0
    d[20:35, 30:40] = 2.5                      # person block
    d[2, 45] = 1.0                             # single speckle
    gt = np.zeros(bg.shape, bool)
    gt[20:35, 30:40] = True
    return d, bg, rd, gt


P = {"k_sigma": 4.0, "fg_min": 0.05, "robot_tol": 0.1, "robot_dilate": 1, "min_area": 10}


def test_p0_removes_robot_and_speckle():
    d, bg, rd, gt = _scene()
    m = detect(d, bg, rd, P, noise_k=0.002)
    assert (m == gt).all()


def test_p0_keeps_person_in_front_of_robot():
    d, bg, rd, gt = _scene()
    d[8:12, 8:14] = 1.5                        # hand 0.5 m in front of the robot surface
    m = detect(d, bg, rd, {**P, "min_area": 5}, noise_k=0.002)
    assert m[8:12, 8:14].all() and not m[5:7, 5:15].any()


def test_p0_grid_matches_single():
    d, bg, rd, _ = _scene()
    grid = {"k_sigma": [3.0, 4.0], "fg_min": [0.05], "robot_tol": [0.1, 0.3], "robot_dilate": [1, 2], "min_area": [5, 10]}
    params, masks = detect_grid(d, bg, rd, grid, 0.002)
    assert [tuple(sorted(p.items())) for p in params] == [tuple(sorted(p.items())) for p in param_grid(grid)]
    for p, m in zip(params, masks):
        assert (m == detect(d, bg, rd, p, 0.002)).all()


torch = pytest.importorskip("torch")


def test_unet_shapes_and_loss():
    from perception.models import UNet, seg_loss
    m = UNet(4, 8, 3)
    y = m(torch.zeros(2, 4, 120, 160))
    assert y.shape == (2, 1, 120, 160)
    t = torch.zeros_like(y)
    assert torch.isfinite(seg_loss(y, t, 3.0, 1.0))


def _tiny_data(tmp_path):
    from perception.data import HumanData
    from data.build_dataset import write_npz_deterministic
    rng = np.random.default_rng(0)
    eps = []
    for i in range(3):
        write_npz_deterministic({"rgb": rng.integers(0, 255, (5, 6, 8, 3), dtype=np.uint8),
                                 "depth": rng.random((5, 6, 8)).astype(np.float16),
                                 "mask": (rng.random((5, 6, 8)) > 0.5).astype(np.uint8),
                                 "gt_zone": np.zeros(5, np.int8), "row": np.arange(5), "t": np.arange(5.0)},
                                tmp_path / f"E{i}_frames.npz")
        eps.append({"id": f"E{i}", "n_frames": 5, "files": {}})
    (tmp_path / "m.json").write_text(json.dumps({"episodes": eps, "dataset_sha256": ""}))
    (tmp_path / "s.json").write_text(json.dumps({"splits": {"train": ["E0", "E1", "E2"]}}))
    hd = HumanData({"data": {"root": str(tmp_path), "manifest": str(tmp_path / "m.json"), "splits": str(tmp_path / "s.json")}})
    return hd, {"rgb_mean": [0.5] * 3, "rgb_std": [0.25] * 3, "depth_mean": 0.5, "depth_std": 0.3}


def test_frame_stream_is_reproducible_and_bounded(tmp_path):
    from perception.data import FrameStream
    hd, norm = _tiny_data(tmp_path)
    fs = FrameStream(hd, hd.splits["train"], norm, True, seed=1, buffer_episodes=2, hflip=0.5)
    a = [x for x, _ in fs]
    b = [x for x, _ in fs]
    assert len(a) == 15 and a[0].shape == (4, 6, 8) and all(torch.equal(x, y) for x, y in zip(a, b))
    fs.set_epoch(1)
    assert not all(torch.equal(x, y) for x, y in zip(a, list(x for x, _ in fs)))


def test_epoch_reaches_loader_workers(tmp_path):
    """The training loader must reshuffle per epoch with workers (no persistent workers)."""
    from torch.utils.data import DataLoader
    from perception.data import FrameStream
    hd, norm = _tiny_data(tmp_path)
    fs = FrameStream(hd, hd.splits["train"], norm, False, seed=1, buffer_episodes=2, hflip=0.5)
    dl = DataLoader(fs, batch_size=None, num_workers=2, persistent_workers=False)
    a = [x for x, _ in dl]
    fs.set_epoch(1)
    b = [x for x, _ in dl]
    assert len(a) == len(b) == 15 and not all(torch.equal(x, y) for x, y in zip(a, b))
    import inspect, scripts.train_perception as tp
    assert "persistent_workers=False" in inspect.getsource(tp.main).split("tl = DataLoader")[1].split("\n")[0]
