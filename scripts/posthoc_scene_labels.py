"""Stage B of the M3 post-hoc analysis: what lies under each pixel of every test frame
(simulated Franka Panda, MuJoCo). No model is involved.

MuJoCo segmentation at the TRUE camera pose, robot at the reported joints, person hidden, inserted
boxes placed as in the manifest. Classes: posthoc_common.LABELS.

  .venv/bin/python scripts/posthoc_scene_labels.py
Writes runs/posthoc/labels/<split>.npz (one uint8 array per episode) + .json; resumable per split.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from posthoc_common import LABELS, RUNS, SPLITS, provenance, write_json  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data.build_human_shift import shift_configs  # noqa: E402
from perception.data import HumanData  # noqa: E402
from sim.scene import GROUP_CLUTTER, GROUP_ENV, GROUP_PEG, build_scene, load_config  # noqa: E402

Q = [f"q_reported_{i}" for i in range(7)]


class Labeller:
    def __init__(self):
        h = shift_configs(load_config("human.yaml"), load_config("human_shift.yaml"))["base"]
        self.sc = sc = build_scene(human_cfg=h)
        self.m, self.d = sc.model, mujoco.MjData(sc.model)
        self.cfg = h["safety_camera"]
        self.cam = sc.human.safety_cam_id
        self.r = mujoco.Renderer(self.m, self.cfg["height"], self.cfg["width"])
        self.r.enable_segmentation_rendering()
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = 0
        for g in (GROUP_ENV, GROUP_PEG, 2, GROUP_CLUTTER):        # env, peg, panda visual, boxes; not the person
            self.opt.geomgroup[g] = 1
        m = self.m
        robot_root = {int(m.body_rootid[m.geom_bodyid[g]]) for g in sc.robot_geoms}
        cls = np.full(m.ngeom + 1, LABELS.index("other"), np.uint8)
        for g in range(m.ngeom):
            name = m.geom(g).name
            if int(m.body_rootid[m.geom_bodyid[g]]) in robot_root:
                cls[g] = LABELS.index("robot")
            elif name == "obstacle":
                cls[g] = LABELS.index("obstacle")
            elif name.startswith("clutter_"):
                cls[g] = LABELS.index("box")
            elif name == "floor":
                cls[g] = LABELS.index("floor")
        cls[-1] = LABELS.index("none")
        self.cls = cls
        self.park = {g: (m.geom_pos[g].copy(), m.geom_size[g].copy(), float(m.geom_rbound[g]))
                     for g in range(m.ngeom) if m.geom(g).name.startswith("clutter_")}

    def episode(self, e: dict, q: np.ndarray) -> np.ndarray:
        m, h = self.m, e["human"]
        for g, (p, s, rb) in self.park.items():
            m.geom_pos[g], m.geom_size[g], m.geom_rbound[g] = p, s, rb
        for i, b in enumerate(h.get("shift", {}).get("boxes", [])):
            g = m.geom(f"clutter_{i}").id
            m.geom_pos[g], m.geom_size[g] = [b["xy"][0], b["xy"][1], b["half"][2]], b["half"]
            m.geom_rbound[g] = float(np.linalg.norm(b["half"]))
        m.cam_pos[self.cam], m.cam_quat[self.cam] = h["true_cam_pos"], h["true_cam_quat"]
        out = np.empty((len(q), self.cfg["height"], self.cfg["width"]), np.uint8)
        for k, qk in enumerate(q):
            self.d.qpos[:7] = qk
            mujoco.mj_kinematics(m, self.d)
            mujoco.mj_camlight(m, self.d)
            self.r.update_scene(self.d, camera="safety_cam", scene_option=self.opt)
            seg = self.r.render()
            ids = np.where((seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (seg[..., 0] >= 0), seg[..., 0], -1)
            out[k] = self.cls[ids]
        return out


def main() -> None:
    prov = provenance()
    hd = HumanData(load_config("perception.yaml"))
    lab = Labeller()
    (RUNS / "labels").mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        side = RUNS / "labels" / f"{split}.json"
        if side.exists():
            print(f"labels {split}: done, skipped", flush=True)
            continue
        t0, arrays, counts = time.time(), {}, np.zeros(len(LABELS), np.int64)
        for i, e in enumerate(hd.episodes(split)):
            f = hd.load_frames(e["id"])
            q = pd.read_parquet(hd.path(e["id"], ".parquet"), columns=Q).to_numpy()[f["row"]]
            arrays[f"l_{e['id']}"] = a = lab.episode(e, q)
            counts += np.bincount(a.ravel(), minlength=len(LABELS))
            if (i + 1) % 20 == 0:
                print(f"  labels {split}: {i + 1}/{len(hd.episodes(split))} episodes", flush=True)
        np.savez_compressed(RUNS / "labels" / f"{split}.npz", **arrays)
        write_json(side, {**prov, "split": split, "classes": list(LABELS), "pixel_counts": counts.tolist(),
                          "camera": "true pose (manifest true_cam_*)", "robot": "reported joints at each frame's row",
                          "wall_s": time.time() - t0})
        print(f"labels {split}: written ({time.time() - t0:.0f} s)", flush=True)
    lab.r.close()


if __name__ == "__main__":
    main()
