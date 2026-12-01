import mujoco
import numpy as np

from sim.episode import Rig, episode_rng
from sim.sensors.depth import backproject
from sim.sensors.ft import read_wrench


def test_scene_loads(scene):
    m = scene.model
    assert m.opt.timestep == scene.task_cfg["sim"]["timestep"]
    assert m.nsensor == 2 and m.nsensordata == 6
    assert len(scene.arm_qadr) == 7
    assert m.camera("depth_cam").id == scene.cam_id


def test_ft_static_reads_weight_in_newtons(scene):
    rig = Rig(scene, episode_rng(0, 0))
    for _ in range(30):
        s = rig.tick(rig.q_cmd)
    w = read_wrench(scene.model, rig.d)
    assert w.shape == (6,) and s["ft"].shape == (6,)
    R = rig.d.site_xmat[scene.ft_site].reshape(3, 3)
    np.testing.assert_allclose(R @ w[:3], [0, 0, -9.81 * scene.peg_mass], atol=0.02)


def test_depth_shape_and_metres(scene, camera):
    d = mujoco.MjData(scene.model)
    scene.reset(d)
    img = camera.render(d, env_only=True)
    cfg = scene.sensor_cfg["depth"]
    assert img.shape == (cfg["height"], cfg["width"]) and img.dtype == np.float32
    # bottom row sees the floor: back-projected points must lie on z = 0 (metres)
    mask = np.zeros_like(img, bool)
    mask[-1, :] = True
    p_cam = backproject(img, mask, camera.K)
    pos, mat = d.cam_xpos[scene.cam_id], d.cam_xmat[scene.cam_id].reshape(3, 3)
    p_w = p_cam @ mat.T + pos
    np.testing.assert_allclose(p_w[:, 2], 0.0, atol=1e-4)
