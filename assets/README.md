# Assets

`franka_emika_panda/` is vendored unchanged from **MuJoCo Menagerie**
(https://github.com/google-deepmind/mujoco_menagerie, directory `franka_emika_panda/`,
commit `79a68d43c43bf2a2b281495be4c0fe7759506db2`, downloaded 2026-11-30 as a GitHub tarball).
Its licence is in `franka_emika_panda/LICENSE`.

This project uses `panda_nohand.xml` only. The peg, F/T sensor site, hole fixture and depth
camera are added programmatically in `sim/scene.py` (MjSpec); nothing in the vendored
files is edited.
