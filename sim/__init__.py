"""Simulated Franka Panda (MuJoCo) peg-in-hole environment.

Rendering defaults to software OSMesa (PLAN section 1: CPU only, no GPU/display needed). An
explicitly set MUJOCO_GL is respected. This must run before `mujoco` is imported.
"""
import os

os.environ.setdefault("MUJOCO_GL", "osmesa")
