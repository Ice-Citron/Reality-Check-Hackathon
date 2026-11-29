"""Run the public engine with the UR12e protective stop of the real-arm safety configuration.

The checked-in public engine (rc_engine) does not stop on the safety box, J1/J3 or the 0.6 m/s flange limit yet.
This wrapper adds them as published in the limits table: checked every 5 ms physics substep, the first 50 ms step
over a limit is simulated in full and then ends the repetition with `protective_stop` {limit, value, step}.
Usage: python -m rc_box_stop [rc_engine args]   (from the engine directory, with this file on PYTHONPATH)
"""

from __future__ import annotations

import math
import runpy

import mujoco
import numpy as np

from rc_engine.tasks import tabletop as tt

BODIES = ("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link",
          "flange", "tool0")
BOX_MIN = np.array([-0.50, -0.60, -0.20])
BOX_MAX = np.array([0.95, 0.45, math.inf])
PLANES = (("back", "right", "bottom"), ("front", "left", "top"))
J1 = (-258.0, -78.0)
J3 = (-160.0, -30.0)
TCP_SPEED = 0.6


def over_limit(model: mujoco.MjModel, data: mujoco.MjData, ids: dict) -> tuple[str, float] | None:
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_comVel(model, data)
    rot = data.xmat[ids["base"]].reshape(3, 3)
    points = (data.xpos[ids["bodies"]] - data.xpos[ids["base"]]) @ rot
    for axis in range(3):
        low, high = points[:, axis].min(), points[:, axis].max()
        if low < BOX_MIN[axis]:
            return f"plane:{PLANES[0][axis]}", float(low)
        if high > BOX_MAX[axis]:
            return f"plane:{PLANES[1][axis]}", float(high)
    j1, j3 = math.degrees(data.qpos[0]), math.degrees(data.qpos[2])
    if not J1[0] <= j1 <= J1[1]:
        return "joint:J1", j1
    if not J3[0] <= j3 <= J3[1]:
        return "joint:J3", j3
    vel = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, ids["tool0"], vel, 0)
    speed = float(np.linalg.norm(vel[3:]))
    if speed > TCP_SPEED:
        return "speed:tcp", speed
    return None


_drive = tt.TabletopEnv._drive


def drive(self, data, target, q_cmd, qd_des, grip_ctrl):
    if data is not self.data:
        return _drive(self, data, target, q_cmd, qd_des, grip_ctrl)
    model = self.model
    ids = getattr(self, "_box_stop_ids", None)
    if ids is None or ids["model"] is not model:
        ids = self._box_stop_ids = {
            "model": model, "base": model.body("base_link").id, "tool0": model.body("tool0").id,
            "bodies": np.array([model.body(name).id for name in BODIES]),
        }
    step = tt.mujoco.mj_step
    hit: list = []

    def checked_step(m, d, *args):
        step(m, d, *args)
        if not hit and (over := over_limit(m, d, ids)):
            hit.append(over)

    tt.mujoco.mj_step = checked_step
    try:
        q_cmd = _drive(self, data, target, q_cmd, qd_des, grip_ctrl)
    finally:
        tt.mujoco.mj_step = step
    if hit and self.protective_stop is None:
        limit, value = hit[0]
        self.protective_stop = {"limit": limit, "value": round(value, 3), "step": self.step_count + 1}
    return q_cmd


tt.TabletopEnv._drive = drive

if __name__ == "__main__":
    runpy.run_module("rc_engine", run_name="__main__", alter_sys=True)
