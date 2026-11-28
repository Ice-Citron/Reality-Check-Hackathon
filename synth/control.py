"""Offline damped least-squares control on a private kinematics state."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


class ArmController:
    def __init__(self, model, home, base_z):
        self.model = model
        self.data = mujoco.MjData(model)
        self.site = model.site("gripperframe").id
        self.base = np.array([0.0, 0.0, base_z])
        self.q = np.array(home)
        self.limits = model.jnt_range[:6]
        self.jac = np.zeros((6, model.nv))

    def solve(self, tcp):
        q = self.q.copy()
        for _ in range(110):
            self.data.qpos[:6] = q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            pos = self.data.site_xpos[self.site]
            rot = self.data.site_xmat[self.site].reshape(3, 3)
            err = Rotation.from_matrix(tcp.rot @ rot.T).as_rotvec()
            error = np.r_[tcp.pos + self.base - pos, err]
            if max(abs(error)) < 0.0001:
                return q
            mujoco.mj_jacSite(self.model, self.data, self.jac[:3],
                              self.jac[3:], self.site)
            j = self.jac[:, :6]
            dq = j.T @ np.linalg.solve(j @ j.T + 0.0004 * np.eye(6), error)
            q += dq / max(1.0, max(abs(dq)) / 0.16)
            q = np.clip(q, *self.limits.T)
        raise ValueError("Waypoint beyond local IK reach")

    def trajectory(self, waypoint, speed):
        dest = self.solve(waypoint.tcp)
        delta = dest - self.q
        # Cubic ease-in/out has a peak derivative of 1.5.
        n = max(1, int(np.ceil(1.5 * max(abs(delta)) / (0.044 * speed))))
        start = self.q.copy()
        for i in range(1, n + 1):
            t = i / n
            target = start + (t * t * (3 - 2 * t)) * delta
            step = target - self.q
            self.q = target
            yield step
        for _ in range(waypoint.settle_steps):
            yield np.zeros(6)
