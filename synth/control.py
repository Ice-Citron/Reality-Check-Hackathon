"""Offline damped least-squares control on a private kinematics state."""

from dataclasses import replace

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .poses import Pose


# Control ticks last 50 ms. A 20 mm command leaves servo tracking margin
# below the public 0.6 m/s instantaneous flange-speed limit.
MAX_FLANGE_STEP_M = 0.020


class ArmController:
    def __init__(self, model, home, base_z):
        self.model = model
        self.data = mujoco.MjData(model)
        self.site = model.site("gripperframe").id
        self.base = np.array([0.0, 0.0, base_z])
        self.q = np.array(home)
        self.limits = model.jnt_range[:6]
        self.jac = np.zeros((6, model.nv))
        # The tool flange and the last wrist joint have the same origin.
        self.flange = int(model.jnt_bodyid[5])
        self.flange_jac = np.zeros((3, model.nv))

    def solve(self, tcp, initial=None):
        q = self.q.copy() if initial is None else initial.copy()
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

    def pose_at(self, q):
        self.data.qpos[:6] = q
        mujoco.mj_kinematics(self.model, self.data)
        pos = self.data.site_xpos[self.site].copy() - self.base
        rot = self.data.site_xmat[self.site].reshape(3, 3).copy()
        return Pose(pos, rot)

    def moves(self, waypoint, speed):
        try:
            dest = self.solve(waypoint.tcp)
        except ValueError:
            wrist = self.data.qpos[5]
            limit = self.limits[5, int(wrist > 0)]
            if abs(wrist - limit) > 0.001 or waypoint.phase not in (
                    "approach", "transport", "retreat"):
                raise
            current = self.pose_at(self.q)
            high = current.pos.copy()
            high[2] = max(high[2], 0.405 - self.base[2])
            safe = replace(waypoint, tcp=Pose(high, current.rot))
            raised = self.solve(safe.tcp)
            alternate = raised.copy()
            alternate[5] -= np.sign(wrist) * 2 * np.pi
            alternate[5] = np.clip(alternate[5], *self.limits[5])
            dest = self.solve(waypoint.tcp, alternate)
            # Turn the wrist at clearance, then descend with legal joints.
            turn = raised.copy()
            turn[5] = dest[5]
            for dq in self.joint_steps(raised, speed, 4):
                yield safe, dq
            turned = replace(safe, tcp=self.pose_at(turn))
            travel = turn[5] - raised[5]
            n = int(np.ceil(abs(travel) / (0.044 * speed))) + 6
            i = np.arange(1, n + 1)
            ramp = np.minimum(1., np.minimum(i, n + 1 - i) / 6.)
            for angle in travel * ramp / ramp.sum():
                dq = np.zeros(6)
                dq[5] = angle
                self.q += dq
                yield turned, dq
        for dq in self.joint_steps(dest, speed, waypoint.settle_steps):
            yield waypoint, dq

    def trajectory(self, waypoint, speed):
        for _, dq in self.moves(waypoint, speed):
            yield dq

    def joint_steps(self, dest, speed, settle_steps):
        delta = dest - self.q
        travel_steps = int(np.ceil(max(abs(delta)) / (0.044 * speed)))
        # The tool speed depends on reach and on the combined joint motion.
        # Sample the derivative along the planned joint-space segment.
        intervals = max(1, int(np.ceil(max(abs(delta)) / 0.12)))
        for progress in np.linspace(0., 1., intervals + 1):
            self.data.qpos[:6] = self.q + progress * delta
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            mujoco.mj_jacBody(self.model, self.data, self.flange_jac, None,
                              self.flange)
            travel = np.linalg.norm(self.flange_jac[:, :6] @ delta)
            travel_steps = max(travel_steps, int(np.ceil(
                travel / MAX_FLANGE_STEP_M)))
        ramp = min(9, max(1, (travel_steps + 1) // 2))
        n = max(1, travel_steps + ramp - 1)
        ticks = np.arange(1, n + 1)
        weights = np.minimum(ramp, np.minimum(ticks, n + 1 - ticks))
        start = self.q.copy()
        for progress in weights.cumsum() / weights.sum():
            target = start + progress * delta
            step = target - self.q
            self.q = target
            yield step
        for _ in range(settle_steps):
            yield np.zeros(6)
