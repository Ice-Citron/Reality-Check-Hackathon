"""Camera-guided fastener policy for the Reality Check v3 contract."""
from __future__ import annotations

from collections import OrderedDict
import math
import os
from pathlib import Path
from threading import Lock

import numpy as np

from rc_sdk.policy import Policy

CHUNK = int(os.environ.get("RC_CHUNK", "16"))
MAX_RETRIES = 2
# Fixed reference camera posture used by the analytical side estimator.
GOAL_Q = (-0.5729, -1.8367, 1.9775, -1.9350, -1.1251, -0.8625935718910689)


def weights_dir() -> Path:
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


class RCScriptedPolicy(Policy):
    def load(self):
        from policy.perception.estimator import SceneEstimator
        from policy.planner.world import PolicyWorld
        from policy.safety import SafetyLimits

        root = weights_dir()
        self.world = PolicyWorld(root / "planner")
        self.estimator = SceneEstimator(
            root / "perception", self.world.model.body("base_link").pos)
        self.safety = SafetyLimits()
        self.chunk = max(1, min(16, CHUNK))
        self.episodes = OrderedDict()
        self.lock = Lock()

    def act(self, obs):
        key, step = obs["episode_id"], int(obs["step"])
        with self.lock:
            if key not in self.episodes:
                if step != 0:
                    raise ValueError("An episode must start at step zero")
                self.episodes[key] = EpisodePlan(self, obs)
                if len(self.episodes) > 16:
                    self.episodes.popitem(last=False)
            self.episodes.move_to_end(key)
            return self.episodes[key].act(obs)


class EpisodePlan:
    def __init__(self, policy, obs):
        from policy.planner.expert import Expert
        from policy.planner.instances import Instances

        self.world = policy.world.for_episode()
        self.estimator = policy.estimator
        self._scene_obs = None
        self._scene = None
        self.safety = policy.safety
        self.chunk = policy.chunk
        self.expert = Expert(self.world, vary=False, fast=True)
        self.world.reobserve = self._reobserve
        self.world.refine_part = self._refine_part
        self.world.refine_fixture = self._refine_fixture
        self.instances = Instances()
        self.history = []
        self.goal_parts = None
        self._last_obs = obs
        self._start(obs)

    def _live_scene(self, obs):
        if obs is not self._scene_obs:
            self._scene = self.estimator.estimate(obs)
            self._scene_obs = obs
        return self._scene

    def _start(self, obs: dict) -> None:

        w = self.world
        proprio = obs["proprio"]
        w.reset_episode(proprio["joint_pos"], int(obs["step"]), seed=0)
        w.update(proprio)
        self.retries = 0
        self._phase = "plan"
        self._plan_scene(obs)
        self.expert.reset()
        self._done = False

    def _plan_scene(self, obs: dict, only_unmet: bool = False) -> bool:
        """Estimate the scene from obs's images, parse the instruction into goals over it."""
        from policy.planner.instructions import parse

        w = self.world
        scene = self._live_scene(obs)
        w.set_fixture(*scene.fixture)
        self.instances.update(scene.parts.values(), w)
        subjects = list(self.instances.subjects.values())
        goals = parse(obs["instruction"], subjects, w.seats["tray"].xy)
        self._pocket_targets(obs, goals)
        pending = []
        all_met = bool(goals) and only_unmet
        for goal in goals:
            if (goal.part not in w._parts or
                    (goal.on and goal.on not in w._parts)):
                all_met = False
                break
            if not only_unmet or not self._satisfied(goal):
                all_met = False
                pending.append(goal)
        w.task.goals = pending
        print(f"[plan] {obs['episode_id']} step {obs['step']}: "
              f"{[(g.part, g.seat, g.on) for g in pending]}", flush=True)
        return all_met

    def _pocket_targets(self, obs, goals):
        pockets = [g for g in goals if g.seat in ("hex_m24", "hex_m30")]
        if not pockets or not obs.get("goal"):
            return
        if self.goal_parts is None:
            goal_obs = dict(images=obs["goal"], proprio=dict(joint_pos=GOAL_Q))
            self.goal_parts = self.estimator.estimate(goal_obs).parts
        for goal in pockets:
            pid = self.instances.part_ids[goal.part]
            part = self.goal_parts.get(pid)
            if part is not None:
                self.world.goal_centres[goal.seat] = part.position[:2].copy()

    def _satisfied(self, g) -> bool:
        """Does the estimated scene already show this goal met? (Used when re-planning.)"""
        w = self.world
        try:
            pos, R = w.part_pose(g.part)
            part = w._parts[g.part].part
            if not g.seat:
                under = w.bolt_points(g.on)["under_head"]
                base, base_rot = w.part_pose(g.on)
                original_xy = self.instances.subjects[g.on].xy
                height = under[2] + 0.5 * part.thickness
                return (base_rot[2, 0] < -0.96 and abs(R[2, 2]) > 0.96
                        and np.linalg.norm(base[:2] - original_xy) < 0.03
                        and np.linalg.norm(pos[:2] - under[:2]) < 0.008
                        and abs(pos[2] - height) < 0.006)
            seat = w.seats[g.seat]
            d = float(np.hypot(pos[0] - seat.xy[0], pos[1] - seat.xy[1]))
            if seat.kind == "tray":
                if g.pose == "standing" and R[2, 0] > -0.9:
                    return False
                if g.pose == "lying" and abs(R[2, 0]) > 0.25:
                    return False
                points = (w.bolt_points(g.part) if part.shape == "bolt" else {})
                for point in (points.get("head", pos), points.get("tip", pos)):
                    u, v = seat.local(point)
                    if abs(u) >= seat.half[0] or abs(v) >= seat.half[1]:
                        return False
                return pos[2] - part.lying_radius < seat.top_z + 0.025
            if seat.kind == "hole_vertical":
                if part.shape == "washer":
                    # 4 mm: perception reads washer offsets ~0.77x true, so this retries true misses past ~5.2 mm
                    # (engine tolerance 5 mm) without re-picking good ones. 3 mm re-picked correctly seated washers
                    # (even under a bolt); 6 mm left true 5-7 mm misses unretried (gate: washer_over_bore step limits).
                    return d < 0.004 and abs(pos[2] - (seat.top_z + 0.5 * part.thickness)) < 0.01
                expected_z = w.seated_pose(g)[0][2]
                return (d < 0.005 and R[2, 0] > 0.96 and
                        abs(pos[2] - expected_z) < 0.010)
            if seat.kind == "hex_pocket":
                height = seat.floor_z + 0.5 * part.thickness
                yaw = math.atan2(R[1, 0], R[0, 0]) - seat.flat_normal_yaw
                error = abs(math.remainder(yaw, math.pi / 3))
                fit = seat.across_flats * math.sqrt(3) / (2 * part.across_flats)
                yaw_tol = math.pi / 6 - math.acos(min(1, fit))
                return (d < 0.005 and abs(R[2, 2]) > 0.96
                        and abs(pos[2] - height) < 0.006
                        and error < yaw_tol + math.radians(2))
        except KeyError:
            return False
        return False

    def _reobserve(self, name: str, max_dist=0.10) -> bool:
        if self._last_obs is None:
            return False
        part_id = self.world._parts[name].part.part_id
        prior = self.world.part_pose(name)[0]
        part = self._live_scene(self._last_obs).parts.get(part_id)
        if part is None:
            return False
        if np.linalg.norm(part.position[:2] - prior[:2]) >= max_dist:
            return False
        self.world.set_pose(name, part.position, part.rotation)
        return True

    def _refine_part(self, name: str, max_dist: float = 0.03) -> bool:
        """Read the current side-camera views when the arm reaches its hover."""
        return self._reobserve(name, max_dist)

    def _refine_fixture(self):
        """Refresh the fixture from the current side views at the seat hover."""
        if self._last_obs is None:
            return None
        fp = self.world.fixture_pose
        old = (fp.x, fp.y, fp.yaw)
        try:
            new = self._live_scene(self._last_obs).fixture
        except Exception as exc:
            print(f"[rc-scripted] refine_fixture failed: {exc}", flush=True)
            return None
        # Preserve the fixture update limits used by the existing policy.
        if (math.dist(new[:2], old[:2]) > 0.005 or
                abs(math.remainder(new[2] - old[2], math.tau)) > math.radians(2)):
            return None
        self.world.set_fixture(*new)
        return old, tuple(float(v) for v in new)

    # ------------------------------------------------------------------ act

    def act(self, obs):
        from policy.planner.expert import Sync

        step = int(obs["step"])
        if step < len(self.history):
            chunk, offset = self.history[step]
            return self._response(chunk[offset:])
        if step != len(self.history):
            raise ValueError("Missing preceding observation")
        self._last_obs = obs
        self.world.update(obs["proprio"])
        actions = []
        while len(actions) < self.chunk and not self._done:
            self.world.step_count = step + len(actions)
            a = self.expert.act(sync=True)
            if a is None:
                if actions:
                    break
                if self._phase == "stop":
                    self._done = True
                    break
                if self._phase == "recover":
                    if self._plan_scene(obs, only_unmet=True):
                        self._done = True
                        break
                    self._phase = "plan"
                    self.expert.reset()
                    continue
                why = self.expert.reason or "episode still active"
                if self.retries < MAX_RETRIES:
                    self.retries += 1
                    self._phase = "recover"
                    print(f"[plan] retry {self.retries}: {why}", flush=True)
                else:
                    self._phase = "stop"
                    print(f"[plan] final release: {why}", flush=True)
                self.world.held = None
                self.expert.start_recovery()
                continue
            if isinstance(a, Sync):
                if actions:
                    break  # the next call brings fresh proprio
                continue
            # The planner already limits flange speed and stays inside the box; this guard only bites if
            # it ever would not. A shrunk step makes the plan lag, and the expert's next delta (always
            # computed against the tracked target) catches up.
            actions.append(self._guarded_action(a.values, a.gripper))
        if self._done:
            for _ in range(self.chunk - len(actions)):
                actions.append(self._guarded_action(np.zeros(6),
                                                    self.expert.grip))
        self.history.extend((actions, i) for i in range(len(actions)))
        return self._response(actions)

    def _guarded_action(self, delta, grip):
        accepted = self.safety.safe_step(self.world.target, delta)
        self.world.apply(accepted)
        return dict(type="joint_delta", values=accepted.tolist(),
                    gripper=float(grip))

    @staticmethod
    def _response(actions):
        if len(actions) == 1:
            return actions[0]
        return dict(type="action_chunk", actions=actions)
