"""Local simulator adapter. Only this layer needs the public pack."""

import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from .control import ArmController
from .placements import GraspFailure
from .poses import NoisyPoses, Pose
from .skills import SKILLS

ENGINE = Path(os.environ["RC_PACK"]).resolve() / "engine"
if not (ENGINE / "rc_engine/tasks/tabletop.py").is_file():
    raise ValueError("RC_PACK must point to the public practice pack")
sys.dont_write_bytecode = True
sys.path.insert(0, str(ENGINE))
from rc_engine import cell
from rc_engine.embodiment import HOME_Q
from rc_engine.schema import JointDelta
from rc_engine.tasks.tabletop import TableTask, TabletopEnv
from .randomisation import EpisodeDraw, episode, vary_waypoints


class TruePoses:
    def __init__(self, env):
        self.env = env
        self.goals = {(g.part, g.seat): g for g in env.task.goals}
        self.base = np.array([0.0, 0.0, cell.BASE_Z])

    def part(self, name):
        pos, matrix = self.env.part_pose(name)
        return Pose(pos - self.base, matrix)

    def seat(self, part, seat):
        goal = self.goals[part, seat]
        slots = self.env._tray_slots().get(part, (0, 1))
        pos, quat = self.env.seated_pose(goal, *slots)
        return Pose(pos - self.base, Rotation.from_quat(
            quat, scalar_first=True).as_matrix())


class DemonstrationEnv(TabletopEnv):
    def _draw_episode(self, seed, profile_name, room=None):
        episode, layout = super()._draw_episode(seed, profile_name, room)
        self.start_states = {k: v.pose for k, v in layout.items()}
        return episode, layout


def environment(skill, render=False):
    path = Path(__file__).parent / "tasks" / f"{skill}.json"
    task = TableTask.from_json(json.loads(path.read_text()))
    env = DemonstrationEnv(task)
    env.configure_episode("three_view", None)
    env.render = render
    return env


def check_seed(seed):
    if seed < 10000:
        raise ValueError("Synthetic seeds must be >= 10000")


def deep_contacts(env):
    """Return active parts with >1 mm penetration against a checked body."""
    model = env.model
    fixture = model.body("fixture").id
    table = model.geom("table").id
    active = set(env.active_clutter) | {p.name for p in env.task.parts}
    deep = set()
    for c in env.data.contact[:env.data.ncon]:
        if c.dist >= -0.001:
            continue
        for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
            part = env._geom_part.get(a)
            if part not in active:
                continue
            body = model.geom_bodyid[b]
            if b == table or body == fixture or env._robot_geom[b]:
                deep.add(part)
    return deep


def rollout(env, skill, seed, position_mm=0., rotation_deg=0., sink=None,
            trace=False, *, mode="public-only"):
    check_seed(seed)
    draw = EpisodeDraw.from_seed(seed, mode)
    with episode(env, seed, draw) as obs:
        return _run(env, skill, seed, position_mm, rotation_deg, sink, trace,
                    draw, obs)


def _run(env, skill, seed, position_mm, rotation_deg, sink, trace, draw, obs):
    poses = TruePoses(env)
    source = (NoisyPoses(poses, seed, position_mm, rotation_deg)
              if position_mm or rotation_deg else poses)
    arm = ArmController(env.model, HOME_Q, cell.BASE_Z)
    if sink:
        sink.start(env, seed, draw.speed)
    deep_runs = {}
    longest = 0
    clamped = False
    max_delta = 0.
    result = None
    phase = ""
    reason = ""
    if skill == "m30_tray_lying":
        waypoints = SKILLS[skill](source)
    else:
        waypoints = SKILLS[skill](source, variant=env.variant)
    waypoints = vary_waypoints(waypoints, draw)
    recovery = False
    corrected = False
    while True:
        try:
            waypoint = next(waypoints)
        except StopIteration:
            break
        except GraspFailure as exc:
            reason = str(exc)
            break
        phase = waypoint.phase
        try:
            commands = list(arm.moves(waypoint, draw.speed))
        except ValueError as exc:
            reason = str(exc)
            break
        for index, (active_waypoint, dq) in enumerate(commands, 1):
            max_delta = max(max_delta, float(np.abs(dq).max()))
            if max_delta > 0.045:
                raise ValueError("Expert exceeded the 0.045 rad joint limit")
            if sink:
                sink.before(env, obs, active_waypoint)
            before = env.target.copy()
            result = env.step(JointDelta(dq.tolist(), active_waypoint.gripper))
            recovery |= active_waypoint.recovery_step == "offset"
            corrected |= (active_waypoint.recovery_step == "correction"
                          and index == len(commands))
            clamped |= bool(any(result.limits["speed_scaled"].values()))
            clamped |= not np.allclose(env.target - before, dq, atol=1e-12,
                                       rtol=0)
            deep_runs = {p: deep_runs.get(p, 0) + 1 for p in deep_contacts(env)}
            longest = max(longest, *deep_runs.values(), 0)
            if sink:
                sink.after(result, dq, active_waypoint)
            obs = result.obs
            if result.done:
                break
        if trace:
            print(phase, env.step_count, "tcp", np.round(obs.ee_pos, 3),
                  waypoint.name, np.round(poses.part(waypoint.name).pos, 4),
                  "target", np.round(waypoint.tcp.pos, 3), "deep", longest,
                  file=sys.stderr)
        if result.done:
            break
    success = bool(result and result.success)
    reasons = [reason] if reason else []
    if not success:
        reasons.append("simulator_unsuccessful")
        if result and result.done and env.step_count >= env.spec.episode_length:
            reasons.append("step_limit")
    if clamped:
        reasons.append("clamped")
    if longest > 5:
        reasons.append("penetration")
    if env.last_eval and not env.last_eval.decoys_clear:
        reasons.append("decoy")
    return dict(**draw.metadata(), recovery=recovery,
                recovery_corrected=corrected, room=env.episode.room,
                clutter_count=len(env.active_clutter),
                skill=skill, seed=seed, position_mm=position_mm,
                start_states=env.start_states, variant=env.variant,
                order=[g.part for g in env.task.goals],
                goal_status=[g.met for g in env.last_eval.goals]
                if env.last_eval else [],
                rotation_deg=rotation_deg, success=success, kept=not reasons,
                reasons=reasons, steps=env.step_count, phase=phase,
                max_joint_delta_rad=max_delta,
                max_penetration_run=longest, clamped=clamped,
                quality=result.quality if result else 0.0,
                score=result.score if result else 0.0)
