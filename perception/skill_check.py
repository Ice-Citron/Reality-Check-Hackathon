"""Exercise a public skill with policy JPEGs and CameraPoses."""

import argparse
import json
from pathlib import Path

from . import SEED_RANGES
from .camera_poses import CameraPoses
from synth.simulator import (ArmController, GraspFailure, HOME_Q, JointDelta,
                             SKILLS, TruePoses, cell, environment)
from rc_engine.schema import encode_policy_images


def check(weights, skill, seed, side=None, *, split="test", oracle=False,
          on_frame=None):
    doc = json.loads((Path(__file__).resolve().parents[1] / "synth/tasks" /
                      f"{skill}.json").read_text())
    if split not in ("val", "test"):
        raise ValueError("Skill checks require validation or test seeds")
    lo, hi = SEED_RANGES[split]
    if not lo <= seed < hi:
        raise ValueError(f"Seed outside the {split} split")
    env = environment(skill, render=True)
    try:
        obs = env.reset(seed, {"profile": "public"})
        scene = doc.get("variants", [doc])[env.variant]
        names = {p["id"]: p["part"] for p in scene["parts"]}
        initial_z = {name: env.part_pose(name)[0][2] for name in names}
        lift_mm = {name: 0. for name in names}
        poses = (TruePoses(env) if oracle else
                 CameraPoses(weights, names, scene["goals"], side_weights=side))
        arm = ArmController(env.model, HOME_Q, cell.BASE_Z)
        plan = (SKILLS[skill](poses) if skill == "m30_tray_lying" else
                SKILLS[skill](poses, variant=env.variant))
        phases = []
        result = None
        reason = "plan finished"
        try:
            while result is None or not result.done:
                if not oracle:
                    poses.update({"images": encode_policy_images(obs.images, 90),
                                  "proprio": {"joint_pos": obs.joint_pos}})
                wp = next(plan)
                if not phases or phases[-1] != wp.phase:
                    phases.append(wp.phase)
                for step, dq in arm.moves(wp, 0.9):
                    result = env.step(JointDelta(dq.tolist(), step.gripper))
                    obs = result.obs
                    if on_frame is not None:
                        on_frame(env.step_count, wp.phase, obs.images)
                    if wp.phase == "lift":
                        for name in names:
                            dz = env.part_pose(name)[0][2] - initial_z[name]
                            lift_mm[name] = max(lift_mm[name], 1000 * dz)
                    if result.done:
                        reason = "episode ended"
                        break
        except StopIteration:
            pass
        except (GraspFailure, LookupError, ValueError) as exc:
            reason = str(exc)
        return dict(skill=skill, seed=seed, phases=phases, steps=env.step_count,
                    success=bool(result and result.success), reason=reason,
                    score=result.score if result else None,
                    states=env.start_states, max_lift_mm=lift_mm)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--skill", default="m30_tray_lying")
    parser.add_argument("--seeds", nargs="+", type=int, default=[31000])
    parser.add_argument("--side", type=Path)
    args = parser.parse_args()
    for seed in args.seeds:
        row = check(args.weights, args.skill, seed, args.side)
        print(json.dumps(row), flush=True)
