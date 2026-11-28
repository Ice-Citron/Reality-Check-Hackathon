"""Measure camera and perturbed-pose skill success on the screening seeds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from analysis_stats import wilson
from common import OUT, SETS, atomic_path, load_json, lock, pack_path, save_json


LABEL = "not a real score"
PANEL_DIR = OUT / f"skill_screening [{LABEL}]"
CONDITIONS = ("camera", "20mm", "35mm", "50mm")
SEEDS = tuple(SETS["screening"])


def setup(synth, perception):
    sys.dont_write_bytecode = True
    os.environ.setdefault("MUJOCO_GL", "egl")
    sys.path.insert(0, str(synth))
    sys.path.insert(0, str(perception))


def observation(env):
    # The planner consumes frames at waypoint boundaries. Physics is unchanged.
    env.render = True
    try:
        return env._obs()
    finally:
        env.render = False


def trial(env, skill, condition, seed, weights):
    from rc_engine.schema import encode_policy_images
    from synth.simulator import (ArmController, GraspFailure, HOME_Q,
                                 JointDelta, NoisyPoses, SKILLS, TruePoses,
                                 cell)
    start = time.monotonic()
    env.reset(seed, {"profile": "public"})
    if condition == "camera":
        from perception.camera_poses import CameraPoses
        names = {p.name: p.part.part_id for p in env.task.parts}
        goals = [vars(g) for g in env.task.goals]
        poses = CameraPoses(weights, names, goals)
    else:
        poses = NoisyPoses(TruePoses(env), seed, float(condition[:-2]), 10)
    plan = (SKILLS[skill](poses) if skill == "m30_tray_lying" else
            SKILLS[skill](poses, variant=env.variant))
    arm = ArmController(env.model, HOME_Q, cell.BASE_Z)
    speed = np.random.default_rng([seed, 51]).uniform(0.8, 1.0)
    result, reason = None, "plan finished"
    while result is None or not result.done:
        if condition == "camera":
            obs = observation(env)
            poses.update({"images": encode_policy_images(obs.images, 90),
                          "proprio": {"joint_pos": obs.joint_pos}})
        try:
            waypoint = next(plan)
            commands = list(arm.moves(waypoint, speed))
        except StopIteration:
            break
        except KeyError:
            raise
        except (GraspFailure, LookupError) as exc:
            reason = str(exc)
            break
        except ValueError as exc:
            if str(exc) != "Waypoint beyond local IK reach":
                raise
            reason = str(exc)
            break
        for step, delta in commands:
            result = env.step(JointDelta(delta.tolist(), step.gripper))
            if result.done:
                reason = "engine ended episode"
                break
    return {"skill": skill, "seed": seed, "condition": condition,
            "label": LABEL, "success": bool(result and result.success),
            "steps": env.step_count, "reason": reason, "variant": env.variant,
            "seconds": round(time.monotonic() - start, 3)}


def evaluate(job):
    skill, conditions, seeds, weights, folder = job
    from synth.simulator import environment
    remaining = [(c, s) for c in conditions for s in seeds
                 if not (folder / c / f"{skill}-{s}.json").is_file()]
    if not remaining:
        return
    env = environment(skill, render=False)
    try:
        for condition, seed in remaining:
            row = trial(env, skill, condition, seed, weights)
            save_json(folder / condition / f"{skill}-{seed}.json", row)
    finally:
        env.close()


def revision(path):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(path), *args])
    commit = git("rev-parse", "HEAD").decode().strip()
    if not git("status", "--porcelain", "--", ".").strip():
        return commit
    digest = hashlib.sha256()
    for name in git("ls-files", "-coz", "--exclude-standard").split(b"\0"):
        file = path / os.fsdecode(name)
        if name and file.is_file():
            digest.update(name + b"\0" + bytes.fromhex(file_hash(file)))
    return f"{commit}+{digest.hexdigest()}"


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fingerprint(args, skills):
    pack = pack_path()
    return {"label": LABEL, "seeds": list(SEEDS), "skills": skills,
            "conditions": list(CONDITIONS), "rotation_deg_even": 10,
            "synth": revision(args.synth / "synth"),
            "perception": revision(args.perception / "perception"),
            "pack": (pack / "PUBLISHED_FROM").read_text().strip(),
            "weights": str(args.weights.resolve()),
            "camera_model_sha256": {
                name: file_hash(args.weights / name)
                for name in ("stage-a.json", "stage-a.safetensors")}}


def summarise(folder, skills):
    rows = []
    for name in skills:
        for condition in CONDITIONS:
            trials = [load_json(folder / condition / f"{name}-{s}.json")
                      for s in SEEDS]
            if any((r["skill"], r["condition"], r["seed"], r["label"]) !=
                   (name, condition, s, LABEL) for r, s in zip(trials, SEEDS)):
                raise ValueError(f"Unexpected row identity for {name}.")
            k = sum(trial["success"] for trial in trials)
            lo, hi = wilson(k, len(SEEDS))
            rows.append({"skill": name, "condition": condition,
                         "successes": k, "attempts": len(SEEDS),
                         "rate": k / len(SEEDS), "wilson_low": lo,
                         "wilson_high": hi, "label": LABEL})
    path = folder / "by-skill.csv"
    with atomic_path(path) as stage:
        with stage.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(path, flush=True)


def main(args):
    setup(args.synth, args.perception)
    from synth.skills import SKILLS
    skills = sorted(SKILLS)
    folder = PANEL_DIR
    folder.mkdir(parents=True, exist_ok=True)
    with lock(folder / ".panel.lock", wait=False):
        protocol = fingerprint(args, skills)
        path = folder / "protocol.json"
        if path.exists() and load_json(path) != protocol:
            raise ValueError(f"Existing panel uses different inputs: {folder}")
        save_json(path, protocol)
        for c in CONDITIONS:
            (folder / c).mkdir(exist_ok=True)
        if args.calibrate:
            subset = ["m30_tray_lying", "bolt_m16x50_to_tray",
                      "pair_m30_hex_m24", "bolt_to_tray"]
            for name in subset:
                evaluate((name, CONDITIONS, (100,), args.weights, folder))
            for c in CONDITIONS:
                times = [load_json(folder / c / f"{s}-100.json")["seconds"]
                         for s in subset]
                print(c, *times, flush=True)
            return
        # GPU inference has one owner. Four CPU workers serve headless trials.
        from multiprocessing import get_context
        roots = (args.synth, args.perception)
        with ProcessPoolExecutor(
                max_workers=args.workers, mp_context=get_context("spawn"),
                initializer=setup, initargs=roots) as pool:
            futures = [pool.submit(evaluate, (s, CONDITIONS[1:], SEEDS,
                                              args.weights, folder))
                       for s in skills]
            for skill in skills:
                evaluate((skill, ("camera",), SEEDS, args.weights, folder))
                print(f"{skill}: camera complete ({LABEL})", flush=True)
            for future in futures:
                future.result()
        if fingerprint(args, skills) != protocol:
            raise ValueError("Panel inputs changed during evaluation.")
        summarise(folder, skills)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synth", required=True, type=Path,
                        help="Checkout with synth/ and its registered skills")
    parser.add_argument("--perception", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--calibrate", action="store_true",
                        help="Measure four screening trials per condition")
    try:
        main(parser.parse_args())
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
