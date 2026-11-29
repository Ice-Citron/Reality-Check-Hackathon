"""Paired Stage A recall after a simulated arm move and after visual removal."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

from . import generate as gen
from .dataset import read_rows
from .fine_data import touches_scene
from .geometry import PARTS, SIDES
from .overlap import measure, segmentation
from rc_engine.schema import JointDelta


def counts(env):
    robot = np.r_[env._robot_geom, False]
    base = env.model.body("base_link_inertia").id
    base_geom = np.r_[env.model.geom_bodyid == base, False]
    result = {}
    for cam in SIDES:
        labels = segmentation(env, cam)
        result[cam + "_robot_px"] = int(robot[labels].sum())
        result[cam + "_fixed_base_px"] = int(base_geom[labels].sum())
    return result


def choose_park(rows, profiles):
    candidates = []
    for pan in (-3., -2., -1., 0.):
        for shoulder in (-1.55, -2.1, -2.55):
            for elbow in (-1.65, -2.45):
                joint = np.array(gen.HOME_Q)
                joint[:3] = [pan, shoulder, elbow]
                candidates.append(joint)
    scores = np.zeros(len(candidates))
    for row in rows:
        doc = json.loads((gen.TASK_DIR / (row["task"] + ".json")).read_text())
        env = gen.CaptureEnv(gen.TableTask.from_json(doc))
        env.configure_episode("three_view", None)
        try:
            gen.prepare_scene(env, row["seed"], profiles)
            for i, q in enumerate(candidates):
                env.data.qpos[:6] = q
                mujoco.mj_forward(env.model, env.data)
                if touches_scene(env):
                    scores[i] = np.inf
                    continue
                c = counts(env)
                scores[i] += sum(c[cam + "_robot_px"] for cam in SIDES)
        finally:
            env.close()
    if not np.isfinite(scores).any():
        raise ValueError("No collision-free validation park")
    return candidates[scores.argmin()], scores.min() / len(rows)


def snap(env, images, seed):
    for camera in SIDES:
        rgb = env._grab(env.data, camera, (640, 360))
        name = images / f"{seed}_{camera}.jpg"
        if not cv2.imwrite(str(name), rgb[:, :, ::-1],
                           [cv2.IMWRITE_JPEG_QUALITY, 90]):
            raise OSError(name)


def drive(env, target):
    # The saved moved-arm scenes set qpos directly. Start the servo from it.
    env.target = env.data.qpos[:6].copy()
    env.q_cmd = env.target.copy()
    env.render = False
    collision = False
    steps = 0
    for _ in range(180):
        delta = np.clip(target - env.target, -.035, .035)
        env.step(JointDelta(delta.tolist(), 1.))
        steps += 1
        collision |= touches_scene(env)
        if (np.max(abs(env.data.qpos[:6] - target)) < .008 and
                np.max(abs(env.data.qvel[:6])) < .06):
            break
    return steps, collision, float(np.max(abs(env.data.qpos[:6] - target)))


def build(root, output):
    profiles = {"public": gen.variation.PUBLIC, "wide": gen.wide_profile()}
    val = sorted(read_rows(root, "val"), key=lambda r: r["seed"])[:4]
    q, px = choose_park(val, profiles)
    output.mkdir(parents=True, exist_ok=True)
    (output / "park.json").write_text(json.dumps(dict(
        joints=q.tolist(), validation_seeds=[r["seed"] for r in val],
        mean_pixels=px), indent=2))
    tasks = defaultdict(list)
    for row in read_rows(root, "test"):
        tasks[row["task"]].append(row)
    for name in ("hidden", "parked", "parked_fixed_parts"):
        (output / name).mkdir(exist_ok=True)
    records = []
    for task, rows in tasks.items():
        doc = json.loads((gen.TASK_DIR / (task + ".json")).read_text())
        env = gen.CaptureEnv(gen.TableTask.from_json(doc))
        env.configure_episode("three_view", None)
        try:
            for row in rows:
                seed = row["seed"]
                gen.prepare_scene(env, seed, profiles)
                orig = {p["name"]: np.array(p["pos"]) for p in row["parts"]}
                for name, saved in orig.items():
                    actual = env.part_pose(name)[0] - gen.BASE
                    np.testing.assert_allclose(actual, saved, atol=1e-7)
                geom = env._robot_geom
                groups = env.model.geom_group[geom].copy()
                env.model.geom_group[geom] = 5
                try:
                    hidden = counts(env)
                    if any(hidden.values()):
                        raise ValueError("Robot pixels in hidden view")
                    snap(env, output / "hidden", seed)
                finally:
                    env.model.geom_group[geom] = groups
                n, collision, residual = drive(env, q)
                snap(env, output / "parked", seed)
                visibility = counts(env)
                overlap = measure(env)
                delta = {p["kind"]: float(1000*np.linalg.norm(
                    env.part_pose(p["name"])[0] - gen.BASE - orig[p["name"]]))
                         for p in row["parts"] if p["kind"] in PARTS}
                for part in row["parts"]:
                    pos = np.array(part["pos"]) + gen.BASE
                    quat = np.zeros(4)
                    mujoco.mju_mat2Quat(quat, np.array(part["rot"]))
                    env._set_part(env.data, part["name"], pos, quat)
                mujoco.mj_forward(env.model, env.data)
                snap(env, output / "parked_fixed_parts", seed)
                record = dict(seed=seed, q=env.data.qpos[:6].tolist(),
                              steps=n, collision=collision, residual=residual,
                              drift_mm=delta, overlap=overlap, **visibility)
                records.append(record)
                if len(records) % 100 == 0:
                    print("parked", len(records), flush=True)
        finally:
            env.close()
    (output / "parked-scenes.json").write_text(json.dumps(records))


def score(root, folder, weights):
    from .coarse import CoarseEstimator
    from .evaluate import csv_file
    rows = read_rows(root, "test")
    parked = {r["seed"]:r for r in json.loads(
        (folder / "parked-scenes.json").read_text())}
    all_records = []
    summaries = []
    for model_name, path in weights:
        model = CoarseEstimator(path)
        for r in rows:
            seed = r["seed"]
            live = parked[seed]
            true = {p["kind"] for p in r["parts"] if p["kind"] in PARTS}
            conditions = "original", "parked", "parked_fixed_parts", "hidden"
            for condition in conditions:
                images = (root / "test" / "images" if condition == "original"
                          else folder / condition)
                joints = (live["q"] if condition.startswith("parked") else
                          r["joint_pos"])
                cameras = {c: (images / f"{seed}_{c}.jpg").read_bytes()
                           for c in SIDES}
                obs = dict(images=cameras, proprio={"joint_pos": joints})
                result = model.predict(obs)["parts"]
                for name, est in result.items():
                    all_records.append(dict(
                        model=model_name, seed=seed, condition=condition,
                        target=name, present=name in true,
                        probability=est["presence"]))
        print("scored", model_name, flush=True)
    groups = defaultdict(list)
    for row in all_records:
        masks = ["all"]
        if row["condition"] == "parked":
            live = parked[row["seed"]]
            overlap = live["overlap"]
            if not any(v for item in overlap.values() for k,v in item.items()
                       if k.endswith("covered_px")):
                masks.append("both_target_clear")
            if not any(live[cam + "_robot_px"] for cam in SIDES):
                masks.append("both_robot_free")
        for mask in masks:
            for name in (row["target"], "all_parts"):
                groups[row["model"], row["condition"], mask, name].append(row)
    for (model, condition, mask, target), examples in sorted(groups.items()):
        labels = np.array([r["present"] for r in examples])
        probs = np.array([r["probability"] for r in examples])
        for threshold in (.5, .25):
            det = probs >= threshold
            tp = int((det & labels).sum())
            fp = int((det & ~labels).sum())
            fn = int((~det & labels).sum())
            precision = tp / (tp + fp) if tp + fp else None
            summaries.append(dict(model=model, condition=condition, mask=mask,
                                  target=target, threshold=threshold, tp=tp,
                                  fp=fp, fn=fn,
                                  recall=tp / (tp + fn) if tp + fn else None,
                                  precision=precision))
    csv_file(folder/"predictions.csv", all_records)
    csv_file(folder/"summary.csv", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "folder", "epoch24", "uniform"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    if not args.score_only:
        build(args.root, args.folder)
    score(args.root, args.folder, [("epoch24", args.epoch24),
                                   ("uniform", args.uniform)])
