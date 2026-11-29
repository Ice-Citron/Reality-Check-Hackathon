"""Measure side-view occlusion by the robot at the recorded scene state."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

from . import generate as gen
from .geometry import PARTS, SIDES


def segmentation(env, camera):
    renderer = env._renderer(640, 360)
    renderer.enable_segmentation_rendering()
    try:
        renderer.update_scene(env.data, camera=camera)
        labels = renderer.render()
    finally:
        renderer.disable_segmentation_rendering()
    geom = labels[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    return np.where(geom, labels[:, :, 0], env.model.ngeom)


def measure(env):
    ids = np.array([env.part_body[name] for name in env.part_body])
    names = list(env.part_body)
    kinds = {n: env._parts[n].part.part_id for n in names}
    visible = [segmentation(env, cam) for cam in SIDES]
    robot = env._robot_geom
    old = env.model.geom_group[robot].copy()
    env.model.geom_group[robot] = 5
    try:
        behind = [segmentation(env, cam) for cam in SIDES]
    finally:
        env.model.geom_group[robot] = old
    is_robot = np.r_[robot, False]
    bodies = np.r_[env.model.geom_bodyid, -1]
    active = {p.name for p in env.task.parts} | set(env.active_clutter)
    rows = {}
    for cam, front, back in zip(SIDES, visible, behind):
        at_part = bodies[back]
        occluded = np.bincount((at_part[is_robot[front]] + 1).ravel(),
                               minlength=env.model.nbody + 1)
        total = np.bincount((at_part + 1).ravel(), minlength=env.model.nbody+1)
        for name, body in zip(names, ids):
            if name in active and kinds[name] in PARTS:
                row = rows.setdefault(kinds[name], {})
                row[cam + "_covered_px"] = int(occluded[body + 1])
                row[cam + "_potential_px"] = int(total[body + 1])
    return rows


def replay(root, output):
    tasks = defaultdict(list)
    for file in sorted((root / "test").glob("*.parquet")):
        for row in pq.read_table(file).to_pylist():
            tasks[row["task"]].append(row)
    profiles = {"public": gen.variation.PUBLIC, "wide": gen.wide_profile()}
    records = []
    for task, rows in tasks.items():
        doc = json.loads((gen.TASK_DIR / f"{task}.json").read_text())
        env = gen.CaptureEnv(gen.TableTask.from_json(doc))
        env.configure_episode("three_view", None)
        try:
            for row in rows:
                gen.prepare_scene(env, row["seed"], profiles)
                for p in row["parts"]:
                    pos, _ = env.part_pose(p["name"])
                    np.testing.assert_allclose(pos - gen.BASE, p["pos"],
                                               atol=1e-7)
                for cam in row["cameras"]:
                    live = gen.camera_label(env, cam["name"])
                    np.testing.assert_allclose(live["rot"], cam["rot"],
                                               atol=1e-7)
                for kind, counts in measure(env).items():
                    records.append(dict(seed=row["seed"], target=kind,
                                        **counts))
        finally:
            env.close()
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    replay(args.root, args.output)
