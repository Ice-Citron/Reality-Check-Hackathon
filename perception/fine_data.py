"""Render wrist close-ups with paired part and seat targets per episode."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import generate as gen
from .geometry import PARTS, SEATS, WRIST_IN_PALM, WRIST_ROT_IN_PALM


def target_pose(env, target):
    if target in SEATS:
        seat = env.seats[target]
        height = seat.floor_z if target == "tray" else seat.top_z
        centre = np.r_[seat.xy, height] - gen.BASE
        yaw = seat.flat_normal_yaw if target.startswith("hex") else seat.yaw
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        points = [centre, centre + .02 * rot[:, 2]]
        if target.startswith("hex"):
            points.append(centre + .5 * seat.across_flats * rot[:, 0])
        return centre, rot, points, "seat"
    part = next(p for p in env.task.parts if p.part.part_id == target)
    centre, rot = env.part_pose(part.name)
    centre -= gen.BASE
    if target.startswith("bolt"):
        bolt = env.bolt_points(part.name)
        points = [bolt[k] - gen.BASE for k in ("head", "tip")]
    else:
        points = [centre, centre + .02 * rot[:, 2]]
        if target.startswith("nut"):
            points.append(centre + .5 * part.part.across_flats * rot[:, 0])
    return centre, rot, points, env.start_states[part.name]


def camera_request(rng, centre):
    radius = .1 * np.sqrt(rng.random())
    az, tilt_az, roll = rng.uniform(-np.pi, np.pi, 3)
    height = rng.uniform(.2, .3)
    pos = centre + [radius * np.cos(az), radius * np.sin(az), height]
    tilt = np.deg2rad(rng.uniform(0, 15))
    z = np.array([np.sin(tilt) * np.cos(tilt_az),
                  np.sin(tilt) * np.sin(tilt_az), -np.cos(tilt)])
    x = np.eye(3)[0] - z * z[0]
    x /= np.linalg.norm(x)
    x = np.cos(roll) * x + np.sin(roll) * np.cross(z, x)
    return pos, np.column_stack((x, np.cross(z, x), z))


def visible(points, pos, rot, intrinsics):
    p = (np.asarray(points) - pos) @ rot
    if np.any(p[:, 2] <= 0):
        return False
    uv = p[:, :2] / p[:, 2:] * intrinsics[:2] + intrinsics[2:]
    return bool(np.all((uv >= 12) & (uv <= [627, 347])))


def touches_scene(env):
    table = env.model.geom("table").id
    bodies = {env.model.body("fixture").id, *env.part_body.values()}
    for contact in env.data.contact[:env.data.ncon]:
        if contact.dist >= -.001:
            continue
        a, b = contact.geom1, contact.geom2
        if env._robot_geom[b]:
            a, b = b, a
        if env._robot_geom[a] and (b == table or
                                   env.model.geom_bodyid[b] in bodies):
            return True
    return False


def sample(env, arm, seed, target, tier, meta, directory):
    idx = (PARTS + SEATS).index(target)
    rng = np.random.default_rng([seed, idx, 0x5743])
    centre, body_rot, witnesses, state = target_pose(env, target)
    intrinsics = np.array(gen.camera_label(env, "wrist")["intrinsics"])
    mount = np.array(WRIST_ROT_IN_PALM)
    for attempt in range(1, 101):
        pos, rot = camera_request(rng, centre)
        if not visible(witnesses, pos, rot, intrinsics):
            continue
        palm = rot @ mount.T
        request = gen.Pose(pos - palm @ WRIST_IN_PALM, palm)
        try:
            joints = arm.solve(request)
        except ValueError:
            continue
        env.data.qpos[:6] = joints
        env.data.ctrl[:6] = joints
        env.data.qvel[:6] = 0.
        mujoco.mj_forward(env.model, env.data)
        if touches_scene(env):
            continue
        wrist = gen.camera_label(env, "wrist")
        real_pos = np.array(wrist["pos"])
        real_rot = np.array(wrist["rot"]).reshape(3, 3)
        delta = real_pos - centre
        radius = np.linalg.norm(delta[:2])
        if not (.2 <= delta[2] <= .3 and radius <= .1):
            continue
        if not visible(witnesses, real_pos, real_rot, intrinsics):
            continue
        env.render = False
        obs = env._obs()
        rgb = env._grab(env.data, "wrist", (640, 360))
        filename = f"{seed}_{target}.jpg"
        if not cv2.imwrite(str(directory / filename), rgb[:, :, ::-1],
                           [cv2.IMWRITE_JPEG_QUALITY, 90]):
            raise OSError(filename)
        return dict(seed=seed, target=target, image=filename, tier=tier,
                    room=env.episode.room, task=env.task_def.task_id,
                    variant=env.variant, start=state, radius_m=radius,
                    height_m=delta[2], attempt=attempt,
                    pos=centre.tolist(), rot=body_rot.ravel().tolist(),
                    witnesses=np.asarray(witnesses).ravel().tolist(),
                    camera_pos=wrist["pos"], camera_rot=wrist["rot"],
                    intrinsics=wrist["intrinsics"], ee_pos=obs.ee_pos.tolist(),
                    ee_quat=obs.ee_quat.tolist(), joint_pos=joints.tolist(),
                    joint_vel=obs.joint_vel.tolist(), gripper=obs.gripper,
                    scene=meta)
    return None


def jobs(first, count, parsed):
    result = defaultdict(list)
    for block in range(0, count, len(PARTS)):
        rng = np.random.default_rng([first + block, 0xB4])
        parts = rng.permutation(PARTS)
        seats = rng.permutation(SEATS)
        for i, (part, seat) in enumerate(zip(parts, seats)):
            if i + block >= count:
                break
            seed = first + block + i
            available = []
            for key, task in parsed.items():
                scene = task.scenes[task.variant_index(seed)]
                if any(p.part.part_id == part for p in scene.parts):
                    available.append(key)
            key = str(rng.choice(available))
            result[key].append((seed, str(part), str(seat)))
    return result


def build(root, split, count):
    first, stop = gen.SEED_RANGES[split]
    if not 0 < count <= stop - first:
        raise ValueError("Episode count outside the designated split")
    directory = root / split
    images = directory / "images"
    images.mkdir(parents=True, exist_ok=True)
    parsed = {key: gen.TableTask.from_json(json.loads(
        (gen.TASK_DIR / f"{key}.json").read_text())) for key in gen.TASKS}
    profiles = {"public": gen.variation.PUBLIC, "wide": gen.wide_profile()}
    missing = []
    total = 0
    for key, tasks in jobs(first, count, parsed).items():
        env = gen.CaptureEnv(parsed[key])
        env.configure_episode("three_view", None)
        arms = {}
        rows = []
        try:
            for seed, part, seat in tasks:
                tier, moved, seated = gen.prepare_scene(env, seed, profiles)
                if env.variant not in arms:
                    arms[env.variant] = gen.ArmController(
                        env.model, gen.HOME_Q, gen.cell.BASE_Z)
                pose = env.fixture_pose
                metadata = json.dumps(dict(
                    fixture=[pose.x, pose.y, pose.yaw],
                    parts=gen.part_labels(env, seated), arm_moved=moved,
                    sides=[gen.camera_label(env, cam)
                           for cam in ("left", "right")]))
                for target in (part, seat):
                    row = sample(env, arms[env.variant], seed, target, tier,
                                 metadata, images)
                    if row is None:
                        missing.append([seed, target])
                    else:
                        rows.append(row)
                        total += 1
                        if total % 1000 == 0:
                            print(split, total, flush=True)
            if rows:
                pq.write_table(pa.Table.from_pylist(rows),
                               directory / f"{key}.parquet")
        finally:
            env.close()
    (directory / "rejected.json").write_text(json.dumps(missing))
    print(split, "accepted", total, "rejected", len(missing), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--episodes", nargs=3, type=int,
                        default=[7500, 250, 500])
    args = parser.parse_args()
    for name, count in zip(("train", "val", "test"), args.episodes):
        build(args.root, name, count)
