"""Generate three policy JPEGs and one Parquet row per allowed scene seed."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import time
from unittest import mock

import cv2
import mujoco
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import SEED_RANGES
from .geometry import SEATS, VIEWS, axis_and_hex

# Import the public simulator without a bytecode write inside RC_PACK.
sys.dont_write_bytecode = True
PACK = Path(os.environ["RC_PACK"]).resolve()
sys.path.insert(0, str(PACK / "engine"))
from rc_engine import cell
from rc_engine.embodiment import HOME_Q
from rc_engine.tasks import variation
from rc_engine.tasks.tabletop import TableTask, TabletopEnv
from synth.control import ArmController
from synth.poses import Pose


ROOT = Path.home() / "hackathon" / "perception_out"
TASK_DIR = Path(__file__).resolve().parents[1] / "synth" / "tasks"
# Single-part tasks cover each admissible start; pairs add competing parts.
TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture", "bolt_m16x50_to_bore_m16",
         "bolt_m24x70_to_bore_m24", "bolt_m30x100_to_bore_m30",
         "nut_m24_to_hex_m24", "nut_m30_to_hex_m30", "nut_m36_to_hex_m36",
         "washer_m33_to_tray", "pair_m16_hex_m24", "pair_m24_hex_m36",
         "pair_m30_hex_m24", "pair_m24_hex_m30", "pair_m16_hex_m30",
         "pair_m30_hex_m36")
BASE = np.array([0., 0., cell.BASE_Z])


# Without an explicit type, bolt-free shards infer a null type for endpoints.
VEC = pa.list_(pa.float64())
PART_TYPE = pa.list_(pa.struct([
    ("name", pa.string()), ("kind", pa.string()), ("role", pa.string()),
    ("pos", VEC), ("rot", VEC), ("points", pa.list_(VEC)), ("axis", VEC),
    ("hex", VEC), ("start", pa.string()), ("seated", pa.bool_())]))
CAM_TYPE = pa.list_(pa.struct([
    ("name", pa.string()), ("pos", VEC), ("rot", VEC), ("intrinsics", VEC)]))
LABEL_SCHEMA = pa.schema([
    ("seed", pa.int64()), ("task", pa.string()), ("variant", pa.int64()),
    ("room", pa.string()), ("tier", pa.string()), ("arm_moved", pa.bool_()),
    ("instruction", pa.string()), ("fixture", VEC), ("seats", pa.list_(VEC)),
    ("cameras", CAM_TYPE), ("parts", PART_TYPE), ("gripper", pa.float64()),
    ("joint_pos", VEC), ("joint_vel", VEC), ("ee_pos", VEC), ("ee_quat", VEC)])


def wide_profile():
    doc = json.loads((variation.PROFILE_DIR / "public.json").read_text())
    doc.update(camera_jitter={"pos_m": 0.03, "rot_deg": 3},
               fixture_pose={"xy_m": 0.06, "yaw_deg": 25}, table_tint=0.12,
               fixture_shade=0.12, part_shade=0.08)
    doc["light"].update(azimuth_deg=55, elevation_deg=[40, 85],
                        intensity=[0.7, 1.35], kelvin=[3800, 8000],
                        ambient=[0.8, 1.25])
    return variation.Profile.from_json(doc)


class CaptureEnv(TabletopEnv):
    def _draw_episode(self, seed, profile_name, room=None):
        ep, layout = super()._draw_episode(seed, profile_name, room)
        self.start_states = {name: p.pose for name, p in layout.items()}
        return ep, layout

    def _capture_episode_goal(self, ep, layout):
        """Only the final live observation enters this dataset."""


def camera_label(env, name):
    idx = env.model.camera(name).id
    width, height = 640, 360
    fovy = np.deg2rad(env.model.cam_fovy[idx])
    focal = height / (2 * np.tan(fovy / 2))
    rotation = env.data.cam_xmat[idx].reshape(3, 3) @ np.diag([1, -1, -1])
    return dict(name=name, pos=(env.data.cam_xpos[idx] - BASE).tolist(),
                rot=rotation.ravel().tolist(),
                intrinsics=[focal, focal, (width - 1) / 2, (height - 1) / 2])


def part_labels(env, seated):
    labels = []
    names = [p.name for p in env.task.parts] + list(env.active_clutter)
    for name in names:
        part = env._parts[name].part
        centre, rotation = env.part_pose(name)
        axis, hex_pair = axis_and_hex(rotation)
        points = []
        if part.shape == "bolt":
            bolt = env.bolt_points(name)
            points = [(bolt[k] - BASE).tolist() for k in ("head", "tip")]
            axis = bolt["axis"].tolist()
        role = "clutter" if name in env.active_clutter else "task"
        labels.append(dict(name=name, kind=part.part_id, role=role,
                           pos=(centre - BASE).tolist(),
                           rot=rotation.ravel().tolist(), points=points,
                           axis=axis, hex=hex_pair,
                           start=env.start_states.get(name, "lying"),
                           seated=name in seated))
    return labels


def move_arm(env, rng):
    arm = ArmController(env.model, HOME_Q, cell.BASE_Z)
    home = arm.pose_at(HOME_Q)
    pos = rng.uniform([0.42, -0.33, 0.12], [0.82, 0.12, 0.38])
    q = arm.solve(Pose(pos, home.rot))
    env.data.qpos[:6] = q
    env.data.ctrl[:6] = q
    env.data.qvel[:6] = 0
    mujoco.mj_forward(env.model, env.data)


def prepare_scene(env, seed, profiles):
    rng = np.random.default_rng([seed, 0x504F])
    tier = "wide" if rng.random() < 0.3 else "public"
    # The public reset API accepts profile names. Scope its lookup to one draw.
    env.render = False
    with mock.patch.object(variation, "PUBLIC", profiles[tier]):
        env.reset(seed, {"profile": "public"})
    seated = []
    goals = env.task.goals
    if rng.random() < 0.2:
        count = rng.integers(1, min(len(goals), 2) + 1)
        slots = env._tray_slots()
        for idx in sorted(rng.choice(len(goals), count, replace=False)):
            goal = goals[idx]
            pose = env.seated_pose(goal, *slots.get(goal.part, (0, 1)))
            env._set_part(env.data, goal.part, *pose)
            seated.append(goal.part)
        mujoco.mj_forward(env.model, env.data)
    moved = rng.random() < 0.3
    if moved:
        move_arm(env, rng)
    return tier, moved, seated


def capture(env, seed, image_dir, profiles):
    tier, moved, seated = prepare_scene(env, seed, profiles)
    env.render = True
    obs = env._obs()
    for name in VIEWS:
        rgb = obs.images[name]
        path = image_dir / f"{seed}_{name}.jpg"
        if not cv2.imwrite(str(path), rgb[:, :, ::-1],
                           [cv2.IMWRITE_JPEG_QUALITY, 90]):
            raise OSError(f"JPEG write failed for {path}")
    return scene_labels(env, obs, seed, tier, moved, seated)


def scene_labels(env, obs, seed, tier, moved, seated):
    """Read labels for the current scene without changing the simulation."""
    fixture = env.fixture_pose
    seats = []
    for name in SEATS:
        seat = env.seats[name]
        z = seat.floor_z if name == "tray" else seat.top_z
        seats.append([*seat.xy, z - cell.BASE_Z])
    room = env._room_switch.shown
    if room != env.episode.room:
        raise ValueError(f"Rendered room {room} differs from the episode")
    return dict(seed=seed, task=env.task_def.task_id, variant=env.variant,
                room=room, tier=tier, arm_moved=moved,
                instruction=env.episode.instruction,
                fixture=[fixture.x, fixture.y, fixture.yaw], seats=seats,
                cameras=[camera_label(env, name) for name in VIEWS],
                parts=part_labels(env, seated), gripper=obs.gripper,
                joint_pos=obs.joint_pos.tolist(),
                joint_vel=obs.joint_vel.tolist(), ee_pos=obs.ee_pos.tolist(),
                ee_quat=obs.ee_quat.tolist())


def generate(split, count, root, first_seed=None, env_class=CaptureEnv,
             prefix=""):
    lo, stop = SEED_RANGES[split]
    first = lo if first_seed is None else first_seed
    if not lo <= first < stop or not 1 <= count <= stop - first:
        raise ValueError(f"Count outside the {split} seed range")
    directory = root / split
    images = directory / "images"
    images.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for offset in range(0, count, len(TASKS)):
        rng = np.random.default_rng([first + offset, 937])
        for i, index in enumerate(rng.permutation(len(TASKS))):
            if offset + i < count:
                groups[TASKS[index]].append(first + offset + i)
    profiles = {"public": variation.PUBLIC, "wide": wide_profile()}
    started = time.perf_counter()
    generated = 0
    for task, seeds in groups.items():
        doc = json.loads((TASK_DIR / f"{task}.json").read_text())
        env = env_class(TableTask.from_json(doc, default_visibility="public"))
        env.configure_episode("three_view", None)
        try:
            for i in range(0, len(seeds), 50):
                shard = directory / f"{prefix}{task}-{i:05d}.parquet"
                batch = seeds[i:i + 50]
                if shard.exists():
                    saved = pq.read_table(shard, columns=["seed"])
                    if saved["seed"].to_pylist() == batch:
                        continue
                rows = []
                for seed in batch:
                    rows.append(capture(env, seed, images, profiles))
                    generated += 1
                    if generated % 500 == 0:
                        elapsed = time.perf_counter() - started
                        print(split, generated, f"{elapsed:.2f}s",
                              f"{generated / elapsed:.2f} samples/s",
                              flush=True)
                temp = shard.with_suffix(".tmp")
                table = pa.Table.from_pylist(rows, schema=LABEL_SCHEMA)
                pq.write_table(table, temp)
                temp.replace(shard)
        finally:
            env.close()
    print(split, "complete", count, "new", generated,
          f"{time.perf_counter() - started:.2f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "stage-a-p1")
    parser.add_argument("--counts", type=int, nargs=3, default=[2000, 250, 500])
    args = parser.parse_args()
    for split, count in zip(SEED_RANGES, args.counts, strict=True):
        generate(split, count, args.root)
