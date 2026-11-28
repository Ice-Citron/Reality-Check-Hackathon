"""Record a seed into a self-contained LeRobot shard and its keyed labels."""

from base64 import b64decode
from dataclasses import asdict
from io import BytesIO
import json

from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets import LeRobotDataset
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .simulator import TruePoses, cell
from .vocabulary import PART, SEAT, sub_instruction
from rc_engine.schema import encode_policy_images
from rc_engine.tasks import variation


VIEWS = ("left", "right", "wrist")
JOINTS = [f"{name}_joint" for name in
          ("shoulder_pan", "shoulder_lift", "elbow",
           "wrist_1", "wrist_2", "wrist_3")]


def features():
    arm = dict(dtype="float32", shape=(7,), names=JOINTS + ["gripper_opening"])
    features = {"observation.state": arm.copy(), "action": arm.copy(),
                "observation.velocity": dict(dtype="float32", shape=(6,),
                                             names=JOINTS),
                "next.done": dict(dtype="bool", shape=(1,), names=None)}
    for view in VIEWS:
        features[f"observation.images.{view}"] = dict(
            dtype="video", shape=(360, 640, 3),
            names=["height", "width", "channels"])
    return features


def write_json(path, doc):
    path.write_text(json.dumps(doc, default=lambda a: a.tolist(),
                               allow_nan=False, indent=2) + "\n")


def project(env, base_point, view):
    cam = env.model.camera(view).id
    world_point = cell.world(base_point)
    rel = world_point - env.data.cam_xpos[cam]
    x, y, z = env.data.cam_xmat[cam].reshape(3, 3).T @ rel
    if z >= 0:
        return None
    f = 180.0 / np.tan(np.deg2rad(env.model.cam_fovy[cam]) / 2)
    return [319.5 + f * x / -z, 179.5 - f * y / -z]


def pose_values(pose):
    quat = Rotation.from_matrix(pose.rot).as_quat(scalar_first=True)
    return np.r_[pose.pos, quat]


def lighting(seed):
    # Replay the public draw because Episode combines intensity and kelvin.
    profile = variation.PUBLIC
    rng = variation.stream(seed, "visual")
    az = variation.NOMINAL_LIGHT_AZIMUTH
    az += rng.uniform(-profile.light_azimuth_deg, profile.light_azimuth_deg)
    el = rng.uniform(*profile.light_elevation_deg)
    intensity = rng.uniform(*profile.light_intensity)
    kelvin = rng.uniform(*profile.light_kelvin)
    return dict(azimuth_deg=az, elevation_deg=el,
                intensity=intensity, kelvin=kelvin)


class Recorder:
    def __init__(self, directory, episode_index, commit,
                 skill="m30_tray_lying"):
        self.path = directory
        self.index = episode_index
        self.commit = commit
        self.labels = []
        self.dataset = LeRobotDataset.create(
            f"local/{skill}", 20, features(), root=directory / "dataset",
            robot_type="ur12e_robotiq_2f140", video_backend="pyav",
            rgb_encoder=RGBEncoderConfig(vcodec="h264", g=2, crf=18,
                                         preset="veryfast"),
            streaming_encoding=True, encoder_queue_maxsize=4,
            encoder_drop_on_full=False, encoder_threads=2)
        self.side = directory / "sidecar"
        self.side.mkdir()

    def start(self, env, seed, speed):
        self.true = TruePoses(env)
        self.parts = [p.name for p in env.task.parts] + list(env.active_clutter)
        self.task = env.episode.instruction
        goals = env.task.goals
        self.phrases = {}
        for goal in goals:
            kit = env.task.part(goal.part).part
            kind = kit.shape
            peers = [p for p in env.task.parts if p.part.shape == kind]
            if len(peers) > 1:
                others = [p.part.diameter for p in peers if p.name != goal.part]
                size = "smaller" if kit.diameter < min(others) else "larger"
                self.phrases[goal.part] = f"{size} {kind}"
        for name, jpeg in env.spec.episode_goal.jpeg(90).items():
            (self.side / f"goal_{name}.jpg").write_bytes(b64decode(jpeg))
        realised = asdict(env.episode)
        realised["light"] = lighting(seed)
        np.testing.assert_allclose(
            realised["light"]["intensity"]
            * variation.kelvin_rgb(realised["light"]["kelvin"]),
            env.episode.light_scale)
        self.metadata = dict(
            episode_index=self.index, task_id=env.task.task_id,
            instruction=self.task, seed=seed, start_state=(
                env.start_states[goals[0].part] if len(goals) == 1
                else dict(env.start_states)),
            variation=realised, tier="public", recovery=False,
            part_ids={k: env._parts[k].part.part_id for k in self.parts},
            initial_poses={k: pose_values(self.true.part(k))
                           for k in self.parts},
            physics_multipliers=dict(part_mass=1, part_friction=1,
                                     pad_friction=1, table_friction=1),
            speed_scale=speed, expert_version=(
                "m30-tray-v1" if env.task.task_id == "m30_tray_lying"
                else "kit-v3"),
            synth_commit=self.commit,
            goal_images={k: f"goal_{k}.jpg" for k in VIEWS})
        self.fixture = np.r_[env.fixture_pose.x, env.fixture_pose.y,
                             -cell.BASE_Z, env.fixture_pose.quat()]

    def before(self, env, obs, wp):
        images = encode_policy_images(obs.images, 90)
        self.frame = {"task": self.task,
                      "observation.state": np.float32(
                          np.r_[obs.joint_pos, obs.gripper]),
                      "observation.velocity": np.float32(obs.joint_vel)}
        for name, jpeg in images.items():
            with Image.open(BytesIO(b64decode(jpeg))) as im:
                self.frame[f"observation.images.{name}"] = np.array(im)
        self.label = dict(
            episode_index=self.index, frame_index=env.step_count,
            phase=wp.phase, sub_instruction=sub_instruction(
                "grasp" if wp.regrasp else wp.phase, wp.part, wp.seat,
                self.phrases.get(wp.name)),
            regrasp=wp.regrasp,
            target_part=PART[wp.part], target_seat=SEAT[wp.seat],
            ee_pose_base=np.r_[obs.ee_pos, obs.ee_quat],
            true_part_poses={k: pose_values(self.true.part(k))
                             for k in self.parts},
            fixture_pose_base=self.fixture, gripper_target_base=wp.tcp.pos,
            gripper_target_px={v: project(env, wp.tcp.pos, v) for v in VIEWS})

    def after(self, result, dq, wp):
        self.final_joints = result.obs.joint_pos.copy()
        self.frame["action"] = np.float32(np.r_[self.final_joints, wp.gripper])
        self.frame["next.done"] = np.array([result.done], dtype=np.bool_)
        self.dataset.add_frame(self.frame)
        self.label["joint_delta"] = np.r_[dq, wp.gripper]
        self.labels.append(self.label)

    def finish(self, trial):
        if trial["kept"]:
            self.dataset.save_episode()
        else:
            self.dataset.clear_episode_buffer(delete_images=False)
        self.dataset.finalize()
        if not trial["kept"]:
            return
        with (self.side / "frames.jsonl").open("w") as out:
            for i, row in enumerate(self.labels):
                last = i + 1 == len(self.labels)
                row["phase_done"] = last or (
                    self.labels[i + 1]["phase"] != row["phase"])
                print(json.dumps(row, default=lambda a: a.tolist(),
                                 allow_nan=False), file=out)
        noisy = trial["position_mm"] or trial["rotation_deg"]
        self.metadata.update(trial, terminal_joint_pos=self.final_joints,
                             expert_pose_source="NoisyPoses" if noisy
                             else "TruePoses")
        write_json(self.side / "episode.json", self.metadata)
