"""Verify the saved M1 slice and export three labelled review videos."""

import argparse
from base64 import b64decode
from io import BytesIO
import json
from pathlib import Path
import subprocess

import av
from lerobot.datasets import LeRobotDataset
import numpy as np
from PIL import Image
import pyarrow.parquet as pq

from .generate import OUT, SKILL
from .record import VIEWS, write_json
from .simulator import EpisodeDraw, environment, episode
from rc_engine.schema import encode_policy_images


def check_frames(ds, ep, frames, labels):
    n = ep["steps"]
    start = int(frames["index"][0])
    assert len(frames) == len(labels) == n
    np.testing.assert_array_equal(frames.frame_index, np.arange(n))
    np.testing.assert_array_equal(frames["index"], start + np.arange(n))
    np.testing.assert_allclose(frames.timestamp, np.arange(n) / 20, atol=1e-6)
    assert (frames.episode_index == ep["episode_index"]).all()
    assert np.array_equal(frames["next.done"], np.arange(n) == n - 1)
    states = np.stack(frames["observation.state"])
    actions = np.stack(frames["action"])
    next_q = np.vstack((states[1:, :6], np.float32(ep["terminal_joint_pos"])))
    np.testing.assert_array_equal(actions[:, :6], next_q)
    cmds = np.stack([r["joint_delta"] for r in labels])
    np.testing.assert_array_equal(actions[:, 6], np.float32(cmds[:, 6]))
    assert np.abs(cmds[:, :6]).max() <= 0.045
    for i, label in enumerate(labels):
        assert (label["episode_index"], label["frame_index"]) == (
            ep["episode_index"], i)
        end = i == n - 1 or label["phase"] != labels[i + 1]["phase"]
        assert label["phase_done"] == end
    if ep.get("randomisation_mode") == "m4":
        check_recovery(ep, labels)
    for i in (0, n // 2, n - 1):
        sample = ds[start + i]
        assert sample["frame_index"].item() == i
        assert sample["episode_index"].item() == ep["episode_index"]
        assert sample["task"] == ep["instruction"]
        np.testing.assert_array_equal(sample["action"].numpy(), actions[i])
        for view in VIEWS:
            assert sample[f"observation.images.{view}"].shape == (3, 360, 640)
    return start


def check_recovery(ep, labels):
    offset = [i for i, r in enumerate(labels) if r["recovery_step"] == "offset"]
    corrected = [i for i, r in enumerate(labels)
                 if r["recovery_step"] == "correction"]
    assert bool(offset) == ep["recovery"] == ep["recovery_requested"]
    assert bool(corrected) == ep["recovery_corrected"] == bool(offset)
    if offset:
        assert offset[0] > 0 and offset[-1] + 1 == corrected[0]
        assert offset == list(range(offset[0], offset[-1] + 1))
        assert corrected == list(range(corrected[0], corrected[-1] + 1))
        hover = np.array(labels[offset[0] - 1]["gripper_target_base"])
        for i in offset + corrected:
            assert labels[i]["phase"] == "approach"
            target = hover + (ep["recovery_offset_m"] if i in offset else 0)
            np.testing.assert_allclose(labels[i]["gripper_target_base"], target)


def video_paths(ds, root, i):
    return [root / ds.meta.get_video_file_path(i, f"observation.images.{v}")
            for v in VIEWS]


def check_videos(paths, n):
    for path in paths:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            assert stream.codec_context.name == "h264"
            assert stream.format.name == "yuv420p"
            assert (stream.width, stream.height) == (640, 360)
            assert stream.average_rate == 20
            assert stream.frames == n


def preview(paths, dest, n):
    inputs = [arg for p in paths for arg in ("-i", str(p))]
    labels = [f"[{i}:v]drawtext=text={view}:x=10:y=8:fontsize=20:"
              f"fontcolor=white:box=1:boxcolor=black@0.6[v{i}]"
              for i, view in enumerate(VIEWS)]
    filters = ";".join(labels + ["[v0][v1][v2]hstack=inputs=3[v]"])
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *inputs,
           "-filter_complex", filters, "-map", "[v]", "-an", "-c:v",
           "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset",
           "veryfast", "-movflags", "+faststart", str(dest)]
    subprocess.run(cmd, check=True)
    with av.open(str(dest)) as container:
        stream = container.streams.video[0]
        assert (stream.width, stream.height, stream.frames) == (1920, 360, n)


def check_reset(env, ds, start, ep, side):
    mode = ep.get("randomisation_mode", "public-only")
    draw = EpisodeDraw.from_seed(ep["seed"], mode)
    with episode(env, ep["seed"], draw) as raw:
        goals = env.spec.episode_goal.jpeg(90)
        encoded = encode_policy_images(raw.images, 90)
        if mode == "m4":
            assert ep["room"] == env.episode.room
            assert ep["clutter_count"] == len(env.active_clutter)
            for key, expected in draw.metadata().items():
                assert ep[key] == json.loads(json.dumps(expected)), key
            assert ep["variation"]["fixture"] == vars(env.fixture_pose)
    sample = ds[start]
    errors = []
    for view in VIEWS:
        assert (side / ep["goal_images"][view]).read_bytes() == (
            b64decode(goals[view]))
        with Image.open(BytesIO(b64decode(encoded[view]))) as image:
            rgb = np.asarray(image, dtype=float)
        decoded = sample[f"observation.images.{view}"].numpy()
        mae = np.abs(255 * decoded.transpose(1, 2, 0) - rgb).mean()
        assert mae < 6, f"{ep['seed']} {view} RGB mean absolute error {mae}"
        errors.append(float(mae))
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path,
                        default=OUT / "checks" / "real-v3.0-info.json")
    parser.add_argument("--dataset", type=Path, default=OUT / "slice")
    args = parser.parse_args()
    root = args.dataset
    original = root == OUT / "slice"
    info = json.loads((root / "meta/info.json").read_text())
    real = json.loads(args.reference.read_text())
    for key in ("features", "robot_type", "fps", "codebase_version"):
        assert info[key] == real[key], f"Real dataset mismatch: {key}"
    ds = LeRobotDataset("local/slice", root=root, video_backend="pyav")
    assert len(ds) == info["total_frames"]
    trials = json.loads((root / "trials.json").read_text())
    seeds = [t["seed"] for t in trials]
    assert len(seeds) == len(set(seeds)) and min(seeds) >= 10000
    kept = [t for t in trials if t["kept"]]
    assert len(kept) == info["total_episodes"]
    checks = OUT / "checks"
    if not original:
        checks = checks / root.parent.name / root.name
    reviews = OUT / "previews" if original else checks / "previews"
    reviews.mkdir(parents=True, exist_ok=True)
    rooms = set()
    samples = []
    errors = []
    env = environment(kept[0].get("skill", SKILL), render=True)
    try:
        for i, trial in enumerate(kept):
            side = root / "sidecars" / f"{i:04d}"
            ep = json.loads((side / "episode.json").read_text())
            assert ep["success"] and not ep["clamped"] and not ep["reasons"]
            assert ep["seed"] == trial["seed"] and ep["episode_index"] == i
            assert ep["max_penetration_run"] <= 5
            labels = [json.loads(s) for s in
                      (side / "frames.jsonl").read_text().splitlines()]
            frames = pq.read_table(
                root / ds.meta.get_data_file_path(i)).to_pandas()
            start = check_frames(ds, ep, frames, labels)
            errors.extend(check_reset(env, ds, start, ep, side))
            paths = video_paths(ds, root, i)
            check_videos(paths, ep["steps"])
            room = ep["variation"]["room"]
            if len(samples) < 3 and room not in rooms:
                dest = reviews / f"seed-{ep['seed']}-{room}.mp4"
                preview(paths, dest, ep["steps"])
                samples.append(str(dest))
                rooms.add(room)
    finally:
        env.close()
    steps = [t["steps"] for t in kept]
    seconds = sum(t["wall_seconds"] for t in trials)
    proof = dict(episodes=len(kept), attempts=len(trials),
                 simulator_successes=sum(t["success"] for t in trials),
                 total_frames=len(ds), seeds=seeds, contract_exact=True,
                 stock_loader_samples=3 * len(kept),
                 encoded_streams_checked=3 * len(kept),
                 reset_rgb_max_mae_8bit=max(errors),
                 reset_goal_jpegs_exact=3 * len(kept),
                 max_joint_delta_rad=max(
                     abs(x) for p in (root / "sidecars").glob("*/frames.jsonl")
                     for line in p.read_text().splitlines()
                     for x in json.loads(line)["joint_delta"][:6]),
                 seconds_min=min(steps) / 20, seconds_max=max(steps) / 20,
                 seconds_median=float(np.median(steps) / 20),
                 shard_wall_seconds=seconds, frames_per_shard_second=(
                     sum(t["steps"] for t in trials) / seconds),
                 previews=samples)
    write_json(checks / "slice-proof.json", proof)
    print(json.dumps(proof, indent=2))


if __name__ == "__main__":
    main()
