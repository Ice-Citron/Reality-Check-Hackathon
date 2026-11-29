"""Isolate tripod jitter on fixed original and shifted test scenes."""

import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

from . import generate as gen
from .coarse import CoarseEstimator
from .dataset import read_rows
from .evaluate import csv_file, part_record
from .geometry import PARTS, SIDES


def run(weights, original, shifted, output):
    estimator = CoarseEstimator(weights)
    profiles = {"public": gen.variation.PUBLIC, "wide": gen.wide_profile()}
    records = []
    layouts = (("original", original, 0.), ("+X", shifted, .06))
    quality = [cv2.IMWRITE_JPEG_QUALITY, 90]
    for layout, root, delta in layouts:
        tasks = defaultdict(list)
        for row in read_rows(root, "test"):
            tasks[row["task"]].append(row)
        for name, rows in tasks.items():
            doc = json.loads((gen.TASK_DIR / f"{name}.json").read_text())
            for variant in doc.get("variants", [doc]):
                for part in variant["parts"]:
                    xy = part["spawn"]["xy"]
                    xy[0] = round(xy[0] + delta, 6)
            env = gen.CaptureEnv(gen.TableTask.from_json(doc))
            env.configure_episode("three_view", None)
            try:
                for row in rows:
                    seed = row["seed"]
                    gen.prepare_scene(env, seed, profiles)
                    for fraction in (0., .5, 1.):
                        shifts = {name: (fraction * np.array(pos),
                                         fraction * np.array(angle))
                                  for name, (pos, angle) in
                                  env.episode.camera_offset.items()}
                        env._apply_cameras(replace(env.episode,
                                                   camera_offset=shifts))
                        mujoco.mj_forward(env.model, env.data)
                        jpgs = {}
                        for cam in SIDES:
                            rgb = env._grab(env.data, cam, (640, 360))
                            ok, buf = cv2.imencode(".jpg", rgb[:, :, ::-1],
                                                   quality)
                            if not ok:
                                raise OSError("JPEG encode failed")
                            jpgs[cam] = buf.tobytes()
                            if fraction == 1.:
                                image = f"{seed}_{cam}.jpg"
                                path = root / "test/images" / image
                                if jpgs[cam] != path.read_bytes():
                                    raise ValueError(f"Replay differs {path}")
                        obs = dict(images=jpgs,
                                   proprio={"joint_pos": row["joint_pos"]})
                        estimates = estimator.predict(obs)["parts"]
                        for part in row["parts"]:
                            kind = part["kind"]
                            if kind not in PARTS:
                                continue
                            metrics = part_record(kind, estimates[kind], part)
                            records.append(dict(
                                layout=layout, seed=seed, target=kind,
                                tier=row["tier"], fraction=fraction,
                                position_mm=metrics["position_mm"]))
            finally:
                env.close()
        print(layout, "complete", flush=True)
    csv_file(output, records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "original", "shifted", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.weights, args.original, args.shifted, args.output)
