"""Evaluate the frozen wrist checkpoint through the policy JPEG interface."""

import argparse
import base64
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .evaluate import csv_file, direction_error, hex_error
from .fine import WristEstimator, seat_on_fixture, wrist_mount
from .geometry import PARTS
from .train_fine import WristDataset


def evaluate(root, weights, folder):
    folder.mkdir(parents=True, exist_ok=True)
    dataset = WristDataset(root, "test")
    checks = []
    seen_seeds = set()
    seen_images = set()
    max_mount_mm = max_mount_rot = 0.
    for split in ("train", "val", "test"):
        data = dataset if split == "test" else WristDataset(root, split)
        seeds = {r["seed"] for r in data.rows}
        images = {hashlib.sha256((data.images / r["image"]).read_bytes())
                  .digest() for r in data.rows}
        if seeds & seen_seeds or images & seen_images:
            raise ValueError("Stage B splits share seed IDs or JPEG bytes")
        seen_seeds.update(seeds)
        seen_images.update(images)
        for r in data.rows:
            pos, rot = wrist_mount(r)
            true_rot = np.array(r["camera_rot"]).reshape(3, 3)
            delta = 1000 * np.linalg.norm(pos - r["camera_pos"])
            max_mount_mm = max(max_mount_mm, delta)
            max_mount_rot = max(max_mount_rot, np.max(abs(rot - true_rot)))
        radii = [r["radius_m"] for r in data.rows]
        heights = [r["height_m"] for r in data.rows]
        checks.append(dict(split=split, unique_seeds=len(seeds), n=len(data),
                           first=min(seeds), last=max(seeds),
                           unique_images=len(images),
                           min_radius_m=min(radii), max_radius_m=max(radii),
                           min_height_m=min(heights),
                           max_height_m=max(heights)))
    if max_mount_mm > .05 or max_mount_rot > 1.e-4:
        raise ValueError("Wrist mount mismatch", max_mount_mm, max_mount_rot)
    model = WristEstimator(weights)
    records = []
    times = []
    for i, row in enumerate(dataset.rows):
        jpg = (dataset.images / row["image"]).read_bytes()
        obs = dict(images={"wrist": base64.b64encode(jpg).decode("ascii")},
                   proprio={k: row[k] for k in ("ee_pos", "ee_quat")})
        name = row["target"]
        if i == 0:
            for _ in range(5):
                model.predict(name, obs)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        raw = model.predict(name, obs, fixture_plane=False)
        est = seat_on_fixture(name, raw, wrist_mount(obs["proprio"])[0])
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - started))
        rot = np.array(row["rot"]).reshape(3, 3)
        bolt = name.startswith("bolt")
        axis = rot[:, 0 if bolt else 2]
        centre = 1000 * np.linalg.norm(est["centre"] - row["pos"])
        record = {k: row[k] for k in ("seed", "target", "room", "tier",
                                      "start", "radius_m", "height_m")}
        record.update(centre_mm=centre, position_mm=centre,
                      axis_deg=direction_error(est["axis"], axis, bolt))
        if bolt:
            points = np.array(row["witnesses"]).reshape(2, 3)
            head, tip = 1000 * np.linalg.norm(
                np.array([est["head"], est["tip"]]) - points, axis=1)
            record.update(head_mm=head, tip_mm=tip, position_mm=max(head, tip))
        if name not in PARTS:
            record["raw_position_mm"] = 1000 * np.linalg.norm(
                raw["centre"] - row["pos"])
            record["raw_axis_deg"] = direction_error(raw["axis"], axis, False)
        if "hex" in est:
            record["hex_deg"] = hex_error(est, row)
            if name not in PARTS:
                record["raw_hex_deg"] = hex_error(raw, row)
        records.append(record)
    csv_file(folder / "details.csv", records)
    groups = defaultdict(list)
    for r in records:
        memberships = {"all": "all", "tier": r["tier"], "room": r["room"],
                       "start": r["start"], "offset": ("0-50mm" if r["radius_m"]
                       <= .05 else "50-100mm")}
        for dim, group in memberships.items():
            family = "all_parts" if r["target"] in PARTS else "all_seats"
            for label in ("all_targets", family, r["target"]):
                groups[dim, group, label].append(r)
    sums = []
    for (dim, group, target), rows in sorted(groups.items()):
        row = dict(split=dim, group=group, target=target, n=len(rows))
        for metric in ("position_mm", "centre_mm", "head_mm", "tip_mm",
                       "axis_deg", "hex_deg", "raw_position_mm",
                       "raw_axis_deg", "raw_hex_deg"):
            xs = [r[metric] for r in rows if metric in r]
            if xs:
                percentiles = (50, 90, 100)
                for p, v in zip(percentiles, np.percentile(xs, percentiles)):
                    row[f"{metric}_p{p}"] = v
        sums.append(row)
    csv_file(folder / "summary.csv", sums)
    stats = dict(splits=checks, max_mount_mm=max_mount_mm,
                 max_mount_matrix_delta=max_mount_rot,
                 calls=len(times), median_ms=float(np.median(times)),
                 p90_ms=float(np.percentile(times, 90)),
                 peak_mib=torch.cuda.max_memory_allocated()/2**20)
    (folder / "checks.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "weights", "folder"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    evaluate(args.root, args.weights, args.folder)
