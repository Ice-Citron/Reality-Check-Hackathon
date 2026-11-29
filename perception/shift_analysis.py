"""Relate held-out position error to spawn distance and camera variation."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from . import generate as gen
from .dataset import read_rows
from .evaluate import csv_file
from .geometry import PARTS, SIDES


def camera_rotation(config):
    x, y = np.array(config["xyaxes"]).reshape(2, 3)
    x /= np.linalg.norm(x)
    y -= x * (x @ y)
    y /= np.linalg.norm(y)
    return np.column_stack((x, -y, -np.cross(x, y)))


def camera_data(row, point):
    stats = []
    for cam in row["cameras"]:
        name = cam["name"]
        if name not in SIDES:
            continue
        ref = gen.cell.CELL["cameras"][name]
        rotation = np.array(cam["rot"]).reshape(3, 3)
        nominal = camera_rotation(ref)
        distance = 1000 * np.linalg.norm(np.array(cam["pos"]) - ref["pos"])
        angle = np.rad2deg(np.arccos(np.clip(
            (np.trace(rotation.T @ nominal) - 1) / 2, -1, 1)))
        p = (point - cam["pos"]) @ rotation
        fx, fy, cx, cy = cam["intrinsics"]
        xy = p[:2] / p[2] * [fx, fy] + [cx, cy]
        stats.append((distance, angle, xy))
    return (np.sqrt(np.mean([s[0]**2 for s in stats])),
            np.sqrt(np.mean([s[1]**2 for s in stats])),
            np.array([s[2] for s in stats]))


def associations(rows, group_fields, columns):
    """Within-group rank correlations and standardized partial slopes."""
    labels = [tuple(r[field] for field in group_fields) for r in rows]
    _, group = np.unique(labels, axis=0, return_inverse=True)
    data = np.array([[r[k] for k in (*columns, "error_mm")] for r in rows])
    ranked = np.column_stack([rankdata(col) for col in data.T])
    counts = np.bincount(group)
    for i, col in enumerate(ranked.T):
        ranked[:, i] -= (np.bincount(group, weights=col) / counts)[group]
    ranked /= ranked.std(axis=0)
    slope = np.linalg.lstsq(ranked[:, :-1], ranked[:, -1], rcond=None)[0]
    corr = np.corrcoef(ranked.T)[:-1, -1]
    return [{"feature": name, "rank_corr": float(r), "partial_slope": float(s)}
            for name, r, s in zip(columns, corr, slope)]


def analyze(base):
    source = base / "stage-a-p1"
    retest = base / "modal-p1-retest"
    nxt = base / "next-stage"
    layouts = {"original": (source, retest / "original"),
               "minus-x": (retest / "shifted-data", retest / "shifted")}
    for direction in ("plus-x", "plus-y", "minus-y"):
        layouts[direction] = (nxt / direction, nxt / "baseline" / direction)
    nominal = {}
    for name in gen.TASKS:
        doc = json.loads((gen.TASK_DIR / f"{name}.json").read_text())
        nominal[name] = gen.TableTask.from_json(doc)
    origin_pixels = {}
    samples = []
    for label, (root, scores) in layouts.items():
        with (scores / "test-details.csv").open() as f:
            errors = {(int(r["seed"]), r["target"]): r["position_mm"]
                      for r in csv.DictReader(f)}
        for r in read_rows(root, "test"):
            task = nominal[r["task"]].scenes[r["variant"]]
            names = {p.name: p.spawn.xy for p in task.parts}
            if task.spawn_swap and r["seed"] % 2:
                a, b = [p.name for p in task.parts[:2]]
                names[a], names[b] = names[b], names[a]
            for p in r["parts"]:
                if (p["kind"] not in PARTS or p["role"] != "task" or
                        p["seated"] or p["start"] == "leaning"):
                    continue
                seed, kind = r["seed"], p["kind"]
                pos = np.array(p["pos"])
                distance, angle, pixels = camera_data(r, pos)
                key = (seed, p["name"], kind)
                if label == "original":
                    origin_pixels[key] = pixels
                if key not in origin_pixels:
                    continue
                motion = np.sqrt(np.mean(np.sum(
                    (pixels - origin_pixels[key])**2, axis=1)))
                samples.append(dict(layout=label, seed=seed, task=r["task"],
                                    part=kind, instance=p["name"],
                                    tier=r["tier"], spawn_mm=1000 *
                                    np.linalg.norm(pos[:2] - names[p["name"]]),
                                    camera_mm=distance, camera_deg=angle,
                                    part_motion_px=motion,
                                    error_mm=float(errors[seed, kind])))
    csv_file(nxt / "shift-association-inputs.csv", samples)
    results = {}
    results["all_layouts"] = associations(
        samples, ["task", "part", "tier"],
        ["spawn_mm", "camera_mm", "camera_deg"])
    results["within_seed_instance"] = associations(
        samples, ["seed", "instance"], ["spawn_mm", "part_motion_px"])
    results["original_only"] = associations(
        [r for r in samples if r["layout"] == "original"],
        ["task", "part", "tier"], ["spawn_mm", "camera_mm", "camera_deg"])
    results["n"] = len(samples)
    (nxt / "shift-associations.json").write_text(
        json.dumps(results, indent=2) + "\n")
    print(results, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    analyze(parser.parse_args().base)
