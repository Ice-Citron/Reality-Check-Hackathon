"""Measure the selected Stage A model on independently seeded scenes."""

import argparse
import base64
from collections import defaultdict
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from .coarse import CoarseEstimator
from .dataset import SideDataset, read_rows
from .geometry import FIXTURE_XY, PARTS, SEATS, SIDES, axis_frame
from .train import loader, to_device


def direction_error(estimate, truth, directed):
    dot = np.dot(estimate, truth)
    return np.rad2deg(np.arccos(np.clip(dot if directed else abs(dot), -1, 1)))


def hex_error(estimate, truth):
    """Compare physical flats after the shortest alignment of the two axes."""
    axis, tangent, across = axis_frame(estimate["axis"])
    angle = np.arctan2(*estimate["hex"]) / 6
    flat = np.cos(angle) * tangent + np.sin(angle) * across
    rotation = np.array(truth["rot"]).reshape(3, 3)
    target = rotation[:, 2]
    if axis @ target < 0:
        axis = -axis
    v = np.cross(axis, target)
    # Rodrigues' rotation, expressed through the cross product of unit axes.
    flat += np.cross(v, flat) + np.cross(v, np.cross(v, flat)) / (
        1 + axis @ target)
    delta = np.rad2deg(np.arctan2(target @ np.cross(rotation[:, 0], flat),
                                  rotation[:, 0] @ flat))
    return abs((delta + 30) % 60 - 30)


def part_record(name, est, part):
    record = dict(target=name, present=part is not None,
                  predicted=est["presence"] >= 0.5,
                  probability=est["presence"], confidence=est["confidence"])
    if part is None:
        return record
    centre = 1000 * np.linalg.norm(est["centre"] - part["pos"])
    bolt = name.startswith("bolt")
    record.update(centre_mm=centre, position_mm=centre, start=part["start"],
                  seated=part["seated"],
                  axis_deg=direction_error(est["axis"], part["axis"], bolt))
    if bolt:
        a, b = part["points"]
        head = 1000 * np.linalg.norm(est["head"] - a)
        tip = 1000 * np.linalg.norm(est["tip"] - b)
        record.update(head_mm=head, tip_mm=tip, position_mm=max(head, tip))
    if name.startswith("nut"):
        record["hex_deg"] = hex_error(est, part)
    return record


def scene_records(row, pred):
    parts = {p["kind"]: p for p in row["parts"] if p["kind"] in PARTS}
    records = [part_record(k, pred["parts"][k], parts.get(k)) for k in PARTS]
    true = np.array(row["fixture"])
    xy = 1000 * np.linalg.norm(pred["fixture"][:2] - true[:2])
    dyaw = np.rad2deg(pred["fixture"][2] - true[2])
    records.append(dict(target="fixture", position_mm=xy,
                        yaw_deg=abs((dyaw + 180) % 360 - 180)))
    for i, name in enumerate(SEATS):
        error = np.linalg.norm(pred["seats"][name]["centre"] - row["seats"][i])
        seat = dict(target=name, position_mm=1000 * error, axis_deg=0.,
                    present=True, predicted=True)
        if name.startswith("hex"):
            seat["hex_deg"] = abs((dyaw + 30) % 60 - 30)
        records.append(seat)
    starts = sorted({p["start"] for p in parts.values()})
    for record in records:
        record.update(seed=row["seed"], room=row["room"], tier=row["tier"],
                      scene_starts=",".join(starts))
    return records


METRICS = ("position_mm", "centre_mm", "head_mm", "tip_mm", "axis_deg",
           "hex_deg", "yaw_deg")


def summary(records):
    groups = defaultdict(list)
    for r in records:
        dims = [("all", "all"), ("room", r["room"]), ("tier", r["tier"])]
        dims += [("scene_start", v) for v in r["scene_starts"].split(",")]
        if "start" in r:
            dims += [("part_start", r["start"]),
                     ("placement", "seated" if r["seated"] else "unseated")]
        names = [r["target"]]
        if r["target"] in PARTS:
            names.append("all_parts")
        if r["target"] in SEATS:
            names.append("all_seats")
        for dim, group in dims:
            for name in names:
                groups[dim, group, name].append(r)
    result = []
    for (dim, group, name), rows in sorted(groups.items()):
        row = dict(split=dim, group=group, target=name, n=len(rows))
        if "present" in rows[0]:
            truth = np.array([r["present"] for r in rows])
            pred = np.array([r["predicted"] for r in rows])
            tp = (truth & pred).sum()
            row.update(positives=int(truth.sum()), tp=int(tp),
                       fp=int((~truth & pred).sum()),
                       fn=int((truth & ~pred).sum()),
                       accuracy=float((truth == pred).mean()),
                       recall=float(tp / truth.sum()) if truth.any() else None,
                       precision=float(tp / pred.sum()) if pred.any() else None)
        for key in METRICS:
            values = [r[key] for r in rows if key in r]
            if values:
                for p, val in zip((50, 90, 100), np.percentile(values,
                                                              [50, 90, 100])):
                    row[f"{key}_p{p}"] = float(val)
        result.append(row)
    return result


def csv_file(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def latency(est, dataset):
    inputs = []
    for index in np.linspace(0, len(dataset) - 1, 40, dtype=int):
        row = dataset.rows[index]
        images = {name: base64.b64encode((dataset.images /
                  f"{row['seed']}_{name}.jpg").read_bytes()).decode("ascii")
                  for name in SIDES}
        inputs.append(dict(images=images, proprio={"joint_pos":
                                                  row["joint_pos"]}))
    for obs in inputs[:5]:
        est.predict(obs)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ms = []
    for obs in inputs:
        start = time.perf_counter()
        est.predict(obs)
        torch.cuda.synchronize()
        ms.append((time.perf_counter() - start) * 1000)
    return dict(calls=len(inputs), median_ms=np.median(ms),
                p90_ms=np.percentile(ms, 90), max_ms=max(ms),
                peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)


def mean_baseline(root, dataset):
    by_kind = defaultdict(list)
    for row in read_rows(root, "train"):
        for p in row["parts"]:
            if p["kind"] in PARTS:
                by_kind[p["kind"]].append(p)
    means = {}
    for kind, parts in by_kind.items():
        key = "points" if kind.startswith("bolt") else "pos"
        means[kind] = np.mean([p[key] for p in parts], axis=0)
    errors = []
    for row in dataset.rows:
        for p in row["parts"]:
            if p["kind"] not in PARTS:
                continue
            key = "points" if p["kind"].startswith("bolt") else "pos"
            delta = means[p["kind"]] - p[key]
            errors.append(np.max(np.linalg.norm(delta, axis=-1)))
    xy = np.array([r["fixture"][:2] for r in dataset.rows]) - FIXTURE_XY
    return dict(part_mm=np.percentile(1000 * np.array(errors), [50, 90])
                .tolist(), fixture_mm=np.percentile(
                    1000 * np.linalg.norm(xy, axis=-1), [50, 90]).tolist())


def markdown_table(rows, keys, headings):
    lines = ["| " + " | ".join(headings) + " |",
             "| " + " | ".join("---" for _ in keys) + " |"]
    for row in rows:
        values = []
        for key in keys:
            value = row.get(key)
            if value is None:
                values.append("—")
            elif key in ("accuracy", "recall"):
                values.append(f"{100 * value:.1f}%")
            elif isinstance(value, float):
                values.append(f"{value:.1f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def write_report(dest, results, run):
    overall = {r["target"]: r for r in results if r["split"] == "all"}
    order = ("all_parts", *PARTS, "fixture", "all_seats", *SEATS)
    table = markdown_table(
        [overall[k] for k in order],
        ("target", "positives", "accuracy", "recall", "position_mm_p50",
         "position_mm_p90", "position_mm_p100", "axis_deg_p50", "hex_deg_p50"),
        ("Target", "Present", "Acc.", "Recall", "Median mm", "P90 mm",
         "Max mm", "Median axis °", "Median hex °"))
    time_ms = run["timing"]
    lines = [
        "# P1 Stage A test report", "",
        "The checkpoint uses two full-resolution side views and six joint "
        "angles. Validation loss selected epoch " + str(run["epoch"]) + ".",
        "The test uses all 500 seeds from 31000 through 31499.",
        "The Stage A targets are 10 mm median and 25 mm at P90.", "",
        *table, "",
        "Position error includes every present part, even a missed detection.",
        "For bolts, the error is the larger head or tip displacement per bolt.",
        "Nuts and washers use 3D centre error. The fixture uses XY error.",
        "Pocket and bore centres are at their mouths. The tray uses its floor.",
        "All seven seats exist in every scene. Their vertical axes follow the "
        "fixture model. Seat presence and axis scores follow this assumption.",
        "Bolt axes are directed. Nut and washer axes are unoriented.",
        "Hex errors use equivalent flats after axis alignment.", "",
        "## Test strata", "",
        "These rows pool the parts. Each scene can contain multiple starts.",
        "The full CSV also breaks each stratum down by individual part and "
        "seat. Its part_start rows measure each present part's own start.", "",
        *markdown_table(
            [r for r in results if r["target"] == "all_parts" and
             r["split"] in ("room", "tier", "scene_start")],
            ("split", "group", "positives", "accuracy", "position_mm_p50",
             "position_mm_p90", "position_mm_p100"),
            ("Split", "Group", "Present", "Acc.", "Median mm", "P90 mm",
             "Max mm")), "",
        "## Runtime", "",
        f"Median {time_ms['median_ms']:.2f} ms, P90 "
        f"{time_ms['p90_ms']:.2f} ms, max {time_ms['max_ms']:.2f} ms over "
        f"{time_ms['calls']} warm single-observation calls on the laptop GPU.",
        "This includes base64 and JPEG decode, host/device transfers, the "
        "network and geometric output conversion.",
        f"PyTorch peak allocated {time_ms['peak_allocated_mib']:.1f} MiB, "
        f"peak reserved {time_ms['peak_reserved_mib']:.1f} MiB.",
        "Driver and other processes are outside these allocator figures.", "",
        "The training-mean part predictor scored "
        f"{run['mean_baseline']['part_mm'][0]:.1f} mm median and "
        f"{run['mean_baseline']['part_mm'][1]:.1f} mm P90.",
        "It uses a separate training-set mean for each kit kind.", "",
        "[Full metrics](test-summary.csv) · [Per-scene errors]"
        "(test-details.csv) · [Runtime and baseline](test-run.json)", ""]
    (dest / "REPORT.md").write_text("\n".join(lines))


@torch.inference_mode()
def evaluate(root, weights, dest):
    dest.mkdir(parents=True, exist_ok=True)
    est = CoarseEstimator(weights)
    dataset = SideDataset(root, "test")
    seeds = [row["seed"] for row in dataset.rows]
    if sorted(seeds) != list(range(31000, 31500)):
        raise ValueError("Test requires all 500 distinct test seeds")
    timing = latency(est, dataset)
    records = []
    for batch in loader(dataset, 8, False, 2):
        images, joints, _, indices = to_device(batch, est.device)
        with torch.autocast("cuda", torch.bfloat16):
            out = est.model(images, joints)
        out = {k: v.cpu().numpy() for k, v in out.items()}
        for i, index in enumerate(indices):
            pred = est.decode({k: v[i] for k, v in out.items()})
            records += scene_records(dataset.rows[int(index)], pred)
    csv_file(dest / "test-details.csv", records)
    results = summary(records)
    csv_file(dest / "test-summary.csv", results)
    result = dict(test_seeds=len(seeds), epoch=est.config["best_epoch"],
                  timing=timing, mean_baseline=mean_baseline(root, dataset))
    (dest / "test-run.json").write_text(json.dumps(result, indent=2) + "\n")
    write_report(dest, results, result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    base = Path.home() / "hackathon"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=base / "perception_out" /
                        "stage-a-p1")
    parser.add_argument("--weights", type=Path, default=base / "weights_out" /
                        "perception")
    parser.add_argument("--dest", type=Path, default=base / "perception_out" /
                        "p1-eval")
    args = parser.parse_args()
    evaluate(args.root, args.weights, args.dest)
