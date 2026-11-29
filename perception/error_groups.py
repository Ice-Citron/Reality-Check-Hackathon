"""Summarize present-part failures at the fixed presence threshold."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from .evaluate import csv_file
from .geometry import PARTS


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def groups(details, mask_path, dest):
    masks = {(r["seed"], r["target"]): r for r in read_csv(mask_path)}
    buckets = defaultdict(list)
    seen = set()
    for row in read_csv(details):
        part = row["target"]
        if part not in PARTS or row["present"] != "True":
            continue
        key = (row["seed"], part)
        seen.add(key)
        mask = masks[key]
        overlap = any(int(mask[v + "_covered_px"]) for v in ("left", "right"))
        visibility = "arm_overlap" if overlap else "no_arm_overlap"
        dims = (("all", "all"), ("start", row["start"]), ("tier", row["tier"]),
                ("overlap", visibility),
                ("start_tier_overlap", "/".join((row["start"], row["tier"],
                                                visibility))))
        for target in ("all_parts", part):
            for dimension, value in dims:
                buckets[target, dimension, value].append(row)
    if seen != set(masks):
        raise ValueError("Mask keys differ from present-part labels")
    summary = []
    for (target, dimension, value), rows in sorted(buckets.items()):
        detected = [r for r in rows if r["predicted"] == "True"]
        base = dict(target=target, dimension=dimension, group=value,
                    present=len(rows), detected=len(detected),
                    recall=len(detected)/len(rows))
        for selection, samples in (("all_present", rows),
                                   ("detected_only", detected)):
            record = dict(base, selection=selection, instances=len(samples))
            for metric in ("position_mm", "centre_mm", "axis_deg", "hex_deg"):
                values = [float(r[metric]) for r in samples if r.get(metric)]
                if values:
                    for p, x in zip((50, 90, 100),
                                    np.percentile(values, (50, 90, 100))):
                        record[f"{metric}_p{p}"] = x
            summary.append(record)
        # A deployed miss has no coordinates. Rank it past all finite errors.
        no_pose = dict(base, selection="miss_has_no_pose", instances=len(rows))
        for metric in ("position_mm", "centre_mm", "axis_deg", "hex_deg"):
            values = [float(r[metric]) if r["predicted"] == "True" else np.inf
                      for r in rows if r.get(metric)]
            if values:
                values.sort()
                for p in (50, 90, 100):
                    rank = int(np.ceil(len(values) * p / 100)) - 1
                    no_pose[f"{metric}_p{p}"] = values[rank]
        summary.append(no_pose)
    csv_file(dest, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("details", "masks", "dest"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    groups(args.details, args.masks, args.dest)
