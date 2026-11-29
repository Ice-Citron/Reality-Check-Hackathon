"""Score each test layout with one frozen checkpoint."""

import argparse
from pathlib import Path

import torch

from .coarse import CoarseEstimator
from .dataset import SideDataset
from .evaluate import csv_file, scene_records, summary
from .train import loader, to_device


@torch.inference_mode()
def score(model, root, output):
    dataset = SideDataset(root, "test")
    rows = []
    for batch in loader(dataset, 8, False, 2):
        images, joints, _, index = to_device(batch, model.device)
        with torch.autocast(model.device.type, torch.bfloat16):
            out = model.model(images, joints)
        values = {k: v.cpu().numpy() for k, v in out.items()}
        for i, ix in enumerate(index):
            est = model.decode({k: v[i] for k, v in values.items()})
            rows.extend(scene_records(dataset.rows[int(ix)], est))
    output.mkdir(parents=True, exist_ok=True)
    csv_file(output / "test-details.csv", rows)
    totals = summary(rows)
    csv_file(output / "test-summary.csv", totals)
    overall = next(r for r in totals if r["target"] == "all_parts" and
                   r["split"] == "all")
    print(output.name, len(dataset), overall["position_mm_p50"],
          overall["position_mm_p90"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("sets", nargs="+", type=Path)
    args = parser.parse_args()
    est = CoarseEstimator(args.weights)
    for root in args.sets:
        score(est, root, args.output / root.name)
