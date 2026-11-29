"""Run both frozen models on saved policy JPEGs with the network disabled."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from .camera_poses import CameraPoses
from .geometry import PARTS


def run(sample, coarse, fine, side=None):
    records = json.loads(sample.read_text())
    source = CameraPoses(coarse, fine_weights=fine, side_weights=side)
    elapsed = {"stage_a": [], "stage_b": []}
    for index in range(16):
        case = records[index % len(records)]
        obs = case["obs"]
        name = case["target"]
        source.update(obs)
        torch.cuda.synchronize()
        start = time.perf_counter()
        tray = source.get_seat("tray")
        if side is not None:
            for part in PARTS:
                estimate = source.get(part)
                if estimate and not all(np.isfinite(v).all()
                                        for v in estimate.values()):
                    raise ValueError(f"Non-finite side estimate for {part}")
        torch.cuda.synchronize()
        middle = time.perf_counter()
        estimate = source.refine(name, obs)
        torch.cuda.synchronize()
        end = time.perf_counter()
        for value in (tray["centre"], *estimate.values()):
            if not np.isfinite(value).all():
                raise ValueError("Non-finite estimate")
        if name in PARTS:
            detected = source.get(name)
            if detected is not None:
                np.testing.assert_array_equal(detected["centre"],
                                              estimate["centre"])
        else:
            np.testing.assert_array_equal(source.get_seat(name)["centre"],
                                          estimate["centre"])
        if index >= 4:
            elapsed["stage_a"].append((middle-start)*1000)
            elapsed["stage_b"].append((end-middle)*1000)
    return {key + "_median_ms": float(np.median(v))
            for key, v in elapsed.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path,
                        default=Path("/samples/observation.json"))
    parser.add_argument("--coarse", type=Path,
                        default=Path("/weights/perception/modal-p1-epoch24"))
    parser.add_argument("--fine", type=Path,
                        default=Path("/weights/perception/fine-stage-b"))
    parser.add_argument("--side", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.sample, args.coarse, args.fine, args.side)))
