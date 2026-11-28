"""Merge two local LeRobot releases and fit exact numeric normalization statistics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def numeric_stats(values: np.ndarray) -> dict[str, list]:
    if values.ndim != 2 or values.shape[1] != 7 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected finite seven-value state/action rows")
    return {
        "min": values.min(axis=0).tolist(),
        "max": values.max(axis=0).tolist(),
        "mean": values.mean(axis=0, dtype=np.float64).tolist(),
        "std": values.std(axis=0, dtype=np.float64).tolist(),
        "count": [len(values)],
        **{f"q{p:02d}": np.quantile(values, p / 100, axis=0).tolist() for p in (1, 10, 50, 90, 99)},
    }


def task_strings(root: Path) -> set[str]:
    import pyarrow.parquet as pq

    return set(pq.read_table(root / "meta/tasks.parquet").column("task").to_pylist())


def main() -> None:
    import pyarrow.parquet as pq
    from lerobot.datasets.aggregate import aggregate_datasets

    output_id, output, *sources = sys.argv[1:]
    root = Path(output)
    ids, paths = zip(*(spec.split("=", 1) for spec in sources), strict=True)
    roots = list(map(Path, paths))
    aggregate_datasets(list(ids), output_id, roots=roots, aggr_root=root)

    keys = ["observation.state", "action"]
    frames = [pq.read_table(path, columns=keys) for path in sorted((root / "data").glob("*/*.parquet"))]
    expected_frames = sum(json.loads((src / "meta/info.json").read_text())["total_frames"] for src in roots)
    expected_episodes = sum(json.loads((src / "meta/info.json").read_text())["total_episodes"] for src in roots)
    info = json.loads((root / "meta/info.json").read_text())
    if (info["total_episodes"], info["total_frames"], info["fps"]) != (expected_episodes, expected_frames, 20):
        raise RuntimeError("Merged dataset does not match source episode/frame counts at 20 Hz")
    if sum(len(frame) for frame in frames) != expected_frames:
        raise RuntimeError("Merged Parquet row count does not match dataset metadata")
    if task_strings(root) != set.union(*(task_strings(src) for src in roots)):
        raise RuntimeError("Merged task strings differ from the originals")

    stats_path = root / "meta/stats.json"
    stats = json.loads(stats_path.read_text())
    for key in keys:
        values = np.concatenate([np.asarray(table[key].to_pylist(), dtype=np.float64) for table in frames])
        stats[key] = numeric_stats(values)
    stats_path.write_text(json.dumps(stats, indent=2) + "\n")
    print(f"Merged {expected_episodes} episodes, {expected_frames} frames with fitted state/action quantiles")


if __name__ == "__main__":
    main()
