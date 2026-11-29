"""Render matched public-seed translations of the authored spawn pads."""

import argparse
from collections import defaultdict
import copy
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import generate as gen


def instantiate(doc, seed):
    """Collapse the public pad jitter to its actual draw for this seed."""
    scene = copy.deepcopy(doc)
    parts = scene["parts"]
    if scene.get("spawn_swap") and seed % 2:
        for key in ("xy", "jitter"):
            a, b = parts[0]["spawn"], parts[1]["spawn"]
            a[key], b[key] = b[key], a[key]
    scene["spawn_swap"] = False
    rng = np.random.default_rng(seed)
    for part in parts:
        spawn = part["spawn"]
        uniform = rng.uniform(-1., 1., 2)
        rng.uniform(-1., 1.)  # the yaw draw
        spawn["xy"] = (spawn["xy"] + uniform * spawn["jitter"]).tolist()
        spawn["jitter"] = [0., 0.]
    return scene


def generate(source, destination, dx, dy):
    directory = destination / "test"
    images = directory / "images"
    images.mkdir(parents=True, exist_ok=True)
    tasks = defaultdict(list)
    for shard in sorted((source / "test").glob("*.parquet")):
        for row in pq.read_table(shard, columns=["seed", "task"]).to_pylist():
            tasks[row["task"]].append(row["seed"])
    profiles = {"public": gen.variation.PUBLIC, "wide": gen.wide_profile()}
    excluded = {}
    for name, seeds in tasks.items():
        doc = json.loads((gen.TASK_DIR / f"{name}.json").read_text())
        for variant in doc.get("variants", [doc]):
            for part in variant["parts"]:
                xy = part["spawn"]["xy"]
                xy[:] = [round(xy[0] + dx, 6), round(xy[1] + dy, 6)]
        env = None
        try:
            task = gen.TableTask.from_json(doc)
        except ValueError:
            if dy != -.06 or name != "bolt_and_nut_to_fixture":
                raise
            task = None
        rows = []
        try:
            if task is not None:
                env = gen.CaptureEnv(task)
                env.configure_episode("three_view", None)
            for seed in seeds:
                if task is None:
                    try:
                        single = gen.TableTask.from_json(instantiate(doc, seed))
                    except ValueError as exc:
                        excluded[seed] = str(exc)
                        continue
                    env = gen.CaptureEnv(single)
                    env.configure_episode("three_view", None)
                rows.append(gen.capture(env, seed, images, profiles))
                if task is None:
                    env.close()
                    env = None
            pq.write_table(pa.Table.from_pylist(rows, schema=gen.LABEL_SCHEMA),
                           directory / f"{name}.parquet")
        finally:
            if env is not None:
                env.close()
    (destination / "excluded.json").write_text(json.dumps(excluded, indent=2))
    print(destination.name, "included", sum(map(len, tasks.values())) -
          len(excluded), "excluded", excluded, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for label, dx, dy in (("plus-x", .06, 0), ("plus-y", 0, .06),
                          ("minus-y", 0, -.06)):
        generate(args.source, args.output / label, dx, dy)
