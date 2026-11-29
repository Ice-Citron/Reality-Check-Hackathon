"""Measure skill sensitivity to persistent part-pose errors on public tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
from synth import simulator
from synth.poses import Pose


class BiasedParts:
    """Hold each part’s base-frame pose bias fixed for one episode."""

    def __init__(self, source, seed, position_mm, rotation_deg):
        self.source = source
        self.seed = seed
        self.mm = position_mm
        self.deg = rotation_deg
        self.offsets = {}

    def part(self, name):
        if name not in self.offsets:
            key = hashlib.sha256(name.encode()).digest()[:4]
            rng = np.random.default_rng([self.seed, int.from_bytes(key, 'big')])
            directions = rng.normal(size=(2, 3))
            directions /= np.linalg.norm(directions, axis=1, keepdims=True)
            self.offsets[name] = (
                directions[0] * (self.mm / 1000),
                Rotation.from_rotvec(directions[1] * np.deg2rad(self.deg))
                .as_matrix())
        offset, rotation = self.offsets[name]
        pose = self.source.part(name)
        return Pose(pose.pos + offset, rotation @ pose.rot)

    def seat(self, part, seat):
        return self.source.seat(part, seat)


def measure(job):
    skill, seed_start, count = job
    env = simulator.environment(skill)
    try:
        rows = []
        with patch.object(simulator, 'NoisyPoses', BiasedParts):
            for seed in range(seed_start, seed_start + count):
                for mm, deg in ((0, 0), (0, 10), (5, 10), (10, 10),
                                (20, 10), (55, 10)):
                    rows.append(simulator.rollout(env, skill, seed, mm, deg))
        return rows
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--count', type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.count <= 500:
        parser.error('Use 1 to 500 held-out seeds')
    jobs = [(name, start, min(2, 31000 + args.count - start))
            for name in simulator.SKILLS if name != 'm30_tray_lying'
            for start in range(31000, 31000 + args.count, 2)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (args.output.open('x') as log,
          ProcessPoolExecutor(args.workers) as pool):
        pending = [pool.submit(measure, job) for job in jobs]
        for completed in as_completed(pending):
            for row in completed.result():
                print(json.dumps(row), file=log)
            log.flush()


if __name__ == '__main__':
    main()
