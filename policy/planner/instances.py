"""Keep the identities named by an instruction across fresh camera scans."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from .instructions import ScenePart


class Instances:
    def __init__(self):
        self.subjects = {}
        self.last_xy = {}
        self.part_ids = {}

    def update(self, detections, world):
        # A release changes the expected location. These priors identify parts;
        # only detections from this scan enter the world used for motion.
        for name in world._parts:
            self.last_xy[name] = world.part_pose(name)[0][:2].copy()
        matched = {}
        for kind in {p.part_id for p in detections}:
            old = [n for n, pid in self.part_ids.items() if pid == kind]
            new = [p for p in detections if p.part_id == kind]
            if not old:
                continue
            previous = np.array([self.last_xy[n] for n in old])
            observed = np.array([p.position[:2] for p in new])
            distances = np.linalg.norm(previous[:, None] - observed, axis=2)
            rows, cols = linear_sum_assignment(distances)
            for row, col in zip(rows, cols):
                if len(old) == len(new) == 1 or distances[row, col] < 0.10:
                    matched[id(new[col])] = old[row]
        parts = []
        for p in detections:
            name = matched.get(id(p))
            xy = tuple(map(float, p.position[:2]))
            if name is None:
                name = f"p{len(self.subjects)}_{p.part_id}"
                self.subjects[name] = ScenePart(name, p.kind, p.size, xy)
                self.part_ids[name] = p.part_id
            self.last_xy[name] = xy
            parts.append((name, p.part_id, p.position, p.rotation))
        world.set_parts(parts)
