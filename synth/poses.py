"""Pose inputs for the offline skill library. Coordinates use the robot base."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Pose:
    """Position in metres and an active body-to-base rotation matrix."""

    pos: np.ndarray
    rot: np.ndarray


class PoseSource(Protocol):
    def part(self, name: str) -> Pose: ...

    def seat(self, part: str, seat: str) -> Pose:
        """Return the desired part-body pose for this seat."""
        ...


class NoisyPoses:
    """Apply fixed episode biases with random directions in the base frame."""

    def __init__(self, source, seed, position_mm, rotation_deg):
        levels = np.array([position_mm, rotation_deg], dtype=float)
        if not np.isfinite(levels).all() or min(levels) < 0 or levels[1] > 180:
            raise ValueError("Use finite mm >= 0 and degrees in [0, 180].")
        self.source = source
        self.rng = np.random.default_rng([seed, 0x504F5345])
        self.metres = position_mm / 1000
        self.radians = np.deg2rad(rotation_deg)
        self.bias = {}

    def _perturb(self, key, pose):
        if key not in self.bias:
            vec = self.rng.normal(size=(2, 3))
            vec /= np.linalg.norm(vec, axis=1, keepdims=True)
            rotation = Rotation.from_rotvec(self.radians * vec[1])
            self.bias[key] = self.metres * vec[0], rotation.as_matrix()
        offset, rotation = self.bias[key]
        return Pose(pose.pos + offset, rotation @ pose.rot)

    def part(self, name):
        return self._perturb(("part", name), self.source.part(name))

    def seat(self, part, seat):
        return self._perturb(("seat", part, seat), self.source.seat(part, seat))
