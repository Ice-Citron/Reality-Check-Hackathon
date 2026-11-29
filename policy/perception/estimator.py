"""Translate Sahana's base-frame camera estimates into the planner's world."""

from dataclasses import dataclass

import numpy as np
import torch

from perception.camera_poses import body_pose
from perception.coarse import CoarseEstimator


@dataclass(frozen=True)
class PartEstimate:
    part_id: str
    kind: str
    size: int
    position: np.ndarray
    rotation: np.ndarray


@dataclass(frozen=True)
class Scene:
    fixture: tuple[float, float, float]
    parts: dict[str, PartEstimate]


class SceneEstimator:
    def __init__(self, weights, base_origin):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CoarseEstimator(weights, device=device)
        # The public arm's base axes align with world axes. Its origin is
        # 0.187 m above the table. Use the origin from the planner's robot.
        self.base_origin = np.array(base_origin, dtype=float)

    def estimate(self, observation):
        prediction = self.model.predict(observation)
        parts = {}
        for part_id, values in prediction["parts"].items():
            if not values["presence"] >= 0.5:  # CameraPoses' published threshold
                continue
            position, rotation = body_pose(part_id, values)
            kind, size = part_id.split("_m")
            parts[part_id] = PartEstimate(
                part_id, kind, int(size.split("x")[0]),
                position + self.base_origin, rotation,
            )
        return Scene(tuple(map(float, prediction["fixture"])), parts)
