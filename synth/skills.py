"""Offline waypoint skills. Each call consumes only an injected pose source."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .poses import Pose, PoseSource


@dataclass(frozen=True)
class Waypoint:
    phase: str
    tcp: Pose
    gripper: float
    settle_steps: int


def top_down(axis, reference):
    x = np.array([axis[0], axis[1], 0.0])
    x /= np.linalg.norm(x)
    if x @ reference < 0:
        x = -x
    z = np.array([0.0, 0.0, -1.0])
    return np.column_stack((x, np.cross(z, x), z))


def m30_tray_lying(poses: PoseSource) -> Iterator[Waypoint]:
    """Pinch the shank, lift above the fixture and lower into the long tray."""
    part = poses.part("bolt")
    grasp_rot = top_down(part.rot[:, 0], [-1.0, 0.0, 0.0])
    target = poses.seat("bolt", "tray")
    place_rot = top_down(target.rot[:, 0], grasp_rot[:, 0])
    grasp = part.pos - 0.007 * part.rot[:, 0]
    # The pad extends ~137 mm from the TCP at a 30 mm aperture.
    grasp += [0.0, 0.0, 0.122]
    above = np.array([0.0, 0.0, 0.18])
    yield Waypoint("approach", Pose(grasp + above, grasp_rot), 1.0, 4)
    yield Waypoint("grasp", Pose(grasp, grasp_rot), 1.0, 6)
    yield Waypoint("grasp", Pose(grasp, grasp_rot), 0.0, 12)
    yield Waypoint("lift", Pose(grasp + above, grasp_rot), 0.0, 6)
    # Use the observed offset after lift to centre the part over the tray.
    held = poses.part("bolt")
    offset = grasp_rot.T @ (held.pos - (grasp + above))
    place = target.pos - place_rot @ offset + [0.0, 0.0, 0.007]
    yield Waypoint("transport", Pose(place + above, place_rot), 0.0, 4)
    yield Waypoint("align", Pose(place + above * 0.35, place_rot), 0.0, 4)
    yield Waypoint("place_or_insert", Pose(place, place_rot), 0.0, 5)
    yield Waypoint("release", Pose(place, place_rot), 1.0, 3)
    yield Waypoint("retreat", Pose(place + above, place_rot), 1.0, 12)


SKILLS = {"m30_tray_lying": m30_tray_lying}
