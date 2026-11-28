"""Seeded M4 scene, dynamics and expert motion for demonstration episodes."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
import json
from threading import Lock
from unittest.mock import patch

import mujoco
import numpy as np
from rc_engine.tasks import variation


PUBLIC = variation.PUBLIC
_RESET_LOCK = Lock()


def _wide_profile():
    doc = json.loads((variation.PROFILE_DIR / "public.json").read_text())
    doc["clutter"]["max"] = 3
    doc["fixture_pose"] = {"xy_m": 0.06, "yaw_deg": 25}
    doc["camera_jitter"] = {"pos_m": 0.03, "rot_deg": 3}
    doc["light"].update(intensity=[0.7, 1.3], kelvin=[4000, 7500],
                        ambient=[0.8, 1.2])
    for field in ("table_tint", "fixture_shade", "part_shade"):
        doc[field] *= 2
    return variation.Profile.from_json(doc)


WIDE = _wide_profile()


@dataclass(frozen=True)
class Physics:
    part_mass: float = 1.
    part_friction: float = 1.
    pad_friction: float = 1.
    table_friction: float = 1.


@dataclass(frozen=True)
class EpisodeDraw:
    mode: str
    tier: str
    nominal_real_cell: bool
    speed: float
    physics: Physics
    hover_offset: tuple
    recovery_offset: tuple | None

    @classmethod
    def from_seed(cls, seed, mode):
        motion = np.random.default_rng([seed, 51])
        if mode == "public-only":
            return cls(mode, "public", False, motion.uniform(0.8, 1.),
                       Physics(), (0., 0., 0.), None)
        if mode != "m4":
            raise ValueError(f"Unknown episode randomisation mode: {mode}")
        rng = np.random.default_rng([seed, 0x4D34])
        wide, anchor, recovery = rng.random(3) < (0.30, 0.60, 0.10)
        # Keep the original uniform room draw: 60% of real_cell is ~15% overall.
        anchor = bool(anchor and variation.draw_room(seed, PUBLIC)
                      == "real_cell")
        physics = Physics()
        if wide:
            physics = Physics(rng.uniform(0.7, 1.5), *rng.uniform(0.7, 1.3, 3))
        height = motion.uniform(-0.02, 0.02) if wide else 0.
        hover = (*motion.uniform(-0.002, 0.002, 2), height)
        offset = None
        if recovery:
            angle = motion.uniform(-np.pi, np.pi)
            radius = motion.uniform(0.008, 0.015)
            offset = (radius * np.cos(angle), radius * np.sin(angle), 0.)
        speed = motion.uniform(0.6 if wide else 0.8, 1.)
        return cls(mode, "wide" if wide else "public", anchor, speed, physics,
                   hover, offset)

    @property
    def profile(self):
        source = WIDE if self.tier == "wide" else PUBLIC
        if self.nominal_real_cell:
            return replace(source, fixture_xy_m=0., fixture_yaw_deg=0.)
        return source

    def metadata(self):
        return dict(randomisation_mode=self.mode, tier=self.tier,
                    nominal_real_cell=self.nominal_real_cell,
                    physics_multipliers=asdict(self.physics),
                    speed_scale=self.speed, hover_offset_m=self.hover_offset,
                    recovery_requested=self.recovery_offset is not None,
                    recovery_offset_m=self.recovery_offset)


@contextmanager
def episode(env, seed, draw):
    # The public reset accepts a profile name. Scope the profile binding to
    # this reset; independent generator workers each own their simulator.
    with _RESET_LOCK, patch.object(variation, "PUBLIC", draw.profile):
        # The engine caches goals by seed, variant and public profile name.
        # Two draws at the same seed can use different fixture/camera ranges.
        env._goal_episode = None
        obs = env.reset(seed, {"profile": "public"})
    if draw.tier == "public":
        yield obs
        return
    model = env.model
    bodies = list(env.part_body.values())
    parts = list(env._geom_part)
    pads = [model.geom(f"gripper/{side}_pad1").id for side in ("left", "right")]
    table = model.geom("table").id
    mass = model.body_mass[bodies].copy()
    inertia = model.body_inertia[bodies].copy()
    friction = model.geom_friction.copy()
    scratch = mujoco.MjData(model)
    factors = draw.physics
    try:
        model.body_mass[bodies] = mass * factors.part_mass
        model.body_inertia[bodies] = inertia * factors.part_mass
        model.geom_friction[parts] *= factors.part_friction
        model.geom_friction[pads] *= factors.pad_friction
        model.geom_friction[table] *= factors.table_friction
        # Recompute qpos0-dependent constants without resetting live joints.
        mujoco.mj_setConst(model, scratch)
        mujoco.mj_forward(model, env.data)
        yield obs
    finally:
        model.body_mass[bodies] = mass
        model.body_inertia[bodies] = inertia
        model.geom_friction[:] = friction
        mujoco.mj_setConst(model, scratch)
        mujoco.mj_forward(model, env.data)


def vary_waypoints(waypoints, draw):
    """Vary the elevated hover and apply one pre-grasp excursion."""
    if draw.mode == "public-only":
        yield from waypoints
        return
    first_hover = None
    recovery = draw.recovery_offset
    for wp in waypoints:
        if wp.phase != "approach":
            first_hover = None
            yield wp
            continue
        if first_hover is None:
            first_hover = wp.tcp.pos.copy()
        if not np.array_equal(wp.tcp.pos, first_hover):
            yield wp
            continue
        hover = replace(wp.tcp, pos=wp.tcp.pos + draw.hover_offset)
        yield replace(wp, tcp=hover)
        if recovery is not None:
            displaced = replace(hover, pos=hover.pos + recovery)
            yield replace(wp, tcp=displaced, recovery_step="offset")
            yield replace(wp, tcp=hover, recovery_step="correction")
            recovery = None
