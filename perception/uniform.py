"""Training scenes with rejection sampling on the physical table surface."""

import argparse
import os
from pathlib import Path

import numpy as np

from . import generate as gen
from rc_engine.tasks import tabletop
from rc_engine.tasks.variation import gap, shape_of


class UniformEnv(gen.CaptureEnv):
    def _draw_episode(self, seed, profile_name, room=None):
        ep, layout = super()._draw_episode(seed, profile_name, room)
        rng = np.random.default_rng([seed, 0xA33])
        arm = gen.ArmController(self.model, gen.HOME_Q, gen.cell.BASE_Z)
        down = arm.pose_at(gen.HOME_Q).rot
        table = gen.cell.TABLE
        yaw = np.deg2rad(table["yaw_deg"])
        rot = np.array([[np.cos(yaw), -np.sin(yaw)],
                        [np.sin(yaw), np.cos(yaw)]])
        half = np.asarray(table["size"][:2]) / 2
        occupied = [shape_of(self._parts[n].part, xy, angle)
                    for n, (xy, angle) in ep.clutter_pose.items()]
        occupied.extend(s.shape(self._parts[n].part) for n, s in layout.items()
                        if s.pose == "leaning")
        for name in rng.permutation(list(layout)):
            start = layout[name]
            if start.pose == "leaning":
                continue
            tp = self._parts[name]
            extent = half - tp.part.footprint
            for _ in range(500):
                xy = table["centre_xy"] + rot @ rng.uniform(-extent, extent)
                limit = tabletop.SPAWN_REACH - tp.part.footprint
                if np.linalg.norm(xy) > limit:
                    continue
                placed = self._start(tp, start.pose, xy, start.yaw, ep.fixture)
                shape = placed.shape(tp.part)
                if not self._fixture_clear(shape, ep.fixture):
                    continue
                if any(gap(shape, s) < 0.015 for s in occupied):
                    continue
                palm = placed.pos - gen.BASE + [0., 0., 0.13]
                try:
                    arm.solve(gen.Pose(palm, down))
                except ValueError:
                    continue
                layout[name] = placed
                occupied.append(shape)
                break
            else:
                raise RuntimeError(f"No feasible table draw for {name}, {seed}")
        scene = {n: (self._parts[n].part, s.xy) for n, s in layout.items()}
        scene.update({n: (self._parts[n].part, xy)
                      for n, (xy, _) in ep.clutter_pose.items()})
        tray = tabletop.seats_for(self.task.fixture_spec or
                                  tabletop.FIXTURE_SPEC, ep.fixture)["tray"]
        ep.instruction = gen.variation.choose_instruction(
            ep, self.task.pool, scene, np.array(tray.xy))
        return ep, layout


def mix_original(source, dest, split):
    old = source / split
    new = dest / split
    (new / "images").mkdir(parents=True, exist_ok=True)
    files = list(old.glob("*.parquet")) + list((old / "images").glob("*.jpg"))
    for path in files:
        target = new / path.relative_to(old)
        if target.exists():
            if not target.samefile(path):
                raise ValueError(f"Non-source file at {target}")
            continue
        os.link(path, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--train-count", type=int, default=6000)
    parser.add_argument("--val-count", type=int, default=250)
    args = parser.parse_args()
    for split, first, n in (("train", 22000, args.train_count),
                            ("val", 30300, args.val_count)):
        mix_original(args.source, args.dest, split)
        gen.generate(split, n, args.dest, first_seed=first,
                     env_class=UniformEnv, prefix="uniform-")
