"""Regression checks for M4 replay, physics isolation and motion labels."""

import unittest

import numpy as np

from .simulator import EpisodeDraw, environment, episode, rollout
from .randomisation import PUBLIC, WIDE
from rc_engine.tasks import variation


class EpisodeTests(unittest.TestCase):
    def test_seed_mix(self):
        draws = [EpisodeDraw.from_seed(s, "m4") for s in range(20000, 30000)]
        np.testing.assert_allclose(
            [np.mean([d.tier == "wide" for d in draws]),
             np.mean([d.nominal_real_cell for d in draws]),
             np.mean([d.recovery_offset is not None for d in draws])],
            [0.30, 0.15, 0.10], atol=0.015)
        for seed, draw in enumerate(draws, 20000):
            if draw.nominal_real_cell:
                self.assertEqual(variation.draw_room(seed, PUBLIC), "real_cell")
                self.assertEqual(draw.profile.fixture_xy_m, 0.)
                self.assertEqual(draw.profile.fixture_yaw_deg, 0.)
            if draw.tier == "wide":
                self.assertTrue(0.6 <= draw.speed <= 1.)
                self.assertTrue(0.7 <= draw.physics.part_mass <= 1.5)
            else:
                self.assertTrue(0.8 <= draw.speed <= 1.)
                self.assertEqual(draw.physics.part_mass, 1.)
        self.assertEqual(WIDE.clutter_max, 3)
        self.assertIs(variation.PUBLIC, PUBLIC)

    def test_dynamics_restore_and_replay(self):
        env = environment("bolt_to_tray")
        self.addCleanup(env.close)
        seed = 29894
        draw = EpisodeDraw.from_seed(seed, "m4")
        self.assertTrue(draw.nominal_real_cell and draw.tier == "wide")
        baseline = EpisodeDraw.from_seed(seed, "public-only")
        with episode(env, seed, baseline):
            m = env.model
            mass, inertia = m.body_mass.copy(), m.body_inertia.copy()
            friction = m.geom_friction.copy()
            qpos = env.data.qpos.copy()
            wrist = m.camera("wrist").id
            mount = m.cam_pos[wrist].copy()
            lenses = m.cam_fovy.copy()
        with self.assertRaisesRegex(RuntimeError, "interrupt"):
            with episode(env, seed, draw):
                bodies = list(env.part_body.values())
                parts = list(env._geom_part)
                pads = [m.geom(f"gripper/{s}_pad1").id for s in ("left",
                                                                  "right")]
                table = m.geom("table").id
                f = draw.physics
                np.testing.assert_allclose(m.body_mass[bodies],
                                           mass[bodies] * f.part_mass)
                np.testing.assert_allclose(m.body_inertia[bodies],
                                           inertia[bodies] * f.part_mass)
                for ids, scale in ((parts, f.part_friction),
                                   (pads, f.pad_friction),
                                   (table, f.table_friction)):
                    np.testing.assert_allclose(m.geom_friction[ids],
                                               friction[ids] * scale)
                np.testing.assert_array_equal(m.cam_pos[wrist], mount)
                np.testing.assert_array_equal(m.cam_fovy, lenses)
                self.assertEqual(env.episode.room, "real_cell")
                self.assertEqual(env.fixture_pose, variation.FixturePose())
                raise RuntimeError("interrupt")
        np.testing.assert_array_equal(m.body_mass, mass)
        np.testing.assert_array_equal(m.body_inertia, inertia)
        np.testing.assert_array_equal(m.geom_friction, friction)
        with episode(env, seed, baseline):
            np.testing.assert_allclose(env.data.qpos, qpos, atol=1e-12, rtol=0)
        self.assertIs(variation.PUBLIC, PUBLIC)

    def test_recovery_repeats_across_variants(self):
        env = environment("bolt_to_tray")
        self.addCleanup(env.close)
        seed = 29113
        first = rollout(env, "bolt_to_tray", seed, mode="m4")
        rollout(env, "bolt_to_tray", seed + 1, mode="public-only")
        again = rollout(env, "bolt_to_tray", seed, mode="m4")
        self.assertEqual(first, again)
        self.assertTrue(first["recovery"] and first["recovery_corrected"])


if __name__ == "__main__":
    unittest.main()
