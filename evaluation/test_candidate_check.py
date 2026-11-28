"""Regression cases for paired baseline selection and skill diagnostics."""

from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
import csv
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from candidate_check import best_previous, check_candidate, write_comparison
from common import PUBLIC, SETS, save_json
from pose_tolerance import passed_level, screening_rows
from skill_screen import CONDITIONS, LABEL, SEEDS


class BaselineTests(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.current = self.run_folder("current", 20)

    def run_folder(self, name, score, *, scorer="engine-v2", **changes):
        file = self.root / name
        file.mkdir()
        meta = dict(status="complete", seed_set="screening", tasks=list(PUBLIC),
                    seeds=list(SETS["screening"]), pack={"version": "v1"},
                    pose_source="camera", policy_mode="repo",
                    command=["--judged"], max_steps=None,
                    start_time="2026-11-28T20:00:00+00:00",
                    end_time="2026-11-28T19:59:00+00:00")
        meta.update(changes)
        save_json(file / "meta.json", meta)
        rows = [dict(task=t, seed=s, failure_code=None, score=score)
                for t in meta["tasks"] for s in meta["seeds"]]
        save_json(file / "raw.json", dict(
            total=score, scorer=scorer, episodes=rows,
            breakdown={t: score for t in PUBLIC}))
        return file

    def test_first_comparison_is_written(self):
        with redirect_stdout(io.StringIO()):
            baseline, path = write_comparison(self.current)
        self.assertIsNone(baseline)
        self.assertIn("No comparable previous", path.read_text())

    def test_rejection_archives_findings_before_engine_start(self):
        receipt = {"ok": False, "findings": [{"severity": "reject",
                                             "message": "Missing manifest"}]}
        args = Namespace(repo=self.root, weights_dir=self.root)
        with (patch("candidate_check.OUT", self.root),
              patch("candidate_check.pack_path", return_value=self.root),
              patch("candidate_check.repo_check", return_value=receipt),
              patch("candidate_check.public_engine") as engine,
              redirect_stdout(io.StringIO()),
              self.assertRaisesRegex(ValueError, "Missing manifest")):
            check_candidate(args)
        engine.assert_not_called()
        self.assertEqual(len(list(self.root.glob(
            "candidate_checks/*/repo-check.json"))), 1)

    def test_highest_eligible_total_wins_with_latest_tie_break(self):
        self.assertIsNone(best_previous(self.current))
        self.run_folder("lower", 1)
        self.run_folder("same-older", 60,
                        end_time="2026-11-28T19:00:00+00:00")
        best = self.run_folder("best", 60, policy_mode="server")
        for name, changes in [
                ("capped", {"max_steps": 5}),
                ("oracle", {"pose_source": "true"}),
                ("proxy", {"proxy_pack": "pack"}), ("other", {"pack": {}}),
                ("incomplete", {"status": "failed"}),
                ("short", {"seeds": [100]}),
                ("hunt", {"seed_set": "hunt"}), ("unjudged", {"command": []}),
                ("one-task", {"tasks": [PUBLIC[0]]}),
                ("different-scorer", {"scorer": "v1"}),
                ("later", {"end_time": "2026-11-28T20:10:00+00:00"})]:
            self.run_folder(name, 100, **changes)
        self.assertEqual(best_previous(self.current), best)
        invalid = self.run_folder("bad-coverage", 99)
        save_json(invalid / "raw.json", {"scorer": "engine-v2", "episodes": []})
        with redirect_stderr(io.StringIO()) as msg:
            self.assertEqual(best_previous(self.current), best)
        self.assertIn("bad-coverage", msg.getvalue())


class SkillPanelTests(unittest.TestCase):

    def test_gate_includes_exactly_eighty_percent(self):
        protocol = dict(noise_levels_mm_deg=[[10, 10], [20, 10], [35, 10]],
                        gate_rate=0.8)
        row = {"20mm_successes": 16, "20mm_attempts": 20,
               "35mm_successes": 15, "35mm_attempts": 20}
        self.assertEqual(passed_level(row, protocol), (20, 10, 16, 20))

    def test_partial_and_duplicate_panels_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "by-skill.csv"
            save_json(root / "protocol.json", dict(
                label=LABEL, seeds=SEEDS, skills=["demo"],
                conditions=CONDITIONS))
            with path.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["skill", "condition", "successes", "attempts",
                                 "label"])
                for c in CONDITIONS[:-1]:
                    writer.writerow(["demo", c, 0, 20, LABEL])
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                screening_rows(path)
            with path.open("a", newline="") as f:
                csv.writer(f).writerow(["demo", CONDITIONS[-1], 3, 20, LABEL])
            self.assertEqual(screening_rows(path)[0]["demo", "50mm"], (3, 20))
            with path.open("a", newline="") as f:
                csv.writer(f).writerow(["demo", CONDITIONS[-1], 3, 20, LABEL])
            with self.assertRaisesRegex(ValueError, "Invalid"):
                screening_rows(path)
