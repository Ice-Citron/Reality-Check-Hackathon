"""Regression checks for the score and journal semantics used in reports."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from analysis_stats import mean_interval, score_matrix, wilson
from report import budget_seconds, clamp_steps


class ReportTests(unittest.TestCase):

    def test_opposite_task_scores_cancel_within_each_seed(self):
        meta = {"tasks": ["a", "b"], "seeds": [101, 100]}
        rows = [{"task": task, "seed": seed, "score": score,
                 "failure_code": None}
                for task, seed, score in [("a", 100, 0), ("b", 101, 0),
                                          ("b", 100, 80), ("a", 101, 80)]]
        payload = {"episodes": rows, "breakdown": {"a": 40, "b": 40}}
        scores = score_matrix(payload, meta)
        ci = mean_interval(scores.mean(axis=0), np.random.default_rng(7))
        np.testing.assert_equal(ci, [40, 40])
        rows[0]["failure_code"] = "infra_error"
        with self.assertRaises(ValueError):
            score_matrix(payload, meta)

    def test_zero_success_preserves_uncertainty(self):
        lo, hi = wilson(0, 20)
        self.assertAlmostEqual(lo, 0)
        self.assertAlmostEqual(hi, 0.16112516, places=6)

    def test_clamps_overlap_and_skipped_chunk_elements(self):
        def action(value):
            return {"values": [value] * 6, "gripper": 0}

        records = [
            {"type": "clamped_action", "step": 0,
             "original": {"actions": [action(1)] * 3},
             "clamped": {"actions": [action(0.05)] * 3}},
            {"type": "engine_response", "step": 0,
             "response": {"info": {"applied": 1,
                                   "speed_scaled": {"tcp_speed": 1}}}},
            {"type": "held_action", "step": 1},
            {"type": "engine_response", "step": 1,
             "response": {"info": {"applied": 1}}},
            {"type": "policy_request", "step": 2},
            {"type": "engine_response", "step": 2,
             "response": {"info": {"applied": 1}}},
            {"type": "episode_end", "policy_seconds": 90},
        ]
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "episode.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in records))
            self.assertEqual(clamp_steps(path), 1)
            self.assertEqual(budget_seconds(path), 90)


if __name__ == "__main__":
    unittest.main()
