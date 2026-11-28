"""Summaries of recorded scores. A column contains one complete seed block."""

from pathlib import Path

import numpy as np


def wilson(successes, trials):
    if (Path(__file__).parent / "evalkit.py").is_file():
        from evalkit import wilson as team_wilson
        return team_wilson(successes, trials)
    from scipy.stats import binomtest
    return binomtest(successes, trials).proportion_ci(method="wilson")


def interval_text(interval, *, percent=False):
    scale = 100 if percent else 1
    return f"[{interval[0] * scale:.2f}, {interval[1] * scale:.2f}]"


def mean_interval(seed_scores, rng):
    draws = rng.choice(seed_scores, size=(20000, len(seed_scores)))
    return np.quantile(draws.mean(axis=1), [0.025, 0.975])


def draw_range(scores, rng):
    task_draws = [rng.choice(row, size=(20000, 4)).mean(axis=1)
                  for row in scores]
    return np.quantile(np.mean(task_draws, axis=0), [0.05, 0.95])


def score_matrix(payload, meta):
    keyed = {(r["task"], r["seed"]): r for r in payload["episodes"]}
    tasks, seeds = meta["tasks"], meta["seeds"]
    expected = {(t, s) for t in tasks for s in seeds}
    if set(keyed) != expected or len(keyed) != len(payload["episodes"]):
        raise ValueError("Expected exactly one episode per task and seed.")
    values = []
    for task in tasks:
        row = []
        for seed in seeds:
            episode = keyed[task, seed]
            value = episode["score"]
            if value is None and episode["failure_code"]:
                value = 0.0
            if episode["failure_code"] == "infra_error" or value is None:
                raise ValueError(f"Missing engine score for {task}, {seed}.")
            row.append(value)
        if not np.isclose(np.mean(row), payload["breakdown"][task],
                          atol=0.000001, rtol=0):
            raise ValueError(f"Episode mean differs from runner for {task}.")
        values.append(row)
    return np.asarray(values, dtype=float)
