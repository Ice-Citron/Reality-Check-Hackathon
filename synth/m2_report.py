"""Measure the four M2 pose conditions on the same seeds for each skill."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
from pathlib import Path
import subprocess

from .benchmark import GROUPS, strata, summarize
from .evaluate import M2_NOISE_LEVELS
from .simulator import check_seed, environment, rollout


def measure(job):
    skill, first, minimum, per_state, mm, deg = job
    env = environment(skill)
    try:
        state_count = len(strata(env.task_def, first, 1))
        count = max(per_state, math.ceil(minimum / state_count))
        rows = []
        for (_, states), seeds in strata(env.task_def, first, count):
            for seed in seeds:
                row = rollout(env, skill, seed, mm, deg)
                row["planned_states"] = states
                rows.append(row)
        return rows
    finally:
        env.close()


def write_csv(path, rows):
    with path.open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-seed", type=int, required=True)
    parser.add_argument("--min-trials", type=int, default=20)
    parser.add_argument("--per-state", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check_seed(args.first_seed)
    if min(args.min_trials, args.per_state, args.workers) < 1:
        parser.error("Trial counts and workers must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    revision = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", "synth"],
        cwd=Path(__file__).resolve().parents[1], text=True).strip()
    protocol = dict(synth_commit=revision, first_seed=args.first_seed,
                    min_trials=args.min_trials, per_state=args.per_state,
                    noise_levels_mm_deg=M2_NOISE_LEVELS, gate_rate=0.8,
                    noise_redraw="per request", units="mm and degrees")
    (args.output / "protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n")
    skills = [s for group in GROUPS.values() for s in group]
    jobs = [(s, args.first_seed, args.min_trials, args.per_state, mm, deg)
            for s in skills for mm, deg in M2_NOISE_LEVELS]
    results = defaultdict(dict)
    per_start = []
    with (args.output / "trials.jsonl").open("w", 1) as dest:
        with ProcessPoolExecutor(max_workers=args.workers) as workers:
            for rows in workers.map(measure, jobs):
                for row in rows:
                    print(json.dumps(row), file=dest)
                skill = rows[0]["skill"]
                mm, deg = rows[0]["position_mm"], rows[0]["rotation_deg"]
                successes = sum(r["success"] for r in rows)
                results[skill][mm] = (successes, len(rows))
                for summary in summarize(rows):
                    per_start.append(dict(position_mm=mm, rotation_deg=deg,
                                          **summary))
                print(skill, mm, deg, f"{successes}/{len(rows)}", flush=True)
    rates = []
    for skill, levels in results.items():
        result = {"skill": skill}
        for mm, _ in M2_NOISE_LEVELS:
            hits, attempts = levels[mm]
            prefix = "true" if not mm else f"{mm:g}mm"
            result[f"{prefix}_successes"] = hits
            result[f"{prefix}_attempts"] = attempts
            result[f"{prefix}_rate"] = hits / attempts
        hits, attempts = levels[5.]
        result["passes_5mm_gate"] = 5 * hits >= 4 * attempts
        rates.append(result)
    write_csv(args.output / "by-skill.csv", rates)
    write_csv(args.output / "by-start-and-order.csv", per_start)


if __name__ == "__main__":
    main()
