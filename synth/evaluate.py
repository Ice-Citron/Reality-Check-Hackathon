"""Run paired offline trials and emit one CSV row per skill and noise level."""

import argparse
import csv
import json
import sys

from .simulator import SKILLS, check_seed, environment, rollout


M2_NOISE_LEVELS = ((0., 0.), (2., 10.), (5., 10.), (10., 10.))


def seed_list(value):
    seeds = []
    for token in value.split(","):
        bounds = [int(x) for x in token.split("-")]
        if len(bounds) > 2 or bounds[-1] < bounds[0]:
            raise ValueError("Expected comma-separated seeds or ranges")
        check_seed(bounds[0])
        seeds.extend(range(bounds[0], bounds[-1] + 1))
    if len(set(seeds)) != len(seeds):
        raise ValueError("The seed list contains duplicates")
    return seeds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skill", choices=SKILLS, required=True)
    parser.add_argument("--seeds", required=True, type=seed_list)
    parser.add_argument("--noise", nargs=2, action="append", type=float,
                        metavar=("MM", "DEG"),
                        help="Repeat to override the four M2 report levels.")
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout)
    writer.writerow(("skill", "position_mm", "rotation_deg", "seeds",
                     "successes", "attempts", "success_rate", "kept"))
    env = environment(args.skill)
    try:
        for mm, deg in args.noise or M2_NOISE_LEVELS:
            trials = []
            for seed in args.seeds:
                row = rollout(env, args.skill, seed, mm, deg, trace=args.trace)
                trials.append(row)
                print(json.dumps(row), file=sys.stderr)
            count = sum(r["success"] for r in trials)
            seeds = ",".join(map(str, args.seeds))
            writer.writerow((args.skill, mm, deg, seeds,
                             count, len(trials), count / len(trials),
                             sum(r["kept"] for r in trials)))
    finally:
        env.close()


if __name__ == "__main__":
    main()
