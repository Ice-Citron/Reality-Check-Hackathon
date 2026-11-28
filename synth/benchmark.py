"""Balance trial seeds across public task variants and target start states."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
import json
from pathlib import Path
from statistics import median

from .simulator import SKILLS, check_seed, environment, rollout
from rc_engine.tasks.tabletop import _draw_pose


GROUPS = {
    "A": [s for s in SKILLS if s.endswith("_to_tray") and s != "bolt_to_tray"],
    "B": [s for s in SKILLS if "_to_bore_" in s],
    "C": [s for s in SKILLS if "_to_hex_" in s],
    "D": [s for s in SKILLS if s.startswith("pair_")],
    "E": [s for s in ("bolt_to_tray", "bolt_and_nut_to_fixture")
          if s in SKILLS],
}
OUT = Path.home() / "hackathon/synth_out/m2"


def strata(task, first_seed, count):
    groups = {}
    for index, scene in enumerate(task.scenes):
        parts = [scene.part(g.part) for g in scene.goals]
        for states in product(*[[s for s, _ in p.spawn.poses] for p in parts]):
            groups[index, states] = []
    seed = first_seed
    while any(len(v) < count for v in groups.values()):
        variant = task.variant_index(seed)
        scene = task.scenes[variant]
        states = {p.name: _draw_pose(p.spawn.poses, seed, i)
                  for i, p in enumerate(scene.parts)}
        key = variant, tuple(states[g.part] for g in scene.goals)
        if len(groups[key]) < count:
            groups[key].append(seed)
        seed += 1
        if seed - first_seed > 100000:
            raise ValueError(f"Unreachable start stratum in {task.task_id}")
    rank = {"lying": 0, "leaning": 1, "standing": 2, "on_edge": 2}
    return sorted(groups.items(), key=lambda item: max(
        rank[s] for s in item[0][1]))


def run_skill(args):
    skill, first, count, mm, deg = args
    env = environment(skill)
    rows = []
    try:
        for (_, planned), seeds in strata(env.task_def, first, count):
            for seed in seeds:
                row = rollout(env, skill, seed, mm, deg)
                row["planned_states"] = planned
                rows.append(row)
    finally:
        env.close()
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        order = r["order"]
        start = tuple(r["start_states"][name] for name in order)
        groups[(r["skill"], ">".join(order), "+".join(start))].append(r)
    for (skill, order, states), trials in sorted(groups.items()):
        n = len(trials)
        ok = sum(t["success"] for t in trials)
        reasons = Counter(s for t in trials for s in t["reasons"])
        yield dict(skill=skill, order=order, start_states=states,
                   attempts=n, successes=ok, success_rate=ok / n,
                   kept=sum(t["kept"] for t in trials),
                   median_seconds=median(t["steps"] for t in trials) / 20,
                   reasons=json.dumps(dict(reasons)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--group", choices=GROUPS)
    group.add_argument("--skill", choices=SKILLS)
    parser.add_argument("--per-state", type=int, default=8)
    parser.add_argument("--first-seed", type=int, default=12000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--noise", nargs=2, type=float, default=(0., 0.))
    args = parser.parse_args()
    check_seed(args.first_seed)
    if args.per_state < 1 or args.workers < 1:
        parser.error("per-state and workers must be positive")
    skills = GROUPS[args.group] if args.group else [args.skill]
    if not skills:
        parser.error("No tasks in this group")
    name = args.group or args.skill
    mm, deg = args.noise
    stem = f"{name}-{args.first_seed}-n{args.per_state}-{mm:g}mm-{deg:g}deg"
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(s, args.first_seed, args.per_state, mm, deg) for s in skills]
    rows = []
    with ProcessPoolExecutor(max_workers=min(len(skills), args.workers)) as p:
        for trials in p.map(run_skill, jobs):
            rows.extend(trials)
    summary = list(summarize(rows))
    with (OUT / f"{stem}.jsonl").open("w") as f:
        for row in rows:
            print(json.dumps(row), file=f)
    with (OUT / f"{stem}.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    for r in summary:
        print(r["skill"], r["order"], r["start_states"],
              f"{r['successes']}/{r['attempts']}", "kept", r["kept"],
              r["reasons"])


if __name__ == "__main__":
    main()
