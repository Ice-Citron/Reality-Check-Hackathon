"""Compare recorded scores and successes on identical task/seed pairs."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binomtest

from analysis_stats import interval_text, mean_interval, score_matrix
from common import load_json
from report import compact, run_folder


def paired_success(a, b):
    a_only = sum(x and not y for x, y in zip(a, b, strict=True))
    b_only = sum(y and not x for x, y in zip(a, b, strict=True))
    discordant = a_only + b_only
    if (Path(__file__).parent / "evalkit.py").is_file():
        from evalkit import paired_test
        result = paired_test(a, b)
        test = f"evalkit exact McNemar {json.dumps(result, default=str)}"
    else:
        p = binomtest(a_only, discordant, 0.5).pvalue if discordant else 1.0
        test = f"exact McNemar p={p:.6g} (SciPy exact binomial)"
    return f"A-only {a_only}, B-only {b_only}, {test}"


def compare(folder_a, folder_b):
    ma, mb = (load_json(f / "meta.json") for f in (folder_a, folder_b))
    if ma["status"] != "complete" or mb["status"] != "complete":
        raise ValueError("Both runs must be complete.")
    if (ma["seed_set"] != mb["seed_set"]
            or set(ma["seeds"]) != set(mb["seeds"])):
        raise ValueError("Seed sets differ.")
    if ma["pack"] != mb["pack"]:
        raise ValueError("Pack versions differ.")
    if set(ma["tasks"]) != set(mb["tasks"]):
        raise ValueError("Task sets differ. Each episode needs its pair.")
    for task in ma["tasks"]:
        if ((ma.get("proxy_tasks") or {}).get(task) !=
                (mb.get("proxy_tasks") or {}).get(task)):
            raise ValueError("Proxy task specifications differ.")
    tasks, seeds = sorted(ma["tasks"]), sorted(ma["seeds"])
    layout = {"tasks": tasks, "seeds": seeds}
    ra, rb = (load_json(f / "raw.json") for f in (folder_a, folder_b))
    a, b = (score_matrix(r, layout) for r in (ra, rb))
    diff = (a - b).mean(axis=0)
    lines = [f"A = {ma['run_id']} ({ma['label']}, pose {ma['pose_source']})",
             f"B = {mb['run_id']} ({mb['label']}, pose {mb['pose_source']})",
             f"{len(tasks) * len(seeds)} paired episodes."]
    diagnostic = (ma["seed_set"] == "hunt"
                  or ma["max_steps"] is not None or mb["max_steps"] is not None)
    observed = f"Paired mean points A minus B: {np.mean(diff):+.3f}"
    if diagnostic:
        lines += [observed + " on this diagnostic design.",
                  "Population verdict unavailable for diagnostic episodes."]
    else:
        ci = mean_interval(diff, np.random.default_rng(34001))
        verdict = "no evidence of a difference"
        if ci[0] > 0:
            verdict = "A better"
        elif ci[1] < 0:
            verdict = "B better"
        lines += [f"{observed}, 95% bootstrap interval {interval_text(ci)}.",
                  verdict, "The bootstrap resamples whole paired seeds."]
    paired = [{(r["task"], r["seed"]): r for r in p["episodes"]}
              for p in (ra, rb)]
    successes = [[], []]
    for i, task in enumerate(tasks):
        flags = [[bool(data[task, s]["success"]) for s in seeds]
                 for data in paired]
        for acc, task_flags in zip(successes, flags, strict=True):
            acc.extend(task_flags)
        lines.append(f"{task}: " + paired_success(*flags))
        exclusive = [[s for s, x, y in zip(seeds, *flags, strict=True)
                      if x == winner and x != y] for winner in (True, False)]
        for name, group in zip(("A", "B"), exclusive, strict=True):
            lines.append(f"  {name} alone succeeded: "
                         + (compact(group) if group else "none"))
        different = [s for s, x, y in zip(seeds, a[i], b[i], strict=True)
                     if x != y]
        lines.append("  Scores differed: "
                     + (compact(different) if different else "none"))
    if len(tasks) > 1:
        lines.append("All task/seed pairs: " + paired_success(*successes))
        lines.append("The pooled test treats task/seed pairs as independent. "
                     "Tasks can share seed conditions.")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", help="Run folder or id for policy A")
    parser.add_argument("b", help="Run folder or id for policy B")
    args = parser.parse_args()
    try:
        print(compare(run_folder(args.a), run_folder(args.b)))
    except (ValueError, OSError, KeyError) as exc:
        sys.exit(f"Comparison: {exc}")
