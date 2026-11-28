"""Write a local Markdown report for a recorded practice run."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import statistics
import sys

import numpy as np

from analysis_stats import draw_range, interval_text, mean_interval
from analysis_stats import score_matrix, wilson
from common import OUT, PUBLIC, atomic_path, load_json


def percent(value):
    return f"{100 * value:.1f}%"


def compact(seeds):
    seeds = sorted(seeds)
    spans = []
    start = last = seeds[0]
    for seed in seeds[1:]:
        if seed != last + 1:
            spans.append(str(start) if start == last else f"{start}–{last}")
            start = seed
        last = seed
    spans.append(str(start) if start == last else f"{start}–{last}")
    return ", ".join(spans)


def group_rows(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["task"]].append(row)
    return grouped


def budget_seconds(journal):
    # The final journal row includes elapsed policy time at a budget cutoff.
    with journal.open("rb") as handle:
        size = handle.seek(0, 2)
        block = 4096
        while True:
            handle.seek(max(size - block, 0))
            lines = handle.read().splitlines()
            if len(lines) >= 2 or block >= size:
                break
            block *= 2
    if lines:
        end = json.loads(lines[-1])
        if end["type"] == "episode_end":
            return end.get("policy_seconds")
    return None


def clamp_steps(journal):
    """Count the union of applied clamped steps in a judged journal."""
    affected = set()
    pending = set()
    held = set()
    with journal.open() as handle:
        for line in handle:
            record = json.loads(line)
            kind = record["type"]
            if kind == "policy_request":
                pending.clear()
                held.clear()
            elif kind == "clamped_action":
                original, clamped = record["original"], record["clamped"]
                before = original.get("actions", [original])
                after = clamped.get("actions", [clamped])
                for i, (a, b) in enumerate(zip(before, after, strict=True)):
                    changed = a["gripper"] != b["gripper"] or any(
                        abs(x - y) > 1e-12
                        for x, y in zip(a["values"], b["values"], strict=True))
                    if changed:
                        pending.add(record["step"] + i)
            elif kind == "held_action":
                held.add(record["step"])
            elif kind == "engine_response":
                step = record["step"]
                info = record["response"]["info"]
                scaled = any((info.get("speed_scaled") or {}).values())
                if info["applied"] and (scaled or
                                        (step in pending and step not in held)):
                    affected.add(step)
    return len(affected)


def timing(folder, payload):
    rows = payload["episodes"]
    budget = payload["act_budget_s"]
    exhausted = sum(r["end_reason"] == "act_budget_exceeded" for r in rows)
    lines = ["## Policy time and actions", "",
             f"{exhausted}/{len(rows)} repetitions exhausted the "
             f"{budget:g} s cumulative `/act` budget."]
    stderr = (folder / "stderr.log").read_text(errors="replace")
    match = re.search(r"/act calls\s+(\d+) calls, p50 ([\d.]+) ms, "
                      r"p95 ([\d.]+) ms", stderr)
    if match:
        calls, p50, p95 = match.groups()
        lines += ["", f"Across {calls} calls, p50 was {p50} ms and p95 "
                  f"was {p95} ms (runner summary, warmup excluded)."]
    elif all(not r["act"]["calls"] for r in rows):
        lines += ["", "No delivered calls during the repetitions."]
    lines += ["", "| Task | Seed | Calls | p50 ms | p95 ms | "
              "Delivered call sum (s) | Budget time (s) |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    counts = Counter()
    unique_steps = 0
    for ordinal, row in enumerate(rows, 1):
        act = row["act"]
        journal = folder / "journals" / f"episode-{ordinal}.jsonl"
        consumed = budget_seconds(journal) if journal.is_file() else None
        if row["clamps"] and unique_steps is not None:
            if journal.is_file():
                unique_steps += clamp_steps(journal)
            else:
                unique_steps = None
        for limit, joints in row["clamps"].items():
            counts.update({(limit, joint): n for joint, n in joints.items()})
        spent = "—" if consumed is None else f"{consumed:.3f}"
        p50, p95 = (act[k] if act[k] is not None else "—" for k in
                    ("p50_ms", "p95_ms"))
        lines.append(f"| {row['task']} | {row['seed']} | {act['calls']} | "
                     f"{p50} | {p95} | {act['total_s']:.3f} | {spent} |")
    held = sum(sum(r["held"].values()) for r in rows)
    clamped = sum(bool(r["clamps"]) for r in rows)
    n = "unavailable" if unique_steps is None else str(unique_steps)
    lines += ["", f"Clamped applied steps: {n} across {clamped} repetitions. "
              f"Held steps: {held}. Joint/limit clamp events: "
              f"{sum(counts.values())}."]
    if counts:
        lines.append("")
    for (limit, joint), count in sorted(counts.items()):
        lines.append(f"- {limit}, {joint}: {count}")
    return lines


def failures(rows):
    groups = defaultdict(list)
    for r in rows:
        if not r["success"]:
            groups[r["task"], r["end_reason"] or "unset",
                   r["failure_code"] or "unset",
                   r["quality_limit"] or "unset"].append(r["seed"])
    lines = ["## Unsuccessful episodes", ""]
    if not groups:
        return lines + ["Every episode succeeded."]
    lines += ["| Task | End reason | Failure code | Quality limit | n |"
              " Seeds |",
              "|---|---|---|---|---:|---|"]
    for key, seeds in sorted(groups.items()):
        fields = " | ".join(key)
        lines.append(f"| {fields} | {len(seeds)} | {compact(seeds)} |")
    return lines


def outcome_table(meta, payload, scores, rng, estimates):
    groups = group_rows(payload["episodes"])
    lines = ["## Task outcomes", "",
             "| Task | n | Success | Mean points | Median precision "
             "(all / successes) | Most common quality limit |",
             "|---|---:|---|---|---|---|"]
    notes = []
    for task, values in zip(meta["tasks"], scores, strict=True):
        rows = groups[task]
        n = len(rows)
        k = sum(r["success"] for r in rows)
        success = f"{k}/{n} ({percent(k/n)})"
        mean = f"{np.mean(values):.2f}"
        if estimates:
            ci = wilson(k, n)
            success += " " + interval_text(ci, percent=True) + "%"
            score_ci = mean_interval(values, rng)
            mean += " " + interval_text(score_ci)
            if n < 40:
                width = 100 * (ci[1] - ci[0])
                spread = float(np.std(values, ddof=1)) if n > 1 else 0
                plan = (f"About {max(2, math.ceil((1.96 * spread / 10)**2))} "
                        "episodes for ±10 mean points at the observed SD."
                        if spread else "A flat sample gives no score-variance "
                        "estimate for sample-size planning.")
                notes.append(f"- {task}: success interval width {width:.1f} "
                             f"percentage points. Mean-score interval width "
                             f"{score_ci[1] - score_ci[0]:.2f} points. {plan}")
        all_q = [r["quality"] for r in rows if r["quality"] is not None]
        success_q = [r["quality"] for r in rows if r["success"]
                     and r["quality"] is not None]
        q = " / ".join(percent(statistics.median(v)) if v else "—"
                       for v in (all_q, success_q))
        limits = Counter(r["quality_limit"] or "unset" for r in rows)
        common = ", ".join(sorted(v for v, c in limits.items()
                                  if c == max(limits.values())))
        lines.append(f"| {task} | {n} | {success} | {mean} | {q} "
                     f"| {common} ({max(limits.values())}/{n}) |")
    if estimates:
        lines += ["", "Brackets give 95% Wilson intervals for success and "
                  "95% percentile bootstrap intervals for mean points."]
    if notes:
        lines += ["", *notes, "", "At the worst-case 50% success rate, 93 "
                  "episodes per task give a 95% Wilson interval with "
                  "half-width at most 10 percentage points."]
    return lines


def conditions(meta, rows):
    import pyarrow.parquet as pq
    from seed_table import TABLE, release_hash
    lines = ["## Success by public seed condition", ""]
    if not TABLE.exists():
        return lines + ["Run `seed_table.py` to generate the public draws."]
    table_meta = pq.read_schema(TABLE).metadata
    pack = meta["pack"]
    if (table_meta[b"published_from"].decode() != pack["published_from"]
            or table_meta[b"release_sha256"].decode()
            != release_hash(pack["release"])):
        return lines + ["The seed table belongs to another pack version."]
    columns = ["task", "seed", "room", "offset_bucket", "yaw_bucket",
               "parts", "clutter_count"]
    data = pq.read_table(TABLE, columns=columns, filters=[
        ("task", "in", meta["tasks"]), ("seed", "in", meta["seeds"])])
    by_key = {(r["task"], r["seed"]): r for r in data.to_pylist()}
    groups = defaultdict(list)
    for row in rows:
        task = row["task"]
        draw = by_key[task, row["seed"]]
        labels = [(k, str(draw[k])) for k in
                  ("room", "offset_bucket", "yaw_bucket", "clutter_count")]
        labels += [("start " + p["name"], p["state"])
                   for p in draw["parts"] if not p["clutter"]]
        for factor, level in labels:
            groups[task, factor, level].append(row["success"])
    lines += ["Near means a radial fixture offset of at most 25 mm. Small "
              "means an absolute yaw change of at most 7.5 degrees. Each "
              "part uses its drawn pre-settle state.", "",
              "| Task | Condition | Level | Success | Sample |",
              "|---|---|---|---|---|"]
    for (task, factor, level), group in sorted(groups.items()):
        n, k = len(group), sum(group)
        note = "too small to read" if n < 10 else ""
        lines.append(f"| {task} | {factor} | {level} | {k}/{n} "
                     f"({percent(k/n)}) | {note} |")
    return lines


def report(folder):
    meta = load_json(folder / "meta.json")
    dest = folder / "report.md"
    if meta["status"] == "started":
        raise ValueError("The recorder is still active.")
    lines = [f"# {meta['name']} — {meta['label']}", "",
             f"Seed set `{meta['seed_set']}` · pose source "
             f"`{meta['pose_source']}` · policy mode `{meta['policy_mode']}`."]
    if meta["status"] != "complete":
        lines += ["", "No score. " + meta.get("error", "Incomplete run.")]
    else:
        payload = load_json(folder / "raw.json")
        scores = score_matrix(payload, meta)
        rng = np.random.default_rng(24001)
        estimates = not meta["max_steps"] and meta["seed_set"] != "hunt"
        if estimates:
            qualifier = (" (not a real score)" if meta["pose_source"]
                         not in {"camera", "none"} else "")
            average = scores.mean(axis=0)
            ci = interval_text(mean_interval(average, rng))
            draws = interval_text(draw_range(scores, rng))
            scope = ("Public-task mean" if set(meta["tasks"]) == set(PUBLIC)
                     else "Selected public-task mean")
            points = payload["total"]
            if meta.get("proxy_pack"):
                scope = "Team proxy mean"
            lines += ["", f"**{scope}: {points:.2f} points{qualifier}** "
                      f"(95% bootstrap interval {ci}).",
                      "", f"Four repetitions per task gave a middle 90% "
                      f"range of **{draws} points{qualifier}** in simulated "
                      "practice draws."]
            if meta.get("proxy_pack"):
                lines += ["", "These are team-authored tasks. Their mean can "
                          "stand in for the unknown hidden-task term."]
            else:
                lines += ["", "These estimates cover the selected public tasks "
                          "only. The organisers keep the judged randomisation "
                          "profile private. Hidden tasks carry 75% and have no "
                          "observations here."]
            if meta["seed_set"] == "screening" and not meta.get("proxy_pack"):
                lines += ["", "Development screening. The team quotes the "
                          "80-seed full set for a policy."]
            if np.all(np.ptp(scores, axis=1) == 0):
                lines += ["", "Each task had identical observed scores. The "
                          "bootstrap cannot represent an outcome absent from "
                          "the sample. See the success intervals below."]
            lines += ["", "The bootstrap resamples matched seeds across "
                      "tasks. The draw samples four observed episodes per "
                      "task independently with replacement. Both use 20,000 "
                      "resamples and give equal weight to each task."]
        else:
            lines += ["", "**Diagnostic run.** The table describes the "
                      "recorded episodes. Score estimates are unavailable."]
        rows = payload["episodes"]
        lines += ["", *outcome_table(meta, payload, scores, rng, estimates)]
        if not meta.get("proxy_pack"):
            lines += ["", *conditions(meta, rows)]
        lines += ["", *failures(rows), "", *timing(folder, payload)]
    with atomic_path(dest) as tmp:
        tmp.write_text("\n".join(lines) + "\n")
    return dest


def run_folder(value):
    path = Path(value).expanduser()
    return path if path.is_dir() else OUT / "runs" / value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="Run folder or run id")
    try:
        print(report(run_folder(parser.parse_args().run)))
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"Report: {exc}")
