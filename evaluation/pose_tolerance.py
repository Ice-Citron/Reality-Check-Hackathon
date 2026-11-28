"""Join existing skill noise sweeps to measured camera pose errors."""

import argparse
import csv
from pathlib import Path
import sys

from analysis_stats import interval_text, wilson
from common import OUT, atomic_path, load_json


def targets(spec):
    used = set()
    for scene in spec.get("variants") or [spec]:
        scene = {**spec, **scene}
        assets = {p["id"]: p["part"] for p in scene["parts"]}
        for goal in scene["goals"]:
            used.add(("part", assets[goal["part"]]))
            if goal.get("on"):
                used.add(("part", assets[goal["on"]]))
            if goal.get("seat"):
                used.add(("seat", goal["seat"]))
    return sorted(used)


def passed_level(skill, protocol):
    best = None
    for mm, deg in sorted(protocol["noise_levels_mm_deg"]):
        prefix = "true" if mm == 0 and deg == 0 else f"{mm:g}mm"
        k, n = (int(skill[f"{prefix}_{s}"]) for s in ("successes", "attempts"))
        if n and k / n >= protocol["gate_rate"]:
            best = mm, deg, k, n
    return best


def orientation(row):
    values = [float(row[k]) for k in ("axis_deg_p50", "hex_deg_p50",
                                      "yaw_deg_p50") if row.get(k)]
    return max(values, default=None)


def join(skill_file, error_file, task_dir):
    protocol = load_json(skill_file.with_name("protocol.json"))
    with skill_file.open() as handle:
        skills = list(csv.DictReader(handle))
    with error_file.open() as handle:
        metrics = {r["target"]: r for r in csv.DictReader(handle)
                   if r["split"] == "all" and r["group"] == "all"}
    lines = ["# Pose tolerance — offline diagnostics, not a real score", "",
             "Tolerance is the highest tested level with at least 80% "
             "observed skill success. No interpolation or extrapolation.",
             "", "The skills panel redraws translation and rotation per "
             "request. Camera errors come from the perception test table on "
             "original layouts. Persistent camera errors can affect skills "
             "differently from redrawn noise.", "",
             "For each target, the table gives median / p90 translation "
             "error in mm. Parts use body-centre error. Seats use target "
             "position error. Each row includes every goal variant.",
             "", "EXCEEDS means at least one target median exceeds the "
             "highest passing test level in translation or a measured "
             "orientation component. Beyond the last tested level, the "
             "skill's actual failure threshold is unknown.", "",
             "| Skill | Tested mm / deg | Success (95% Wilson) | "
             "Target position p50 / p90 mm | Angle p50 deg | Median flag |",
             "|---|---:|---|---|---|---|"]
    results = []
    flagged = 0
    for skill in skills:
        name = skill["skill"]
        level = passed_level(skill, protocol)
        spec = load_json(task_dir / f"{name}.json")
        positions, angles, over = [], [], []
        unknown = False
        mm, deg, k, n = level or (None, None, None, None)
        for kind, target in targets(spec):
            err = metrics.get(target, {})
            metric = "centre_mm" if kind == "part" else "position_mm"
            p50, p90 = [float(err[key]) if err.get(key) else None
                        for key in (metric + "_p50", metric + "_p90")]
            angle = orientation(err)
            hit = []
            if p50 is None:
                unknown = True
            if level and p50 is not None and p50 > mm:
                hit.append("translation")
            if level and angle is not None and angle > deg:
                hit.append("angle")
            if hit:
                over.append(target + " (" + ", ".join(hit) + ")")
            position = (f"{p50:.1f} / {p90:.1f}" if p50 is not None
                        and p90 is not None else "unmeasured")
            positions.append(f"{target} {position}")
            angles.append(f"{target} {angle:.1f}" if angle is not None
                          else f"{target} unmeasured")
            results.append({"skill": name, "target_type": kind,
                            "target": target,
                            "tested_mm": mm, "tested_deg": deg,
                            "successes": k, "attempts": n,
                            "position_p50_mm": p50, "position_p90_mm": p90,
                            "angle_component_p50_deg": angle,
                            "exceeds": ", ".join(hit)})
        flagged += bool(over)
        flag = "EXCEEDS " + ", ".join(over) if over else "within measured range"
        if not level:
            flag = "no tested level reached 80%"
        elif unknown:
            flag += ", incomplete measurements"
        condition = f"{mm:g} / {deg:g}" if level else "—"
        success = (f"{k}/{n} {interval_text(wilson(k, n), percent=True)}%"
                   if level else "—")
        lines.append(f"| {name} | {condition} | {success} | "
                     + "<br>".join(positions) + " | " + "<br>".join(angles)
                     + f" | {flag} |")
    lines[2:2] = [f"**{flagged}/{len(skills)} skills exceed a tested level "
                  "on at least one target median.**", ""]
    lines += ["", "The angle column takes the larger available median axis, "
              "hex-symmetry or yaw error for each target. Those components "
              "do not measure every possible body rotation.", "",
              f"Skill results: `{skill_file.resolve()}`",
              f"Expert revision: `{protocol['synth_commit']}`",
              f"Estimator results: `{error_file.resolve()}`",
              f"Task definitions: `{task_dir.resolve()}`"]
    return lines, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skills", type=Path, required=True)
    parser.add_argument("--errors", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    args = parser.parse_args()
    try:
        lines, rows = join(args.skills, args.errors, args.tasks)
        OUT.mkdir(parents=True, exist_ok=True)
        with atomic_path(OUT / "pose_tolerance.csv") as tmp:
            with tmp.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        dest = OUT / "pose_tolerance.md"
        with atomic_path(dest) as tmp:
            tmp.write_text("\n".join(lines) + "\n")
        print(dest, lines[2], sep="\n")
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"Pose tolerance: {exc}")
