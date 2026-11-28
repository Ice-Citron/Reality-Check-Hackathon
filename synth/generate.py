"""Record a skill under ~/hackathon/synth_out and resume complete seeds."""

import argparse
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from lerobot.datasets.aggregate import aggregate_datasets

from .record import Recorder, write_json
from .simulator import SKILLS, check_seed, environment, rollout


OUT = Path.home() / "hackathon" / "synth_out"
REPO = Path(__file__).resolve().parents[1]
SKILL = "m30_tray_lying"


def provenance():
    # Only the skill tree affects the expert revision.
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "synth"], cwd=REPO, text=True)
    if status:
        raise ValueError("Commit synth/ before recording its revision.")
    return subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", "synth"],
        cwd=REPO, text=True).strip()


def record_seed(env, work, seed, index, commit, mode="public-only"):
    dest = work / f"seed-{seed}"
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            stage = Path(tmp) / "trial"
            stage.mkdir()
            start = time.monotonic()
            skill = env.task_def.task_id
            recorder = Recorder(stage, index, commit, skill)
            trial = rollout(env, skill, seed, position_mm=0., rotation_deg=0.,
                            sink=recorder, mode=mode)
            recorder.finish(trial)
            trial["wall_seconds"] = time.monotonic() - start
            trial["episode_index"] = index
            trial["synth_commit"] = commit
            if not trial["kept"]:
                shutil.rmtree(stage / "dataset")
                shutil.rmtree(stage / "sidecar")
            write_json(stage / "trial.json", trial)
            stage.rename(dest)
    trial = json.loads((dest / "trial.json").read_text())
    if trial["episode_index"] != index or trial["synth_commit"] != commit:
        raise ValueError(f"Checkpoint configuration differs at {dest}")
    print(json.dumps(trial), flush=True)
    return dest, trial


def assemble(accepted, trials, target):
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        stage = Path(tmp) / "slice"
        aggregate_datasets(
            [f"local/seed-{t['seed']}" for _, t in accepted],
            f"local/{target.name}",
            roots=[p / "dataset" for p, _ in accepted], aggr_root=stage,
            concatenate_data=False, concatenate_videos=False)
        for i, (p, _) in enumerate(accepted):
            shutil.copytree(p / "sidecar", stage / "sidecars" / f"{i:04d}")
        write_json(stage / "trials.json", trials)
        stage.rename(target)


def generate(first, count, commit, skill=SKILL, mode="m4"):
    target = OUT / "slice" if skill == SKILL else OUT / "skills" / skill
    if mode == "m4":
        target = OUT / "m4" / skill / f"{first}-n{count}"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        trials = json.loads((target / "trials.json").read_text())
        kept = sum(t["kept"] for t in trials)
        if trials[0]["seed"] == first and kept == count:
            print(f"Slice already complete at {target}")
            return
        raise FileExistsError(f"A different slice exists at {target}")
    prefix = "m4-" if mode == "m4" else ""
    work = OUT / "checkpoints" / f"{prefix}{skill}-{first}-{commit[:12]}"
    work.mkdir(parents=True, exist_ok=True)
    accepted, trials = [], []
    env = environment(skill, render=True)
    try:
        seed = first
        while len(accepted) < count:
            p, trial = record_seed(env, work, seed, len(accepted), commit, mode)
            trials.append(trial)
            if trial["kept"]:
                accepted.append((p, trial))
            elif len(trials) >= 2 and trials[-2]["reasons"] == trial["reasons"]:
                reasons = trial["reasons"]
                raise RuntimeError(f"Two consecutive failures: {reasons}")
            seed += 1
    finally:
        env.close()
    assemble(accepted, trials, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skill", choices=SKILLS, default=SKILL)
    parser.add_argument("--first-seed", type=int, default=10000)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--mode", choices=("m4", "public-only"), default="m4")
    args = parser.parse_args()
    check_seed(args.first_seed)
    if args.count < 1:
        parser.error("count must be positive")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".generate.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        generate(args.first_seed, args.count, provenance(), args.skill,
                 args.mode)


if __name__ == "__main__":
    main()
