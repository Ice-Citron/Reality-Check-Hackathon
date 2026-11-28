"""Start an engine on team-authored tasks or combine public and proxy runs."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from common import OUT, PUBLIC, atomic_path, load_json, pack_path


LABEL = "proxy tasks, not the hidden tasks"


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=Path(__file__).resolve().parents[1])


def stage_tasks(selected):
    """Export the public-schema team task files at one immutable Git commit."""
    commit = git("rev-parse", "data/synth").decode().strip()
    paths = git("ls-tree", "-r", "--name-only", commit, "--", "synth/tasks")
    files = {}
    for path in paths.decode().splitlines():
        if Path(path).suffix != ".json":
            continue
        body = git("show", f"{commit}:{path}")
        spec = json.loads(body)
        task = spec["task_id"]
        if task in PUBLIC or spec.get("visibility") != "public":
            continue
        if task in files:
            raise ValueError(f"Duplicate team task {task}")
        files[task] = (Path(path).name, body)
    tasks = sorted(selected or files)
    if not tasks or len(set(tasks)) != len(tasks) or set(tasks) - files.keys():
        raise ValueError(f"Choose from the team tasks: {', '.join(files)}")
    folder = OUT / "proxy_packs" / commit
    folder.mkdir(parents=True, exist_ok=True)
    for name, body in files.values():
        with atomic_path(folder / name) as stage:
            stage.write_bytes(body)
    return tasks, folder


def pack_info(folder):
    tasks = {}
    for path in sorted(folder.glob("*.json")):
        body = path.read_bytes()
        spec = json.loads(body)
        task = spec["task_id"]
        if spec.get("visibility") != "public" or task in PUBLIC:
            raise ValueError(f"Expected an extra team public task: {task}")
        tasks[task] = hashlib.sha256(body).hexdigest()
    if not tasks:
        raise ValueError(f"No proxy task specs in {folder}")
    return tasks


def start(args):
    tasks, folder = stage_tasks(args.tasks)
    name = f"rc-eval-proxy-{args.port}"
    cmd = ["docker", "run", "--pull", "never", "--rm", "-d", "--name", name,
           "-p", f"127.0.0.1:{args.port}:8090", "--gpus", "all", "-e",
           "MUJOCO_GL=egl", "-e", "NVIDIA_DRIVER_CAPABILITIES=all",
           "--mount", f"type=bind,src={folder},dst=/packs,ro", args.image,
           "--task-packs", "/packs", "--tasks", ",".join(tasks)]
    subprocess.run(cmd, check=True)
    print(f"{LABEL}\n--engine http://127.0.0.1:{args.port} "
          f"--proxy-pack {folder} --tasks {','.join(tasks)}")


def policy_key(meta, raw):
    prov = raw.get("provenance", {})
    code = prov.get("tree_sha256")
    if not code and meta["git_commit"] and meta.get("policy_repo"):
        code = (meta["policy_repo"], meta["git_commit"])
    weights = prov.get("hf_sha") or meta["hf_revision"] or meta["weights_dir"]
    if not code or not weights:
        raise ValueError("Declare policy source and weights for both runs.")
    return meta["policy_mode"], code, weights, meta["pose_source"]


def combined(public_folder, proxy_folders):
    import numpy as np
    from analysis_stats import interval_text, mean_interval, score_matrix
    meta = load_json(public_folder / "meta.json")
    raw = load_json(public_folder / "raw.json")
    if (meta["status"] != "complete" or set(meta["tasks"]) != set(PUBLIC)
            or meta["seed_set"] == "hunt" or meta["max_steps"]):
        raise ValueError("A complete uncapped random run on both publics "
                         "is required.")
    pack = pack_path()
    recorded = meta["pack"]
    published = (pack / "PUBLISHED_FROM").read_text().strip()
    if (recorded["published_from"] != published
            or recorded["release"] != load_json(pack / "runtime/release.json")):
        raise ValueError("Set RC_PACK to the pack used for these runs.")
    cmd = [str(pack / "runner/.venv/bin/python"), "-B", "-c",
           "from rc_runner.scoring import PUBLIC_WEIGHT,HIDDEN_WEIGHT; "
           "print(PUBLIC_WEIGHT,HIDDEN_WEIGHT)"]
    weights = subprocess.check_output(cmd, cwd=pack / "runner", text=True)
    wp, wh = map(float, weights.split())
    public_fraction = 2 * wp / (2 * wp + 4 * wh)
    seeds = sorted(meta["seeds"])
    public_scores = score_matrix(raw, {**meta, "seeds": seeds}).mean(axis=0)
    identity = policy_key(meta, raw)
    tasks, arrays, labels = set(), [], []
    for folder in proxy_folders:
        m, r = load_json(folder / "meta.json"), load_json(folder / "raw.json")
        if (not m.get("proxy_pack") or m["status"] != "complete"
                or m["max_steps"] or m["seed_set"] != meta["seed_set"]
                or set(m["seeds"]) != set(seeds) or m["pack"] != recorded
                or policy_key(m, r) != identity):
            raise ValueError("Proxy and public runs must share a policy, pose "
                             "source, weights, pack and uncapped seed set.")
        if tasks.intersection(m["tasks"]):
            raise ValueError("A proxy task appears in multiple input runs.")
        tasks.update(m["tasks"])
        arrays.extend(score_matrix(r, {**m, "seeds": seeds}))
        labels.append(m["run_id"])
    proxy_scores = np.mean(arrays, axis=0)
    mixture = (public_fraction * public_scores
               + (1 - public_fraction) * proxy_scores)
    ci = mean_interval(mixture, np.random.default_rng(64001))
    warning = (" · not a real score" if meta["pose_source"] not in
               {"camera", "none"} else "")
    count = len(tasks)
    subject = ("One team task stands" if count == 1
               else f"{count} team tasks stand")
    output = [f"# Combined estimate — {LABEL}{warning}", "",
              f"**{mixture.mean():.2f} points** with a conditional 95% "
              f"bootstrap interval of {interval_text(ci)}{warning}.", "",
              f"Public mean {public_scores.mean():.2f} at "
              f"{public_fraction:.0%} weight. Proxy mean "
              f"{proxy_scores.mean():.2f} at {1 - public_fraction:.0%} weight.",
              "", f"{subject} in for four contest tasks. "
              "The interval resamples shared seeds across tasks. It excludes "
              "uncertainty from task choice and the private variation profile.",
              "", "Source runs (same recorded policy and weights identifier):",
              "", "- " + meta["run_id"], *["- " + s for s in labels], "",
              "Proxy task coverage: " + ", ".join(sorted(tasks)) + "."]
    dest = proxy_folders[0] / "combined.md"
    with atomic_path(dest) as stage:
        stage.write_text("\n".join(output) + "\n")
    return dest


if __name__ == "__main__":
    from report import run_folder
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    engine = commands.add_parser("start")
    engine.add_argument("--tasks", nargs="+", help="Extra team task ids")
    engine.add_argument("--port", type=int, default=18092)
    engine.add_argument("--image", default="rc-engine:dev")
    combo = commands.add_parser("combine")
    combo.add_argument("public_run")
    combo.add_argument("proxy_runs", nargs="+")
    args = parser.parse_args()
    try:
        if args.action == "start":
            start(args)
        else:
            print(combined(run_folder(args.public_run),
                           [run_folder(v) for v in args.proxy_runs]))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"Proxy: {exc}")
