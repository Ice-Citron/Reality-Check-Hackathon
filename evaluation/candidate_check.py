"""Check a committed policy, screen it and compare it to prior public runs."""

import argparse
from contextlib import contextmanager
from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
import sys

from analysis_stats import score_matrix
from common import OUT, PUBLIC, SETS, atomic_path, load_json, pack_path
from common import save_json
from compare import compare
from report import report
import run_eval


# Run in the pack environment so the export, checker and release agree with
# the practice CLI. Its temporary tree can safely be inspected or stripped.
PACK_CHECK = """
import json
from pathlib import Path
import sys
import tempfile

from practice.provenance import export_commit, resolve_git
from rc_checks import check_repo, load_release

repo, manifest = map(Path, sys.argv[1:])
git = resolve_git(repo)
with tempfile.TemporaryDirectory() as tmp:
    tree = export_commit(repo, git.sha, Path(tmp))
    result = check_repo(tree, release=load_release(manifest))
print(json.dumps(dict(result.to_dict(), git_commit=git.sha, dirty=git.dirty,
                      repo=str(repo))))
"""


def repo_check(pack, repo):
    output = subprocess.run(
        [pack / "runner/.venv/bin/python", "-B", "-c", PACK_CHECK, repo,
         pack / "runtime/release.json"], cwd=pack, text=True,
        capture_output=True, check=False)
    if output.returncode:
        raise ValueError(f"Organisers' repo checker failed: {output.stderr}")
    return json.loads(output.stdout)


@contextmanager
def public_engine(url):
    if url:
        yield url
        return
    container = run_eval.command(
        "docker", "run", "--pull", "never", "-d", "--rm",
        "-p", "127.0.0.1::8090", "--gpus", "all", "-e", "MUJOCO_GL=egl",
        "-e", "NVIDIA_DRIVER_CAPABILITIES=all", "rc-engine:dev")
    try:
        binding = run_eval.command("docker", "port", container, "8090/tcp")
        yield "http://" + binding
    finally:
        subprocess.run(["docker", "stop", container], check=True,
                       stdout=subprocess.DEVNULL)


def baseline_rank(path, pack, scorer, cutoff):
    old = load_json(path)
    if (old["status"] != "complete" or old["seed_set"] != "screening"
            or old.get("proxy_pack") or "--judged" not in old["command"]
            or old["pose_source"] not in {"camera", "none"}
            or old["max_steps"] is not None
            or sorted(old["seeds"]) != list(SETS["screening"])
            or sorted(old["tasks"]) != sorted(PUBLIC) or old["pack"] != pack):
        return None
    end = datetime.fromisoformat(old["end_time"])
    if end > cutoff:
        return None
    previous = load_json(path.parent / "raw.json")
    if previous["scorer"] != scorer:
        return None
    score_matrix(previous, old)
    total = previous["total"]
    if total is None or not math.isfinite(total):
        return None
    return total, end, path.parent


def best_previous(folder):
    candidate = load_json(folder / "meta.json")
    scorer = load_json(folder / "raw.json")["scorer"]
    cutoff = datetime.fromisoformat(candidate["start_time"])
    best = None
    for path in folder.parent.glob("*/meta.json"):
        if path.parent == folder:
            continue
        try:
            rank = baseline_rank(path, candidate["pack"], scorer, cutoff)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            print(f"Excluded {path.parent.name}: {exc}", file=sys.stderr)
            continue
        if rank and (best is None or rank > best):
            best = rank
    return best[2] if best else None


def write_comparison(folder):
    baseline = best_previous(folder)
    if baseline:
        previous = load_json(baseline / "meta.json")
        before = load_json(baseline / "raw.json")["total"]
        comparison = (f"Baseline selection used the highest previous public "
                      f"screening total ({before:.2f} points, "
                      f"{previous['policy_mode']} mode).\n"
                      + compare(folder, baseline))
        candidate_image = load_json(folder / "meta.json")["engine_image_id"]
        if previous["engine_image_id"] != candidate_image:
            comparison += "\nThe two runs used different engine image IDs."
    else:
        comparison = "No comparable previous public screening run."
    path = folder / "comparison.md"
    with atomic_path(path) as stage:
        stage.write_text("# Candidate comparison\n\n" +
                         "\n\n".join(comparison.splitlines()) + "\n")
    print(comparison)
    print(f"Comparison: {path}")
    return baseline, path


def check_candidate(args):
    pack = pack_path()
    repo = args.repo.expanduser().resolve(strict=True)
    weights = args.weights_dir.expanduser().resolve(strict=True)
    if not weights.is_dir():
        raise ValueError(f"Weights folder required: {weights}")
    receipt_dir = (OUT / "candidate_checks"
                   / run_eval.utc_now().strftime("%Y%m%dT%H%M%S.%fZ"))
    receipt_dir.mkdir(parents=True)
    receipt = repo_check(pack, repo)
    receipt_path = receipt_dir / "repo-check.json"
    save_json(receipt_path, receipt)
    print(f"Repository check: {receipt_path}", flush=True)
    if not receipt["ok"]:
        rejects = [f["message"] for f in receipt["findings"]
                   if f["severity"] == "reject"]
        raise ValueError("Repository rejected. " + "\n".join(rejects))
    if receipt["dirty"] and not args.allow_dirty:
        raise ValueError("Working tree is dirty. Commit changes or use "
                         "--allow-dirty to screen the last commit.")
    argv = ["--seed-set", "screening", "--repo", str(repo), "--weights-dir",
            str(weights), "--pose-source", args.pose_source,
            "--name", args.name or repo.name]
    if args.gpus:
        argv.extend(["--gpus", args.gpus])
    if args.allow_dirty:
        argv.append("--allow-dirty")
    with public_engine(args.engine) as url:
        folder = run_eval.run(run_eval.parse_args([*argv, "--engine", url]))
    metadata = load_json(folder / "meta.json")
    observed = metadata["git_commit"]
    if observed != receipt["git_commit"]:
        raise ValueError(f"Policy HEAD changed during screening. "
                         f"Checked {receipt['git_commit']}, ran {observed}.")
    save_json(folder / "repo-check.json", receipt)
    report_file = report(folder)
    print(f"Report: {report_file}", flush=True)
    baseline, path = write_comparison(folder)
    save_json(receipt_dir / "result.json", {
        "run": str(folder), "report": str(report_file), "comparison": str(path),
        "baseline": str(baseline) if baseline else None})
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="candidate_check",
                                     description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--weights-dir", required=True, type=Path)
    parser.add_argument("--pose-source", required=True,
                        choices=("camera", "none"))
    parser.add_argument("--name", help="Run name (defaults to repo name)")
    parser.add_argument("--engine", help="Reuse this idle local engine URL")
    parser.add_argument("--gpus", help="Policy container GPU selection")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="Screen the committed HEAD of a dirty tree")
    try:
        check_candidate(parser.parse_args())
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"Candidate check: {exc}")
