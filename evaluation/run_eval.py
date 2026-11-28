"""Record an organisers' practice run and index its original episode rows."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from urllib.parse import urlparse

from common import (OUT, PUBLIC, SETS, index_episodes, load_json, lock,
                    pack_path, register_holdout, save_json)


def command(*args, cwd=None):
    return subprocess.check_output(args, text=True, cwd=cwd).strip()


def utc_now():
    return datetime.now(timezone.utc)


def engine_image(url, supplied):
    endpoint = urlparse(url)
    if endpoint.hostname in {"localhost", "127.0.0.1", "::1"}:
        port = endpoint.port or (443 if endpoint.scheme == "https" else 80)
        fmt = "{{.Id}} {{.Image}} {{json .NetworkSettings.Ports}}"
        ids = command("docker", "ps", "-q").split()
        lines = command("docker", "inspect", "-f", fmt, *ids) if ids else ""
        for line in lines.splitlines():
            container, image, ports = line.split(" ", 2)
            for bindings in json.loads(ports).values():
                if any(b["HostPort"] == str(port) for b in bindings or []):
                    if supplied and supplied != image:
                        raise ValueError("Engine image differs from Docker.")
                    return image, container
    if supplied:
        return supplied, None
    raise ValueError("Cannot identify engine image. Supply --engine-image-id.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-set", required=True,
                        choices=["screening", "full", "holdout", "hunt"])
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--repo", type=Path)
    modes.add_argument("--policy-url")
    parser.add_argument("--source-repo", type=Path,
                        help="Source checkout declared by the server operator")
    parser.add_argument("--weights-dir", type=Path)
    parser.add_argument("--hf-revision", help="Server weights revision")
    parser.add_argument("--name", required=True)
    parser.add_argument("--pose-source", required=True,
                        help="true, noisy:<millimetres>, camera or none")
    parser.add_argument("--tasks", nargs="+", help="Space- or comma-separated")
    parser.add_argument("--proxy-pack", type=Path, help="Staged team task pack")
    parser.add_argument("--engine", default="http://127.0.0.1:8090")
    parser.add_argument("--engine-image-id", help="For a remote engine")
    parser.add_argument("--gpus", help="Policy image GPU selection, e.g. none")
    parser.add_argument("--i-mean-holdout", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="Practice the last commit of a dirty repo")
    parser.add_argument("--max-steps", type=int,
                        help="Screening diagnostic only, excludes estimates")
    args = parser.parse_args(argv)
    if args.seed_set == "holdout" and not args.i_mean_holdout:
        parser.error("holdout requires --i-mean-holdout")
    if args.repo and not args.weights_dir:
        parser.error("--repo requires --weights-dir")
    if args.repo and (args.source_repo or args.hf_revision):
        parser.error("--source-repo and --hf-revision describe a live server")
    if args.policy_url and (args.gpus or args.allow_dirty):
        parser.error("--gpus and --allow-dirty require --repo")
    if args.max_steps is not None and (
            args.seed_set != "screening" or not 1 <= args.max_steps <= 1200):
        parser.error("--max-steps requires screening and 1 to 1200 steps")
    if not re.fullmatch(r"(camera|none|true|noisy:(\d+(\.\d+)?|\.\d+))",
                        args.pose_source):
        parser.error("invalid --pose-source")
    allowed = PUBLIC
    args.proxy_specs = None
    if args.proxy_pack:
        from proxy import pack_info
        args.proxy_pack = args.proxy_pack.expanduser().resolve(strict=True)
        args.proxy_specs = pack_info(args.proxy_pack)
        allowed = tuple(sorted(args.proxy_specs))
        if args.seed_set == "hunt":
            parser.error("the hunt design covers the public tasks only")
    tasks = [s for v in args.tasks or allowed for s in v.split(",") if s]
    if not tasks or len(set(tasks)) != len(tasks) or set(tasks) - set(allowed):
        parser.error("select distinct tasks from " + ", ".join(allowed))
    args.tasks = tasks
    return args


def seed_selection(name, published, release):
    if name != "hunt":
        series = SETS[name]
        return list(series), f"{series.start}-{series.stop - 1}"
    from hunt import DEST
    from seed_table import release_hash
    data = load_json(DEST)
    if (published != data["pack_source"]
            or release_hash(release) != data["release_sha256"]):
        raise ValueError("Rebuild the hunt design for this pack.")
    seeds = data["seeds"]
    if (not seeds or len(seeds) != len(set(seeds))
            or any(type(s) is not int or s not in SETS["hunt_pool"]
                   for s in seeds)):
        raise ValueError("Invalid hunt seed selection.")
    return seeds, ",".join(map(str, seeds))


def run(args):
    pack = pack_path()
    python = pack / "runner/.venv/bin/python"
    if not python.is_file():
        raise ValueError(f"Missing pack runner environment at {python}")
    policy_repo = args.repo or args.source_repo
    repo = policy_repo and policy_repo.expanduser().resolve(strict=True)
    weights = args.weights_dir
    if weights:
        weights = weights.expanduser().resolve(strict=True)
    commit = command("git", "rev-parse", "HEAD", cwd=repo) if repo else None
    dirty = None
    if repo:
        dirty = bool(command("git", "status", "--porcelain", cwd=repo))
    image, container = engine_image(args.engine, args.engine_image_id)
    if container and args.proxy_pack:
        mounts = json.loads(command("docker", "inspect", "-f",
                                    "{{json .Mounts}}", container))
        if not any(m["Destination"] == "/packs" and
                   Path(m["Source"]) == args.proxy_pack for m in mounts):
            raise ValueError("Engine /packs mount differs from --proxy-pack.")
    start = utc_now()
    tags = []
    if args.proxy_pack:
        from proxy import LABEL
        tags.append(LABEL)
    if args.pose_source not in {"camera", "none"}:
        tags.append("not a real score")
    if args.seed_set == "hunt":
        tags.append("chosen hunt sample, not a score estimate")
    if args.max_steps:
        tags.append("step-capped diagnostic")
    label = " / ".join(tags) or "public practice"
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", args.name).strip(".-")[:75]
    run_id = start.strftime("%Y%m%dT%H%M%S.%fZ_") + (slug or "run")
    for tag in tags:
        run_id += f" [{tag}]"
    folder = OUT / "runs" / run_id
    published = (pack / "PUBLISHED_FROM").read_text().strip()
    release = load_json(pack / "runtime/release.json")
    series, seed_arg = seed_selection(args.seed_set, published, release)
    journal = folder / "journals"
    cmd = [str(python), "-m"]
    if args.repo:
        cmd += ["practice", "run", "--repo", str(repo), "--weights-dir",
                str(weights), "--release", str(pack / "runtime/release.json")]
        if args.gpus:
            cmd += ["--gpus", args.gpus]
        if args.allow_dirty:
            cmd.append("--allow-dirty")
    else:
        cmd += ["rc_runner.practice", "--policy", args.policy_url]
    cmd += ["--engine", args.engine, "--tasks", ",".join(args.tasks),
            "--seeds", seed_arg, "--judged", "--journal-dir", str(journal)]
    if args.max_steps:
        cmd += ["--max-steps", str(args.max_steps)]
    meta = {
        "run_id": run_id, "name": args.name, "label": label,
        "seed_set": args.seed_set, "seeds": list(series), "tasks": args.tasks,
        "pose_source": args.pose_source, "max_steps": args.max_steps,
        "policy_mode": "repo" if args.repo else "server",
        "policy_url": args.policy_url,
        "policy_repo": str(repo) if repo else None,
        "git_commit": commit, "git_dirty": dirty,
        "source_provenance": ("judged export" if args.repo else
                              "operator-declared" if repo else "unavailable"),
        "weights_dir": str(weights) if weights else None,
        "hf_revision": args.hf_revision,
        "proxy_pack": str(args.proxy_pack) if args.proxy_pack else None,
        "proxy_tasks": args.proxy_specs,
        "pack": {"published_from": published, "release": release},
        "engine_url": args.engine, "engine_image_id": image,
        "engine_container_id": container, "machine": platform.node(),
        "platform": platform.platform(), "command": cmd,
        "start_time": start.isoformat(), "end_time": None, "status": "started",
    }
    folder.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        keys = [container or args.engine]
        if args.repo:
            keys.append(f"practice-policy-{commit[:8]}")
        for key in keys:
            token = hashlib.sha256(key.encode()).hexdigest()[:18]
            stack.enter_context(lock(OUT / f".run-{token}.lock", wait=False))
        journal.mkdir(parents=True)
        meta_path = folder / "meta.json"
        save_json(meta_path, meta)
        print(folder, flush=True)
        try:
            with (folder / "raw.json").open("wb") as raw, (
                    folder / "stderr.log").open("wb") as log:
                if args.seed_set == "holdout":
                    register_holdout(meta)
                result = subprocess.run(
                    cmd, cwd=pack if args.repo else pack / "runner",
                    env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                    stdout=raw, stderr=log, check=False)
            meta["returncode"] = result.returncode
            if result.returncode and not (folder / "raw.json").stat().st_size:
                raise ValueError(f"Practice exited {result.returncode}. "
                                 f"See {folder / 'stderr.log'}")
            payload = load_json(folder / "raw.json")
            rows = payload["episodes"]
            index_episodes(meta, rows)
            expected = {(t, s) for t in args.tasks for s in series}
            keys = [(r["task"], r["seed"]) for r in rows]
            if set(keys) != expected or len(keys) != len(expected):
                raise ValueError("Episode coverage differs from the request.")
            if args.repo and payload.get("provenance"):
                meta["git_commit"] = payload["provenance"]["git_sha"]
            if result.returncode or payload.get("total") is None:
                raise ValueError(payload.get("error") or "No runner score.")
            meta["status"] = "complete"
        except BaseException as exc:
            meta.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            meta["end_time"] = utc_now().isoformat()
            save_json(meta_path, meta)
    print(f"{len(rows)} episodes archived ({label})")
    return folder


if __name__ == "__main__":
    try:
        run(parse_args())
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        sys.exit(f"Recorder: {error}")
