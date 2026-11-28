"""Run the official episode loop and encode engine frames as per-repetition MP4s."""

from __future__ import annotations

import argparse
import base64
import errno
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

TOOLS = Path("/opt/rehearsal")
POLICY_PYTHON = "/opt/venv/bin/python"
SCRATCH = Path("/scratch")
TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
ENGINE_URL = "http://127.0.0.1:8090"
POLICY_URL = "http://127.0.0.1:8080"


class EpisodeFrames:
    def __init__(self, directory: Path):
        self.directory = directory
        self.count = 0

    def append(self, frame: dict) -> None:
        jpeg = frame["observation"]["images"]["left"]
        (self.directory / f"{self.count:06d}.jpg").write_bytes(base64.b64decode(jpeg, validate=True))
        self.count += 1

    def encode(self, output: Path, fps: float) -> None:
        if not self.count:
            raise RuntimeError("MuJoCo returned no frames for the episode")
        subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-framerate", str(fps),
             "-i", str(self.directory / "%06d.jpg"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(output)],
            check=True,
        )


@contextmanager
def process(argv: list[str], *, cwd: Path, env: dict, log: Path, **kwargs):
    with log.open("a") as stream, subprocess.Popen(argv, cwd=cwd, env=env, stdout=stream,
                                                   stderr=subprocess.STDOUT, **kwargs) as proc:
        try:
            yield proc
        except BaseException:
            with log.open() as reader:
                reader.seek(max(0, log.stat().st_size - 10000))
                print(reader.read(), file=sys.stderr)
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()


def run(output: Path, seeds: list[int], metadata: dict) -> dict:
    sys.path.insert(0, str(TOOLS / "runner"))
    from rc_runner.engine_client import EngineClient
    from rc_runner.episode import EpisodeSettings, run_episode
    from rc_runner.launch import POLICY_ENV, SUBMISSION_UID_GID
    from rc_runner.policy_client import PolicyClient
    from rc_runner.practice import report, startup_and_warmup, wait_for_engine
    from rc_runner.scoring import aggregate, require_engine_scorer

    class RecordingEngine(EngineClient):
        frames: EpisodeFrames | None = None

        def reset(self, *args, **kwargs):
            response = super().reset(*args, **kwargs)
            if self.frames is not None:
                self.frames.append(response)
            return response

        def step(self, *args, **kwargs):
            response = super().step(*args, **kwargs)
            if self.frames is not None and response["info"].get("applied"):
                self.frames.append(response)
            return response

    try:
        with tempfile.TemporaryDirectory(prefix=".rehearsal-write-test-", dir="/weights"):
            pass
    except OSError as exc:
        if exc.errno != errno.EROFS:
            raise
    else:
        raise RuntimeError("The /weights mount must be read-only")
    if not Path("/weights/pi0/model.safetensors").is_file():
        raise RuntimeError("The pinned weights snapshot is missing from /weights")
    SCRATCH.mkdir(exist_ok=True)
    uid, gid = map(int, SUBMISSION_UID_GID.split(":"))
    policy_user = {}
    if os.geteuid() == 0:
        policy_user = {"user": uid, "group": gid, "extra_groups": []}
        os.chown(SCRATCH, uid, gid)
        for _, value in POLICY_ENV:
            path = Path(value)
            if path.is_relative_to(SCRATCH) and path != SCRATCH:
                path.mkdir(parents=True, exist_ok=True)
                os.chown(path, uid, gid)
    engine_env = {**os.environ, "MUJOCO_GL": "osmesa", "RC_SAFETY_STOP": "measure"}
    policy_env = {**os.environ, **dict(POLICY_ENV), "PYTHONUNBUFFERED": "1"}
    with ExitStack() as stack, ExitStack() as policy_stack:
        stack.enter_context(process([sys.executable, "-m", "rc_engine", "--tasks", ",".join(TASKS)],
                                    cwd=TOOLS / "engine", env=engine_env, log=output / "engine.log"))
        engine = RecordingEngine(ENGINE_URL)
        stack.callback(engine.close)
        wait_for_engine(engine, 120, ENGINE_URL)
        require_engine_scorer(engine.readyz())
        schema_version, specs = engine.tasks()
        by_id = {task["task_id"]: task for task in specs}

        def start_policy(task_id: str):
            started = time.monotonic()
            server = policy_stack.enter_context(process(
                [POLICY_PYTHON, "-I", "-m", "rc_runtime"], cwd=Path("/"),
                env=policy_env, log=output / "policy.log", **policy_user,
            ))

            def alive() -> bool:
                return server.poll() is None

            client = PolicyClient(POLICY_URL, act_timeout=90, connect_timeout=5, retries=0, container_alive=alive)
            policy_stack.callback(client.close)
            timing = startup_and_warmup(engine, client, task_id=task_id, ready_timeout=1800,
                                        started=started, alive=alive)
            return client, timing

        policy, startup = start_policy(TASKS[0])
        restarts = []
        results = []
        files = []
        for task_id in TASKS:
            task = by_id[task_id]
            for seed in seeds:
                if results and (results[-1].task_id != task_id or results[-1].policy_pending):
                    policy_stack.close()
                    policy, timing = start_policy(task_id)
                    restarts.append({"before_task": task_id, "before_seed": seed, **timing})
                print(f"Running {task_id} seed {seed}", flush=True)
                filename = f"{task_id}-seed-{seed}.mp4"
                with tempfile.TemporaryDirectory(dir=SCRATCH) as directory:
                    frames = EpisodeFrames(Path(directory))
                    engine.frames = frames
                    try:
                        result = run_episode(
                            engine=engine, policy=policy, task=task, label=task_id, seed=seed,
                            ordinal=len(results) + 1, settings=EpisodeSettings(judged=True, episode_timeout=90),
                            schema_version=schema_version,
                        )
                    finally:
                        engine.frames = None
                    frames.encode(output / filename, task["control_hz"])
                results.append(result)
                files.append(filename)
                summary = report(aggregate(results, list(TASKS)).score(), results, startup)
                summary.update(metadata=metadata, policy_restarts=restarts)
                for row, recorded, video in zip(summary["episodes"], results, files, strict=True):
                    row.update(video=video, budget_used_s=round(recorded.policy_seconds, 3),
                               simulated_s=recorded.steps / by_id[recorded.task_id]["control_hz"])
                (output / "report.json").write_text(json.dumps(summary, indent=2) + "\n")
                print(json.dumps(summary["episodes"][-1]), flush=True)
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--metadata", required=True)
    args = parser.parse_args()
    run(args.output, [int(seed) for seed in args.seeds.split(",")], json.loads(args.metadata))


if __name__ == "__main__":
    main()
