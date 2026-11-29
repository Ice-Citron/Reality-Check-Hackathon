"""Run the official episode loop and encode engine frames as per-repetition MP4s."""

from __future__ import annotations

import argparse
import base64
import errno
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import psutil

TOOLS = Path("/opt/rehearsal")
POLICY_PYTHON = "/opt/venv/bin/python"
SCRATCH = Path("/scratch")
TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
ENGINE_URL = "http://127.0.0.1:8090"
POLICY_URL = "http://127.0.0.1:8080"
MEMORY_INTERVAL_S = 0.5


def policy_rss_mib(pid: int) -> float | None:
    try:
        policy = psutil.Process(pid)
        processes = [policy, *policy.children(recursive=True)]
    except psutil.Error:
        return None
    rss = []
    for proc in processes:
        try:
            rss.append(proc.memory_info().rss)
        except psutil.Error:
            continue
    return sum(rss) / 1024**2 if rss else None


def gpu_used_mib() -> float | None:
    try:
        data = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, text=True, timeout=2,
        )
        devices = [float(line) for line in data.splitlines() if line.strip()]
        return sum(devices) if devices else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


class PeakMemory:
    def __init__(self, policy_pid: int):
        self.policy_pid = policy_pid
        self.peaks: dict[str, float | None] = {"cpu_rss_peak_mib": None, "gpu_used_peak_mib": None}
        self.samples = {"cpu": 0, "gpu": 0}
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, name="rehearsal-memory")

    def _sample(self) -> None:
        for source, name, mib in (
            ("cpu", "cpu_rss_peak_mib", policy_rss_mib(self.policy_pid)),
            ("gpu", "gpu_used_peak_mib", gpu_used_mib()),
        ):
            if mib is not None:
                self.peaks[name] = max(self.peaks[name] or 0, round(mib, 2))
                self.samples[source] += 1

    def _loop(self) -> None:
        while not self.stop.wait(MEMORY_INTERVAL_S):
            self._sample()

    def __enter__(self) -> PeakMemory:
        self._sample()
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop.set()
        self.thread.join()
        self._sample()

    def report(self) -> dict:
        return {**self.peaks, "samples": self.samples, "sample_interval_s": MEMORY_INTERVAL_S}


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


def run(output: Path, seeds: list[int], metadata: dict, *, disable_planner: bool = False,
        tasks: tuple[str, ...] = TASKS, room: str | None = None, renderer: str = "osmesa",
        act_timeout: float = 90, weights_subdir: str = "pi0", box_stop: bool = False) -> dict:
    sys.path.insert(0, str(TOOLS / "runner"))
    from rc_runner.engine_client import EngineClient
    from rc_runner.episode import EpisodeSettings, run_episode
    from rc_runner.launch import POLICY_ENV, SUBMISSION_UID_GID
    from rc_runner.policy_client import PolicyClient
    from rc_runner.practice import (act_summary_lines, repetition_details, repetition_header, repetition_line,
                                    report, startup_and_warmup, verdict_line, wait_for_engine)
    from rc_runner.scoring import aggregate, require_engine_scorer

    class RecordingEngine(EngineClient):
        frames: EpisodeFrames | None = None
        room: str | None = None

        def reset(self, *args, **kwargs):
            response = super().reset(*args, **kwargs)
            if self.frames is not None:
                self.frames.append(response)
                self.room = response.get("simulator_state", {}).get("room_shown")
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
    if not (Path("/weights") / weights_subdir / "model.safetensors").is_file():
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
    engine_env = {**os.environ, "MUJOCO_GL": renderer, "RC_SAFETY_STOP": "measure"}
    policy_env = {**os.environ, **dict(POLICY_ENV), "PYTHONUNBUFFERED": "1"}
    if disable_planner or policy_env.get("RC_DISABLE_PLANNER") == "1":
        policy_env["RC_DISABLE_PLANNER"] = "1"
        metadata = {**metadata, "planner_disabled": True}
    with ExitStack() as stack, ExitStack() as policy_stack:
        # rc_box_stop adds the real UR12e protective stop (safety box, J1/J3, 0.6 m/s flange) to the engine.
        engine_module = "rc_box_stop" if box_stop else "rc_engine"
        if box_stop:
            metadata = {**metadata, "protective_stop": "safety box, J1/J3, 0.6 m/s flange"}
        stack.enter_context(process([sys.executable, "-m", engine_module, "--tasks", ",".join(tasks)],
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

            client = PolicyClient(POLICY_URL, act_timeout=act_timeout, connect_timeout=5, retries=0, container_alive=alive)
            policy_stack.callback(client.close)
            timing = startup_and_warmup(engine, client, task_id=task_id, ready_timeout=1800,
                                        started=started, alive=alive)
            return client, timing, server.pid

        policy, startup, policy_pid = start_policy(tasks[0])
        restarts = []
        results = []
        files = []
        memory = []
        rooms = []
        for task_id in tasks:
            task = by_id[task_id]
            for seed in seeds:
                if results and (results[-1].task_id != task_id or results[-1].policy_pending):
                    policy_stack.close()
                    policy, timing, policy_pid = start_policy(task_id)
                    restarts.append({"before_task": task_id, "before_seed": seed, **timing})
                print(f"Running {task_id} seed {seed}", flush=True)
                filename = f"{task_id}-seed-{seed}.mp4"
                with tempfile.TemporaryDirectory(dir=SCRATCH) as directory:
                    frames = EpisodeFrames(Path(directory))
                    engine.frames = frames
                    try:
                        with PeakMemory(policy_pid) as sampler:
                            result = run_episode(
                                engine=engine, policy=policy, task=task, label=task_id, seed=seed,
                                ordinal=len(results) + 1, settings=EpisodeSettings(judged=True, episode_timeout=90),
                                episode_options={"room": room} if room else None,
                                schema_version=schema_version,
                            )
                    finally:
                        engine.frames = None
                    frames.encode(output / filename, task["control_hz"])
                results.append(result)
                files.append(filename)
                memory.append(sampler.report())
                rooms.append(engine.room)
                summary = report(aggregate(results, list(tasks)).score(), results, startup)
                summary.update(metadata=metadata, policy_restarts=restarts)
                for row, recorded, video, peaks, shown in zip(
                    summary["episodes"], results, files, memory, rooms, strict=True,
                ):
                    times = recorded.act_ms
                    row["act"].update(mean_ms=round(statistics.mean(times), 1) if times else None,
                                      max_ms=round(max(times), 1) if times else None,
                                      per_call_ms=times)
                    row.update(room=shown, video=video, memory=peaks, budget_used_s=round(recorded.policy_seconds, 3),
                               simulated_s=recorded.steps / by_id[recorded.task_id]["control_hz"])
                (output / "report.json").write_text(json.dumps(summary, indent=2) + "\n")
                print(json.dumps(summary["episodes"][-1]), flush=True)
        width = max(map(len, tasks))
        lines = [repetition_header(width)]
        for result, shown, peaks in zip(results, rooms, memory, strict=True):
            lines.append(repetition_line(result, label=result.task_id, width=width, act_budget=90))
            lines.extend(repetition_details(result))
            lines.append(f"      room={shown}; peak CPU RSS={peaks['cpu_rss_peak_mib']} MiB; "
                         f"GPU device={peaks['gpu_used_peak_mib']} MiB")
        lines.extend([f"Load/warmup: {startup}", *act_summary_lines(results), verdict_line(summary, results)])
        (output / "practice.txt").write_text("\n".join(lines) + "\n")
        print("\n".join(lines), flush=True)
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--disable-planner", action="store_true", help="Pass the task instruction directly to the actor")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--room")
    parser.add_argument("--renderer", choices=("egl", "osmesa"), default="osmesa")
    parser.add_argument("--act-timeout", type=float, default=90)
    parser.add_argument("--weights-subdir", choices=("pi0", "pi05", "."), default="pi0")
    parser.add_argument("--box-stop", action="store_true", help="End repetitions on the UR12e protective stop")
    args = parser.parse_args()
    run(args.output, [int(seed) for seed in args.seeds.split(",")], json.loads(args.metadata),
        disable_planner=args.disable_planner, tasks=tuple(args.tasks.split(",")), room=args.room,
        renderer=args.renderer, act_timeout=args.act_timeout, weights_subdir=args.weights_subdir,
        box_stop=args.box_stop)


if __name__ == "__main__":
    main()
