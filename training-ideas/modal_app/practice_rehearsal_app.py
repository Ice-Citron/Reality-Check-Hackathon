"""Rehearse a committed submission on the public engine with judged settings."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import modal
from modal._vendor import cloudpickle

cloudpickle.register_pickle_by_value(sys.modules[__name__])

ROOT = Path(__file__).resolve().parents[2]
PRACTICE = ROOT / "reality-check-practice"
RELEASE = json.loads((PRACTICE / "runtime/release.json").read_text())["image"]
POLICY_IMAGE = f"{RELEASE['repository']}@{RELEASE['platform_digests']['linux/amd64']}"
MODEL = "Sahana16/rc-qwen-pi0-weights"
REVISION = "56f6d87016b380b3bbe654bb7c3e4521f1cf9fe5"
SUBMISSION_PI05_REVISION = os.environ.get("RC_PI05_SUBMISSION_REVISION", "08c0ab1ea8151d30c0045a68b1b7b3c88f6a9bca")
PI05_RUN = "pi05-real93-m1-fix-run2"
RESULTS = "rc-judging-rehearsal-runs"
TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
app = modal.App("rc-submission-practice")
weights = modal.Volume.from_name("rc-hackathon-data")
results = modal.Volume.from_name(RESULTS)
image = (
    modal.Image.from_registry(POLICY_IMAGE).entrypoint([])
    .apt_install("ffmpeg", "libegl1", "libgl1", "libgl1-mesa-dri", "libosmesa6")
    .run_commands(
        "python -m venv /opt/rehearsal-venv",
        "/opt/rehearsal-venv/bin/pip install mujoco==4.0.1 numpy==2.4.6 pillow==13.0.0 httpx==0.28.1 psutil==7.2.2",
    )
    .add_local_dir(PRACTICE / "engine/rc_engine", "/opt/rehearsal/engine/rc_engine")
    .add_local_dir(PRACTICE / "runner/rc_runner", "/opt/rehearsal/runner/rc_runner")
    .add_local_dir(PRACTICE / "checks/rc_checks/rc_checks", "/opt/rehearsal/runner/rc_checks")
    .add_local_dir(PRACTICE / "practice", "/opt/rehearsal/runner/practice")
    .add_local_file(PRACTICE / "runtime/release.json", "/opt/rehearsal/release.json")
    .add_local_file(ROOT / "training-ideas/scripts/run_judging_rehearsal.py", "/opt/rehearsal/run.py")
    .add_local_file(ROOT / "training-ideas/rehearsal/rc_box_stop.py", "/opt/rehearsal/engine/rc_box_stop.py")
)


@app.function(
    image=image, gpu="L40S", cpu=8, memory=49152, timeout=3600, serialized=True,
    block_network=True, restrict_modal_access=True, single_use_containers=True,
    volumes={
        "/weights": weights.with_mount_options(
            sub_path=f"/judging-rehearsal/weights/{REVISION}", read_only=True,
        ),
        "/scratch/rehearsal-runs": results,
    },
)
def evaluate(archive: bytes, revision: str, task: str, seed: int, room: str,
             renderer: str) -> dict:
    return evaluate_case(archive, revision, task, seed, room, renderer)


def evaluate_case(archive: bytes, revision: str, task: str, seed: int, room: str,
                  renderer: str, checkpoint: int | None = None,
                  hf_revision: str = REVISION, weights_subdir: str = "pi0",
                  retry: bool = False, box_stop: bool = False) -> dict:
    submission = Path("/submission")
    submission.mkdir(exist_ok=True)
    subprocess.run(["tar", "-x", "-C", str(submission)], input=archive, check=True)
    preflight = """
import sys
from pathlib import Path
sys.path.insert(0, "/opt/rehearsal/runner")
from rc_checks import load_release, tree_sha256
from practice.checks_run import run_checks
from rc_runner.launch import finalize_submission_tree
tree = Path("/submission")
checks = run_checks(tree, Path("/weights"), load_release(Path("/opt/rehearsal/release.json")))
for line in checks.lines():
    print(line)
assert checks.ok, "Practice checks rejected the submission or weights"
finalize_submission_tree(tree)
print("Final submission tree SHA256:", tree_sha256(tree))
"""
    root = Path("/scratch/rehearsal-runs")
    if hf_revision == SUBMISSION_PI05_REVISION:
        root = root / f"hf-{hf_revision}"
    if box_stop:
        root = root / "box-stop"
    if retry:
        root = root / "osmesa-retry"
    if checkpoint is not None:
        root = root / PI05_RUN / f"step-{checkpoint}"
    output = root / f"practice-{revision}" / (room or "seed-drawn") / task / str(seed)
    output.mkdir(parents=True)
    py = "/opt/rehearsal-venv/bin/python"
    if renderer == "egl":
        probe = subprocess.run(
            [py, "-c", "import mujoco; ctx = mujoco.GLContext(64, 48); ctx.free()"],
            env={**os.environ, "MUJOCO_GL": "egl"}, capture_output=True, text=True,
        )
        if probe.returncode:
            (output / "egl-probe.log").write_text(probe.stdout + probe.stderr)
            print("EGL context unavailable; using the public engine's OSMesa fallback", flush=True)
            renderer = "osmesa"
    metadata = {
        "image": POLICY_IMAGE, "gpu": "L40S", "renderer": renderer,
        "room_option": room or None, "planner_disabled": True,
    }
    if hf_revision == SUBMISSION_PI05_REVISION:
        metadata["gpu"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True,
        ).strip()
    if checkpoint is None:
        metadata.update(git_sha=revision, hf_repo=MODEL, hf_sha=hf_revision)
    else:
        metadata.update(bundle_sha256=revision, checkpoint=f"rc-hackathon-data:{pi05_checkpoint_path(checkpoint)}")
    argv = [py, "/opt/rehearsal/run.py", str(output), "--tasks", task, "--seeds", str(seed),
            "--renderer", renderer, "--act-timeout", "10", "--metadata", json.dumps(metadata)]
    if room:
        argv.extend(["--room", room])
    if box_stop:
        argv.append("--box-stop")
    argv.extend(["--weights-subdir", "." if checkpoint is not None else weights_subdir])
    check = subprocess.run([py, "-c", preflight], capture_output=True, text=True)
    (output / "checks.log").write_text(check.stdout + check.stderr)
    print(check.stdout + check.stderr, end="", flush=True)
    check.check_returncode()
    subprocess.run(argv, check=True)
    report = json.loads((output / "report.json").read_text())
    shown = report["episodes"][0]["room"]
    if not shown or (room and room != shown):
        raise RuntimeError(f"Engine displayed {shown!r}, requested {room or 'seed-drawn room'!r}")
    return report


def pi05_checkpoint_path(step: int) -> str:
    if step == 20:
        return f"/pi0-finetune/{PI05_RUN}-smoke/training/checkpoints/{step:06d}/pretrained_model"
    return f"/pi0-finetune/{PI05_RUN}/training/checkpoints/{step:06d}/pretrained_model"


def pi05_function(step: int, *, concurrency: int):
    return app.function(
        image=image, gpu="L40S", cpu=8, memory=49152, timeout=3600, serialized=True,
        block_network=True, restrict_modal_access=True, single_use_containers=True,
        max_containers=concurrency,
        volumes={
            "/weights": weights.with_mount_options(sub_path=pi05_checkpoint_path(step), read_only=True),
            "/scratch/rehearsal-runs": results,
        },
    )


@pi05_function(1000, concurrency=2)
def evaluate_pi05_1000(archive: bytes, revision: str, task: str, seed: int, room: str, renderer: str) -> dict:
    return evaluate_case(archive, revision, task, seed, room, renderer, 1000)


@pi05_function(2500, concurrency=5)
def evaluate_pi05_2500(archive: bytes, revision: str, task: str, seed: int, room: str, renderer: str) -> dict:
    return evaluate_case(archive, revision, task, seed, room, renderer, 2500)


@pi05_function(20, concurrency=1)
def smoke_pi05(archive: bytes) -> None:
    smoke_pi05_weights(archive, "/weights")


@app.function(
    image=image, gpu="L40S", cpu=8, memory=49152, timeout=1800, serialized=True,
    block_network=True, restrict_modal_access=True, single_use_containers=True,
    volumes={"/audit": results.with_mount_options(read_only=True)},
)
def smoke_pi05_hub(archive: bytes, revision: str) -> None:
    smoke_pi05_weights(archive, f"/audit/{PI05_RUN}/hf-audit/{revision}")


def submission_pi05_function(concurrency: int, gpu: list[str]):
    return app.function(
        image=image, gpu=gpu, cpu=8, memory=49152, timeout=3600, serialized=True,
        block_network=True, restrict_modal_access=True, single_use_containers=True,
        max_containers=concurrency,
        volumes={
            "/weights": weights.with_mount_options(
                sub_path=f"/judging-rehearsal/weights/{SUBMISSION_PI05_REVISION}", read_only=True,
            ),
            "/scratch/rehearsal-runs": results,
        },
    )


@submission_pi05_function(5, ["L40S", "H100", "A100-80GB"])
def evaluate_submit_pi05(archive: bytes, revision: str, task: str, seed: int, room: str, renderer: str,
                         retry: bool = False, box_stop: bool = False) -> dict:
    return evaluate_case(archive, revision, task, seed, room, renderer,
                         hf_revision=SUBMISSION_PI05_REVISION, weights_subdir="pi05", retry=retry, box_stop=box_stop)


@submission_pi05_function(1, ["H100", "L40S", "A100-80GB"])
def smoke_submit_pi05(archive: bytes) -> None:
    smoke_pi05_weights(archive, "/weights", selftest=True)


@app.function(
    image=image, gpu=["H100", "L40S", "A100-80GB"], cpu=8, memory=49152, timeout=1800, serialized=True,
    block_network=True, restrict_modal_access=True, single_use_containers=True,
    volumes={"/weights": weights.with_mount_options(sub_path=f"/judging-rehearsal/weights/{REVISION}", read_only=True)},
)
def selftest_submit_pi0(archive: bytes) -> None:
    smoke_pi05_weights(archive, "/weights", selftest=True, single_input=False)


def smoke_pi05_weights(archive: bytes, weights_dir: str, *, selftest: bool = False, single_input: bool = True) -> None:
    submission = Path("/submission")
    submission.mkdir(exist_ok=True)
    subprocess.run(["tar", "-x", "-C", str(submission)], input=archive, check=True)
    scratch = Path("/scratch")
    scratch.mkdir(exist_ok=True)
    os.chown(scratch, 10001, 10001)
    smoke = """
import importlib
import json
import math
import os
import sys
from pathlib import Path

assert os.getuid() == os.getgid() == 10001
sys.path[:0] = ["/submission", "/submission/scripts"]
from selftest import local_check_action, sample_observation

manifest = json.loads(Path("/submission/manifest.json").read_text())
assert manifest["schema_version"] == 3
module, cls = manifest["entry_point"].split(":")
policy = getattr(importlib.import_module(module), cls)()
policy.load()
assert policy._inner.planner is None
action = policy.act(sample_observation())
assert not local_check_action(action)
assert action["type"] == "action_chunk" and action["chunk_len"] == len(action["actions"]) == 16
for row in action["actions"]:
    assert row["type"] == "joint_delta" and len(row["values"]) == 6
    assert all(math.isfinite(v) and abs(v) <= 0.05 for v in row["values"])
    assert math.isfinite(row["gripper"]) and 0 <= row["gripper"] <= 1
print("SMOKE PASS: π0.5, UID 10001, planner off, 16 finite bounded joint_delta actions")
"""
    env = {**os.environ, "RC_WEIGHTS_DIR": weights_dir, "HOME": str(scratch), "TMPDIR": str(scratch),
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    if selftest:
        subprocess.run(["/opt/venv/bin/python", "-B", "/submission/scripts/selftest.py",
                        "--weights", weights_dir], cwd=scratch, env=env,
                       user=10001, group=10001, extra_groups=[], check=True)
    if single_input:
        subprocess.run(["/opt/venv/bin/python", "-I", "-u", "-c", smoke], cwd=scratch, env=env,
                       user=10001, group=10001, extra_groups=[], check=True)


def pi05_bundle() -> bytes:
    with tempfile.TemporaryDirectory() as temp:
        bundle = Path(temp) / "submission"
        subprocess.run([sys.executable, str(ROOT / "training-ideas/scripts/build_submission_repo.py"),
                        "--out-dir", str(bundle)], check=True)
        shutil.copy2(bundle / "configs/pi05-evaluation.yaml", bundle / "configs/pipeline.yaml")
        return subprocess.check_output(["tar", "--sort=name", "--mtime=@0", "--owner=0", "--group=0",
                                        "-c", "-C", str(bundle), "."])


@app.local_entrypoint()
def main(repo: str = "", renderer: str = "egl", retry_fixture_cell: bool = False,
         pi05: bool = False, smoke: bool = False, checkpoint: int = 0,
         hub_revision: str = "", submission_pi05: bool = False, box_stop: bool = False) -> None:
    if hub_revision:
        if not (pi05 and smoke) or checkpoint or len(hub_revision) != 40 or any(
            char not in "0123456789abcdef" for char in hub_revision
        ):
            raise ValueError("--hub-revision requires --pi05 --smoke and a full revision SHA")
        smoke_pi05_hub.remote(pi05_bundle(), hub_revision)
        return
    if pi05:
        if repo or retry_fixture_cell:
            raise ValueError("π0.5 practice uses the local evaluation bundle and the full matrix")
        archive = pi05_bundle()
        if smoke:
            smoke_pi05.remote(archive)
            return
        if checkpoint not in (0, 1000, 2500):
            raise ValueError("Choose --checkpoint 1000 or 2500, or omit it to run both")
        revision = hashlib.sha256(archive).hexdigest()
        cases = [(task, seed, room) for room in ("", "real_cell") for task in TASKS for seed in range(4)]
        print(f"Launching {len(cases)} repetitions per checkpoint → {RESULTS}:/{PI05_RUN}", flush=True)
        calls = [
            (step, task, seed, room, evaluate.spawn(archive, revision, task, seed, room, renderer))
            for task, seed, room in cases
            for step, evaluate in ((1000, evaluate_pi05_1000), (2500, evaluate_pi05_2500))
            if not checkpoint or step == checkpoint
        ]
        failures = []
        for step, task, seed, room, call in calls:
            try:
                print(json.dumps(call.get()), flush=True)
            except Exception as exc:
                failures.append((step, task, seed, room))
                print(f"{failures[-1]}: {exc}", flush=True)
        if failures:
            raise RuntimeError(f"{len(failures)} of {len(calls)} π0.5 practice repetitions failed")
        return
    if checkpoint or not repo:
        raise ValueError("Pass --repo for π0 practice or --pi05 --smoke for the π0.5 input check")

    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", "-C", repo, *args])

    if git("status", "--porcelain"):
        raise ValueError("Practice requires a clean submission checkout")
    revision = git("rev-parse", "HEAD").decode().strip()
    archive = git("archive", "--format=tar", revision)
    if smoke:
        (smoke_submit_pi05 if submission_pi05 else selftest_submit_pi0).remote(archive)
        return
    matrix = [(archive, revision, task, seed, room, renderer, False, box_stop)
              for room in ("", "real_cell") for task in TASKS for seed in range(4)]
    if retry_fixture_cell:
        matrix = [case for case in matrix if case[2:5] in {
            ("bolt_and_nut_to_fixture", 2, "real_cell"),
            ("bolt_and_nut_to_fixture", 3, "real_cell"),
        }]
    print(f"Launching {len(matrix)} practice repetitions from {revision} → {RESULTS}:/practice-{revision}",
          flush=True)
    failed = []
    if box_stop and not submission_pi05:
        raise ValueError("--box-stop is wired for --submission-pi05")
    evaluate_repo = evaluate_submit_pi05 if submission_pi05 else evaluate
    for report in evaluate_repo.starmap(matrix, return_exceptions=True, order_outputs=False):
        if isinstance(report, Exception):
            failed.append(report)
            print(repr(report), flush=True)
        else:
            print(json.dumps(report), flush=True)
    if failed:
        raise RuntimeError(f"{len(failed)} of {len(matrix)} practice repetitions failed")
