"""Run the two public Reality Check tasks offline with pinned or fine-tuned weights."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from uuid import uuid4

import modal

ROOT = Path(__file__).resolve().parents[2]
PRACTICE = ROOT / "reality-check-practice"
TRAINING = ROOT / "training-ideas"
RELEASE = json.loads((PRACTICE / "runtime/release.json").read_text())["image"]
IMAGE_REF = f"{RELEASE['repository']}@{RELEASE['platform_digests']['linux/amd64']}"
MODEL = "Sahana16/rc-qwen-pi0-weights"
REVISION = os.environ.get("RC_REHEARSAL_WEIGHTS_REVISION", "e9d54afe495874c7cf0288c34852bd211cf6becd")
if not re.fullmatch(r"[0-9a-f]{40}", REVISION):
    raise ValueError("RC_REHEARSAL_WEIGHTS_REVISION must be a full Hugging Face commit SHA")

DATASET = "w3joe/reality-check-dataset"
DATASET_REVISION = "39a058fa0a71ab0ae60dbdc14a83bab9e4964551"
VOLUME = "rc-hackathon-data"
RESULTS_VOLUME = "rc-judging-rehearsal-runs"
FINETUNE_RUN_ID = os.environ.get("RC_REHEARSAL_FINETUNE_RUN_ID", "")
if FINETUNE_RUN_ID and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", FINETUNE_RUN_ID):
    raise ValueError("RC_REHEARSAL_FINETUNE_RUN_ID must be a valid fine-tuning run ID")
WEIGHTS_PATH = (
    f"/pi0-finetune/{FINETUNE_RUN_ID}/weights" if FINETUNE_RUN_ID else f"/judging-rehearsal/weights/{REVISION}"
)
GPU = os.environ.get("RC_REHEARSAL_GPU", "A100-80GB")
app = modal.App("rc-judging-rehearsal")
staging_app = modal.App("rc-judging-rehearsal-stage")
volume = modal.Volume.from_name(VOLUME)
results_volume = modal.Volume.from_name(RESULTS_VOLUME, create_if_missing=True)

download_image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==1.33.0")
policy_image = modal.Image.from_registry(IMAGE_REF).entrypoint([])
rehearsal_image = (
    policy_image.apt_install("ffmpeg", "libosmesa6")
    .run_commands(
        "python -m venv /opt/rehearsal-venv",
        "/opt/rehearsal-venv/bin/pip install mujoco==4.0.1 numpy==2.4.6 pillow==13.0.0 httpx==0.28.1 psutil==7.2.2",
    )
    .add_local_dir(PRACTICE / "engine/rc_engine", "/opt/rehearsal/engine/rc_engine")
    .add_local_dir(PRACTICE / "runner/rc_runner", "/opt/rehearsal/runner/rc_runner")
    .add_local_dir(PRACTICE / "checks/rc_checks/rc_checks", "/opt/rehearsal/runner/rc_checks")
    .add_local_file(TRAINING / "scripts/run_judging_rehearsal.py", "/opt/rehearsal/run.py")
    .add_local_file(TRAINING / "submission/manifest.json", "/submission/manifest.json")
    .add_local_dir(TRAINING / "submission/policy", "/submission/policy")
    .add_local_dir(TRAINING / "inference", "/submission/inference")
    .add_local_dir(TRAINING / "configs", "/submission/configs")
)


@staging_app.function(image=download_image, volumes={"/vol": volume}, timeout=3600, serialized=True)
def stage() -> dict:
    from huggingface_hub import hf_hub_download, snapshot_download

    if FINETUNE_RUN_ID:
        if not (Path("/vol" + WEIGHTS_PATH) / "training_metadata.json").is_file():
            raise FileNotFoundError(f"Fine-tuning has not produced a checkpoint at {WEIGHTS_PATH}")
    else:
        snapshot_download(MODEL, revision=REVISION, local_dir="/vol" + WEIGHTS_PATH, token=False)
        volume.commit()
    annotation = hf_hub_download(
        DATASET, "annotations/task_classifications.json", repo_type="dataset", revision=DATASET_REVISION, token=False,
    )
    recordings = json.loads(Path(annotation).read_text())["recordings"]
    dataset_to_sim = {
        "bolt_to_tray": "bolt_to_tray",
        "bolt_to_fixture": "bolt_and_nut_to_fixture",
        "nut_to_fixture": "bolt_and_nut_to_fixture",
    }
    examples = {task: [] for task in dataset_to_sim.values()}
    for task, sim_task in dataset_to_sim.items():
        example = next(row["path"] for row in recordings if row["task_id"] == task and row["format"] == "json"
                       and row["observed_outcome"] == "task_success")
        examples[sim_task].append({
            "dataset_task": task,
            "url": f"https://huggingface.co/datasets/{DATASET}/blob/{DATASET_REVISION}/{example}",
        })
    return examples


app.include(staging_app)


@app.function(
    image=rehearsal_image, gpu=GPU, cpu=8, memory=49152, block_network=True,
    timeout=7200, single_use_containers=True, restrict_modal_access=True, serialized=True,
    volumes={
        "/weights": volume.with_mount_options(sub_path=WEIGHTS_PATH, read_only=True),
        "/scratch/rehearsal-runs": results_volume,
    },
)
def evaluate(run_id: str, seeds: list[int], examples: dict, disable_planner: bool = False) -> dict:
    output = Path("/scratch/rehearsal-runs") / run_id
    output.mkdir()
    metadata = {"model": MODEL, "revision": REVISION, "policy_image": IMAGE_REF, "gpu": GPU,
                "dataset": DATASET, "dataset_revision": DATASET_REVISION, "dataset_examples": examples}
    if FINETUNE_RUN_ID:
        training = json.loads(Path("/weights/training_metadata.json").read_text())
        metadata.update(model=training["base_model"], revision=training["base_revision"], checkpoint=training)
    argv = ["/opt/rehearsal-venv/bin/python", "/opt/rehearsal/run.py", str(output),
            "--seeds", ",".join(map(str, seeds)), "--metadata", json.dumps(metadata)]
    if disable_planner:
        argv.append("--disable-planner")
    try:
        subprocess.run(argv, check=True)
    finally:
        results_volume.commit()
    return json.loads((output / "report.json").read_text())


@app.local_entrypoint()
def main(reps: int = 1, run_id: str = "", disable_planner: bool = False) -> None:
    if not 1 <= reps <= 4:
        raise ValueError("reps must be between 1 and 4")
    run_id = run_id or uuid4().hex[:12]
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", run_id):
        raise ValueError("run-id must be 1–64 letters, digits, underscores or hyphens and start alphanumeric")
    examples = stage.remote()
    print(f"Artifacts: modal volume get {RESULTS_VOLUME} /{run_id} ./rehearsal_videos", flush=True)
    result = evaluate.remote(
        run_id, list(range(reps)), examples,
        disable_planner or bool(FINETUNE_RUN_ID) or os.environ.get("RC_DISABLE_PLANNER") == "1",
    )
    print(json.dumps(result, indent=2))
