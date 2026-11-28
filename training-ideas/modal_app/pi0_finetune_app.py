"""Fine-tune pi0 on the pinned 93-episode Reality Check release."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import modal
from modal.exception import NotFoundError

ROOT = Path(__file__).resolve().parents[2]
RELEASE = json.loads((ROOT / "reality-check-practice/runtime/release.json").read_text())["image"]
IMAGE_REF = f"{RELEASE['repository']}@{RELEASE['platform_digests']['linux/amd64']}"
VOLUME = "rc-hackathon-data"
VOLUME_ROOT = Path("/vol")
RUNS = VOLUME_ROOT / "pi0-finetune"
DATASET = "w3joe/reality-check-dataset"
DATASET_REVISION = "2eb5cd598faf0d3289081b6f3a0e5fbc12bc406f"
BASE_MODEL = "lerobot/pi0_base"
BASE_REVISION = "6e245399ad403ccf02b8112b73cfdc2633068f38"
BASELINE_MODEL = "Sahana16/rc-qwen-pi0-weights"
BASELINE_REVISION = "e9d54afe495874c7cf0288c34852bd211cf6becd"
GPU = "A100-80GB"
PYTHON = "/opt/venv/bin/python"
SCRIPT = "/opt/rc-training/train_pi0.py"
CAMERAS = {
    "observation.images.left": "observation.images.base_0_rgb",
    "observation.images.wrist": "observation.images.left_wrist_0_rgb",
    "observation.images.right": "observation.images.right_wrist_0_rgb",
}

app = modal.App("rc-pi0-finetune")
volume = modal.Volume.from_name(VOLUME)
image = modal.Image.from_registry(IMAGE_REF).entrypoint([])
download_image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==1.33.0")
wandb_secret = modal.Secret.from_name("wandb-secret", required_keys=["WANDB_API_KEY"])
try:
    wandb_secret.hydrate()
except NotFoundError:
    wandb_secret = None
wandb_enabled = wandb_secret is not None
train_secrets = [modal.Secret.from_name("hf-secret")]
if wandb_secret is not None:
    image = image.uv_pip_install("wandb==0.27.0", index_url="https://pypi.org/simple", env={"TMPDIR": "/tmp"})
    train_secrets.append(wandb_secret)
train_image = image.add_local_file(ROOT / "training-ideas/scripts/train_pi0.py", SCRIPT)


@app.function(
    image=download_image, cpu=4, memory=8192, volumes={str(VOLUME_ROOT): volume},
    timeout=3600, serialized=True,
)
def stage(run_id: str) -> None:
    from huggingface_hub import snapshot_download

    run = RUNS / run_id
    run.mkdir(parents=True)
    dataset = RUNS / "datasets" / DATASET_REVISION
    snapshot_download(
        DATASET, repo_type="dataset", revision=DATASET_REVISION, local_dir=dataset,
        allow_patterns=["meta/**", "data/**", "videos/**"], token=False,
    )
    info = json.loads((dataset / "meta/info.json").read_text())
    if (info["total_episodes"], info["fps"]) != (93, 20):
        raise RuntimeError("Expected the 93-episode, 20 Hz dataset")
    base_model = RUNS / "base" / BASE_REVISION
    snapshot_download(BASE_MODEL, revision=BASE_REVISION, local_dir=base_model, token=False)
    weights = run / "weights"
    baseline = VOLUME_ROOT / "judging-rehearsal" / "weights" / BASELINE_REVISION
    if (baseline / "paligemma_tokenizer").is_dir():
        shutil.copytree(baseline / "paligemma_tokenizer", weights / "paligemma_tokenizer")
    else:
        snapshot_download(
            BASELINE_MODEL, revision=BASELINE_REVISION, local_dir=weights,
            allow_patterns=["paligemma_tokenizer/**"], token=False,
        )
    volume.commit()
    print(f"Staged {info['total_episodes']} episodes and {info['total_frames']} frames")


@app.function(
    image=train_image, gpu=GPU, cpu=8, memory=49152, timeout=14400,
    volumes={str(VOLUME_ROOT): volume}, secrets=train_secrets, serialized=True,
)
def train(run_id: str, steps: int, batch_size: int) -> None:
    run = RUNS / run_id
    source = run / "source"
    source.mkdir()
    for file in (RUNS / "base" / BASE_REVISION).iterdir():
        if file.is_file():
            if file.name in {"config.json", "policy_preprocessor.json"}:
                shutil.copy2(file, source / file.name)
            else:
                (source / file.name).symlink_to(file)
    source_config = source / "config.json"
    config = json.loads(source_config.read_text())
    config["input_features"]["observation.state"]["shape"] = [7]
    source_config.write_text(json.dumps(config))
    processor = source / "policy_preprocessor.json"
    recipe = json.loads(processor.read_text())
    tokenizer = next(step for step in recipe["steps"] if step["registry_name"] == "tokenizer_processor")
    tokenizer["config"]["tokenizer_name"] = str(run / "weights" / "paligemma_tokenizer")
    processor.write_text(json.dumps(recipe))
    checkpoints = run / "training"
    log_freq = min(25, steps)
    args = [
        f"--policy.path={source}", "--policy.push_to_hub=false",
        "--policy.chunk_size=16", "--policy.n_action_steps=16",
        "--policy.use_relative_actions=false",
        "--policy.train_expert_only=true", "--policy.gradient_checkpointing=true",
        "--accelerator.mixed_precision=bf16",
        f"--dataset.repo_id={DATASET}", f"--dataset.revision={DATASET_REVISION}",
        f"--dataset.root={RUNS / 'datasets' / DATASET_REVISION}",
        "--dataset.video_backend=pyav", "--dataset.return_uint8=true",
        f"--rename_map={json.dumps(CAMERAS)}", f"--output_dir={checkpoints}",
        "--seed=0", "--num_workers=4", f"--steps={steps}", f"--batch_size={batch_size}",
        "--env_eval_freq=0", "--trackio.enable=false", "--save_freq=0", f"--log_freq={log_freq}",
    ]
    metadata = {
        "run_id": run_id, "base_model": BASE_MODEL, "base_revision": BASE_REVISION,
        "dataset": DATASET, "dataset_revision": DATASET_REVISION, "dataset_episodes": 93,
        "policy_image": IMAGE_REF, "gpu": GPU, "steps": steps, "batch_size": batch_size,
        "log_frequency": log_freq, "checkpoint": f"/pi0-finetune/{run_id}/weights/pi0",
        "seed": 0, "num_workers": 4, "mixed_precision": "bf16", "policy_dtype": config["dtype"],
        "chunk_size": 16, "action_representation": "absolute_joints_and_gripper",
        "train_expert_only": True, "gradient_checkpointing": True,
        "optimizer": {key: value for key, value in config.items() if key.startswith("optimizer_")},
        "scheduler": {key: value for key, value in config.items() if key.startswith("scheduler_")},
    }
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "RC_TRAINING_METADATA": json.dumps(metadata)}
    if not wandb_enabled:
        env.pop("WANDB_API_KEY", None)
    try:
        command = [PYTHON, SCRIPT, str(run), *args]
        with (run / "train.log").open("w") as log, subprocess.Popen(
            command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        ) as process:
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                print(line, end="", flush=True)
                if "Returning model without loading pretrained weights" in line or "Could not load state dict" in line:
                    process.terminate()
                    raise RuntimeError("LeRobot could not load the pretrained pi0 weights")
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)
        checkpoint = checkpoints / "checkpoints" / "last" / "pretrained_model"
        config = json.loads((checkpoint / "config.json").read_text())
        images = [key for key in config["input_features"] if key.startswith("observation.images.")]
        if (config["output_features"]["action"]["shape"] != [7] or config["chunk_size"] != 16
                or images != list(CAMERAS.values())):
            raise RuntimeError("Checkpoint does not match the 7-value, 16-step policy contract")
        exported = run / "weights" / "pi0"
        shutil.copytree(checkpoint, exported)
        for tensor_file in exported.glob("*.safetensors"):
            tensor_file.chmod(0o644)
        manifest = json.dumps(metadata, indent=2) + "\n"
        (run / "training_metadata.json").write_text(manifest)
        (run / "weights" / "training_metadata.json").write_text(manifest)
    finally:
        volume.commit()


@app.local_entrypoint()
def main(run_id: str, steps: int = 3000, batch_size: int = 8) -> None:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", run_id):
        raise ValueError("run-id must be 1–64 letters, digits, underscores or hyphens and start alphanumeric")
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch-size must be positive")
    print("W&B tracking enabled." if wandb_enabled else "No wandb-secret; tracking loss on the Modal volume.")
    stage.remote(run_id)
    call = train.spawn(run_id, steps, batch_size)
    print(f"Training call: {call.object_id}; artifacts: {VOLUME}:/pi0-finetune/{run_id}")
