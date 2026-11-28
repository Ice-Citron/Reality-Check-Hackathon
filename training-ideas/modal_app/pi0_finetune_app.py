"""Fine-tune pi0 on the pinned 93-episode Reality Check release."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import modal
from modal._vendor import cloudpickle
from modal.exception import NotFoundError
from modal.experimental import get_cluster_info

cloudpickle.register_pickle_by_value(sys.modules[__name__])

ROOT = Path(__file__).resolve().parents[2]
RELEASE = json.loads((ROOT / "reality-check-practice/runtime/release.json").read_text())["image"]
IMAGE_REF = f"{RELEASE['repository']}@{RELEASE['platform_digests']['linux/amd64']}"
VOLUME = "rc-hackathon-data"
VOLUME_ROOT = Path("/vol")
RUNS = VOLUME_ROOT / "pi0-finetune"
DATASET = "w3joe/reality-check-dataset"
DATASET_REVISION = "2eb5cd598faf0d3289081b6f3a0e5fbc12bc406f"
M1_DATASET = "RA-1-618/reality-check-m1-bolt-to-tray"
M1_REVISION = "6875d8a301bb6b57b45e6da31400fda6593283cf"
FIXTURE_DATASET = "RA-1-618/reality-check-public-task2-fixture"
FIXTURE_REVISION = "508e2f681faf887bb3fbe6b373f6a8743482a52a"
UNION_DATASET = "reality-check/local-real93-m1"
BASE_MODEL = "lerobot/pi0_base"
BASE_REVISION = "6e245399ad403ccf02b8112b73cfdc2633068f38"
PI05_BASE_MODEL = "lerobot/pi05_base"
PI05_BASE_REVISION = "22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0"
BASELINE_MODEL = "Sahana16/rc-qwen-pi0-weights"
BASELINE_REVISION = "e9d54afe495874c7cf0288c34852bd211cf6becd"
GPU = "A100-80GB"
NODE_GPU = os.environ.get("RC_PI0_NODE_GPU", GPU)
PYTHON = "/opt/venv/bin/python"
SCRIPT = "/opt/rc-training/train_pi0.py"
MERGE_SCRIPT = "/opt/rc-training/merge_pi05_datasets.py"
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
merge_image = image.add_local_file(ROOT / "training-ideas/scripts/merge_pi05_datasets.py", MERGE_SCRIPT)
union_root = RUNS / "datasets" / f"{DATASET_REVISION[:12]}-{M1_REVISION[:12]}"


def combined_dataset(fixture):
    if fixture:
        return UNION_DATASET + "-fix", union_root.with_name(f"{union_root.name}-{FIXTURE_REVISION[:12]}")
    return UNION_DATASET, union_root


@app.function(
    image=download_image, cpu=4, memory=8192, volumes={str(VOLUME_ROOT): volume},
    timeout=3600, serialized=True,
)
def stage(run_id: str, pi05: bool = False, fixture: bool = False) -> None:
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
    if pi05:
        snapshot_download(
            M1_DATASET, repo_type="dataset", revision=M1_REVISION,
            local_dir=RUNS / "datasets" / M1_REVISION,
            allow_patterns=["meta/**", "data/**", "videos/**"], token=False,
        )
    if fixture:
        snapshot_download(
            FIXTURE_DATASET, repo_type="dataset", revision=FIXTURE_REVISION,
            local_dir=RUNS / "datasets" / FIXTURE_REVISION,
            allow_patterns=["meta/**", "data/**", "videos/**"], token=False,
        )
    model_id, model_revision = (PI05_BASE_MODEL, PI05_BASE_REVISION) if pi05 else (BASE_MODEL, BASE_REVISION)
    base_model = RUNS / "base" / model_revision
    snapshot_download(model_id, revision=model_revision, local_dir=base_model, token=False)
    weights = run / "weights"
    baseline = VOLUME_ROOT / "judging-rehearsal" / "weights" / BASELINE_REVISION
    if (baseline / "paligemma_tokenizer").is_dir():
        shutil.copytree(baseline / "paligemma_tokenizer", weights / "paligemma_tokenizer")
    else:
        snapshot_download(
            BASELINE_MODEL, revision=BASELINE_REVISION, local_dir=weights,
            allow_patterns=["paligemma_tokenizer/**"], token=False,
        )
    source = run / "source"
    source.mkdir()
    for file in base_model.iterdir():
        if file.is_file():
            if file.name in {"config.json", "policy_preprocessor.json"}:
                shutil.copy2(file, source / file.name)
            else:
                (source / file.name).symlink_to(file)
    source_config = source / "config.json"
    config = json.loads(source_config.read_text())
    config["input_features"]["observation.state"]["shape"] = [7]
    if pi05:
        config["output_features"]["action"]["shape"] = [7]
    source_config.write_text(json.dumps(config))
    processor = source / "policy_preprocessor.json"
    recipe = json.loads(processor.read_text())
    tokenizer = next(step for step in recipe["steps"] if step["registry_name"] == "tokenizer_processor")
    tokenizer["config"]["tokenizer_name"] = str(run / "weights" / "paligemma_tokenizer")
    processor.write_text(json.dumps(recipe))
    volume.commit()
    print(f"Staged {info['total_episodes']} episodes and {info['total_frames']} frames")


@app.function(
    image=merge_image, cpu=4, memory=16384, timeout=3600,
    volumes={str(VOLUME_ROOT): volume}, serialized=True,
)
def merge_sources(fixture=False):
    dataset_id, destination = combined_dataset(fixture)
    if destination.is_dir():
        print(f"Using merged dataset: {destination}")
        return
    sources = [(DATASET, DATASET_REVISION, 93, 23121), (M1_DATASET, M1_REVISION, 20, 3500)]
    if fixture:
        sources.append((FIXTURE_DATASET, FIXTURE_REVISION, 38, 23731))
    source_args = []
    for repo, revision, episodes, frames in sources:
        path = RUNS / "datasets" / revision
        info = json.loads((path / "meta/info.json").read_text())
        if (info["total_episodes"], info["total_frames"], info["fps"]) != (episodes, frames, 20):
            raise RuntimeError(f"Unexpected episode/frame count or fps for {repo}@{revision}")
        source_args.append(f"{repo}={path}")
    pending = destination.with_name(destination.name + ".partial")
    if pending.exists():
        shutil.rmtree(pending)
    subprocess.run(
        [PYTHON, MERGE_SCRIPT, dataset_id, str(pending), *source_args],
        env={**os.environ, "HF_HUB_OFFLINE": "1"}, check=True,
    )
    pending.rename(destination)
    volume.commit()


def run_training(run_id, steps, batch_size, workers, gpus, nodes=1, node_rank=0,
                 master_addr="127.0.0.1", save_freq=0, peak_lr=None, warmup=None,
                 checkpointing=True, compile_model=False, pi05=False, gpu=GPU, fixture=False):
    run = RUNS / run_id
    source = run / "source"
    config = json.loads((source / "config.json").read_text())
    checkpoints = run / "training"
    log_freq = min(25, steps)
    world_size = nodes * gpus
    policy_name = "pi05" if pi05 else "pi0"
    dataset_id, dataset_root = combined_dataset(fixture) if pi05 else (DATASET, RUNS / "datasets" / DATASET_REVISION)
    dataset_sources = {DATASET: DATASET_REVISION}
    if pi05:
        dataset_sources[M1_DATASET] = M1_REVISION
    if fixture:
        dataset_sources[FIXTURE_DATASET] = FIXTURE_REVISION
    dataset_info = json.loads((dataset_root / "meta/info.json").read_text())
    args = [
        f"--policy.path={source}", "--policy.push_to_hub=false",
        "--policy.chunk_size=16", "--policy.n_action_steps=16",
        "--policy.use_relative_actions=false",
        "--policy.train_expert_only=true", f"--policy.gradient_checkpointing={str(checkpointing).lower()}",
        f"--policy.compile_model={str(compile_model).lower()}", "--policy.compile_mode=default",
        "--accelerator.mixed_precision=bf16",
        f"--parallelism.dp_replicate={world_size}",
        f"--dataset.repo_id={dataset_id}", f"--dataset.root={dataset_root}",
        "--dataset.video_backend=pyav", "--dataset.return_uint8=true",
        f"--rename_map={json.dumps(CAMERAS)}", f"--output_dir={checkpoints}",
        "--seed=0", f"--num_workers={workers}", f"--steps={steps}", f"--batch_size={batch_size}",
        "--env_eval_freq=0", "--trackio.enable=false", f"--save_freq={save_freq}", f"--log_freq={log_freq}",
    ]
    if not pi05:
        args.append(f"--dataset.revision={DATASET_REVISION}")
    if peak_lr is not None:
        config.update(optimizer_lr=peak_lr, scheduler_decay_lr=peak_lr / 10, scheduler_warmup_steps=warmup,
                      scheduler_decay_steps=steps)
        args.extend(f"--policy.{key}={config[key]}" for key in (
            "optimizer_lr", "scheduler_decay_lr",
            "scheduler_warmup_steps", "scheduler_decay_steps",
        ))
    metadata = {
        "run_id": run_id, "policy": policy_name,
        "base_model": PI05_BASE_MODEL if pi05 else BASE_MODEL,
        "base_revision": PI05_BASE_REVISION if pi05 else BASE_REVISION,
        "dataset": dataset_id, "dataset_revision": None if pi05 else DATASET_REVISION,
        "dataset_episodes": dataset_info["total_episodes"],
        "dataset_frames": dataset_info["total_frames"],
        "dataset_sources": dataset_sources,
        "policy_image": IMAGE_REF, "gpu": gpu, "steps": steps, "batch_size": batch_size,
        "log_frequency": log_freq, "save_frequency": save_freq, "trainer_args": args,
        "checkpoint": f"/pi0-finetune/{run_id}/weights/{policy_name}",
        "seed": 0, "num_workers": workers, "mixed_precision": "bf16", "policy_dtype": config["dtype"],
        "nodes": nodes, "gpus_per_node": gpus, "global_batch_size": world_size * batch_size,
        "chunk_size": 16, "action_representation": "absolute_joints_and_gripper",
        "train_expert_only": True, "gradient_checkpointing": checkpointing, "compile_model": compile_model,
        "optimizer": {key: value for key, value in config.items() if key.startswith("optimizer_")},
        "scheduler": {key: value for key, value in config.items() if key.startswith("scheduler_")},
    }
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "RC_TRAINING_METADATA": json.dumps(metadata), "RC_REQUIRE_WANDB": str(int(world_size > 1))}
    if not wandb_enabled:
        env.pop("WANDB_API_KEY", None)
    launch = [PYTHON]
    if world_size > 1:
        launch.extend(["-m", "torch.distributed.run", f"--nnodes={nodes}", f"--nproc-per-node={gpus}",
                       f"--node-rank={node_rank}", f"--master-addr={master_addr}", "--master-port=29500"])
    command = [*launch, SCRIPT, str(run), *args]
    if node_rank:
        subprocess.run(command, env=env, check=True)
        return
    try:
        gpu_stats = [
            "nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total",
            "--format=csv,nounits", "--loop=1",
        ]
        with (run / "gpu.csv").open("w") as stats, subprocess.Popen(gpu_stats, stdout=stats) as monitor, \
            (run / "train.log").open("w") as log, subprocess.Popen(
            command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        ) as process:
            try:
                assert process.stdout is not None
                for line in process.stdout:
                    log.write(line)
                    print(line, end="", flush=True)
                    if "Returning model without loading pretrained weights" in line or "Could not load state dict" in line:
                        process.terminate()
                        raise RuntimeError(f"LeRobot could not load the pretrained {policy_name} weights")
                if process.wait():
                    raise subprocess.CalledProcessError(process.returncode, command)
            finally:
                monitor.terminate()
        checkpoint = checkpoints / "checkpoints" / "last" / "pretrained_model"
        config = json.loads((checkpoint / "config.json").read_text())
        images = [key for key in config["input_features"] if key.startswith("observation.images.")]
        if (config["output_features"]["action"]["shape"] != [7] or config["chunk_size"] != 16
                or images != list(CAMERAS.values())):
            raise RuntimeError("Checkpoint does not match the 7-value, 16-step policy contract")
        exported = run / "weights" / policy_name
        shutil.copytree(checkpoint, exported)
        for directory in [exported, *checkpoints.glob("checkpoints/[0-9]*/pretrained_model")]:
            for tensor_file in directory.glob("*.safetensors"):
                tensor_file.chmod(0o644)
        manifest = json.dumps(metadata, indent=2) + "\n"
        (run / "training_metadata.json").write_text(manifest)
        (run / "weights" / "training_metadata.json").write_text(manifest)
    finally:
        volume.commit()


@app.function(
    image=train_image, gpu=GPU, cpu=8, memory=49152, timeout=14400,
    volumes={str(VOLUME_ROOT): volume}, secrets=train_secrets, serialized=True,
)
def train(run_id, steps, batch_size, checkpointing, compile_model):
    run_training(run_id, steps, batch_size, 4, 1, checkpointing=checkpointing, compile_model=compile_model)


def train_cluster(run_id, steps, batch_size, save_freq, peak_lr, warmup):
    info = get_cluster_info()
    run_training(run_id, steps, batch_size, 4, 8, 2, info.rank, info.container_ips[0],
                 save_freq=save_freq, peak_lr=peak_lr, warmup=warmup)


if os.environ.get("RC_PI0_MULTINODE") == "1":
    train_cluster = app.function(
        image=train_image, gpu=f"{GPU}:8", cpu=48, memory=196608, timeout=28800,
        volumes={str(VOLUME_ROOT): volume}, secrets=train_secrets, serialized=True,
    )(modal.clustered(size=2)(train_cluster))


@app.function(
    image=train_image, gpu=f"{NODE_GPU}:8", cpu=48, memory=196608, timeout=28800,
    volumes={str(VOLUME_ROOT): volume}, secrets=train_secrets, serialized=True,
)
def train_node(run_id, steps, batch_size, save_freq, peak_lr, warmup, pi05=False, gpu=GPU, fixture=False):
    run_training(run_id, steps, batch_size, 4, 8, save_freq=save_freq, peak_lr=peak_lr, warmup=warmup,
                 pi05=pi05, gpu=gpu, fixture=fixture)


@app.local_entrypoint()
def main(run_id: str, steps: int = 3000, batch_size: int = 8, nodes: int = 0,
         save_freq: int = 0, peak_lr: float = 1e-4, warmup: int = 200,
         checkpointing: bool = True, compile_model: bool = False,
         pi05: bool = False, fixture: bool = False, wait: bool = False) -> None:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", run_id):
        raise ValueError("run-id must be 1–64 letters, digits, underscores or hyphens and start alphanumeric")
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch-size must be positive")
    if nodes not in {0, 1, 2} or save_freq < 0 or (nodes and not 0 <= warmup < steps):
        raise ValueError("Expected 0 (single GPU), 1 or 2 eight-GPU nodes, nonnegative save-freq and warmup below steps")
    if nodes == 2 and os.environ.get("RC_PI0_MULTINODE") != "1":
        raise ValueError("Set RC_PI0_MULTINODE=1 to register the two-node trainer")
    if nodes and not wandb_enabled:
        raise RuntimeError("Distributed training requires the wandb-secret with WANDB_API_KEY")
    if pi05 and nodes != 1:
        raise ValueError("The combined-data pi0.5 run requires one eight-GPU node")
    if fixture and not pi05:
        raise ValueError("The fixture dataset requires --pi05")
    if NODE_GPU != GPU and (NODE_GPU != "H100" or nodes != 1):
        raise ValueError("The H100 override is available only for one eight-GPU node")
    print("W&B tracking enabled." if wandb_enabled else "No wandb-secret; tracking loss on the Modal volume.")
    stage.remote(run_id, pi05, fixture)
    if pi05:
        merge_sources.remote(fixture)
    if nodes == 1:
        call = train_node.spawn(run_id, steps, batch_size, save_freq, peak_lr, warmup,
                                pi05=pi05, gpu=NODE_GPU, fixture=fixture)
    elif nodes == 2:
        call = train_cluster.spawn(run_id, steps, batch_size, save_freq, peak_lr, warmup)
    else:
        call = train.spawn(run_id, steps, batch_size, checkpointing, compile_model)
    print(f"Training call: {call.object_id}; artifacts: {VOLUME}:/pi0-finetune/{run_id}")
    if wait:
        call.get()
