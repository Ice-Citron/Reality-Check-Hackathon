"""Index and smoke-train a FLUX Action UR12e policy on the existing three-way merge."""

import csv
import json
import math
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

import modal
from modal._vendor import cloudpickle

from flux_action_probe_app import CODE_REF, MODEL, REVISION, UPSTREAM, VOLUME_PATH, policy_image, probe_image, with_probe

cloudpickle.register_pickle_by_value(sys.modules[__name__])

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "training-ideas/scripts"
BASE = Path("/vol" + VOLUME_PATH)
DATASETS = Path("/vol/pi0-finetune/datasets")
MERGED = DATASETS / "2eb5cd598faf-6875d8a301bb-508e2f681faf"
RUNS = Path("/vol/flux-finetune")
PYTHON = "/opt/venv/bin/python"
STEPS = 20
GPUS = 4
GRAD_ACCUMULATION = 2
PROJECT = "rc-pi0-finetune"
app = modal.App("rc-flux-action-ur12e-smoke")
volume = modal.Volume.from_name("rc-hackathon-data")
index_image = probe_image.add_local_file(
    SCRIPTS / "flux_action_index.py", "/opt/flux-probe/index_ur12e.py"
)
train_image = with_probe(policy_image.uv_pip_install(
    "wandb==0.27.0", index_url="https://pypi.org/simple", env={"TMPDIR": "/tmp"},
)).add_local_file(Path(__file__).with_name("flux_action_train.py"), "/opt/flux-probe/train.py")


def offline_env():
    return {
        **os.environ, "PYTHONPATH": "/opt/flux-probe", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "F3_NATTEN_BACKEND": "flex-fna", "PYTHONUNBUFFERED": "1",
    }


@app.function(image=index_image, volumes={"/vol": volume}, cpu=4, memory=8192, timeout=900, serialized=True)
def index_data(run_id: str) -> None:
    run = RUNS / run_id
    run.mkdir(parents=True)
    subprocess.run([PYTHON, "/opt/flux-probe/index_ur12e.py", str(DATASETS), str(run / "index")],
                   env=offline_env(), check=True)
    volume.commit()


def training_config(run):
    return {
        "source_root": str(MERGED), "index_dir": str(run / "index"), "output_dir": str(run / "train"),
        "policy": {
            "trunk_weights": str(BASE / "flux-3-action-base.safetensors"),
            "text_encoder_id": str(BASE / "text_encoder"), "video_vae_id": str(BASE / "video_vae.safetensors"),
            "action_modality": "action_prediction_ur12e", "action_dim": 7, "gripper_flip_dims": [],
            "action_parameterization": "absolute", "camera_layout": "droid",
            "camera_keys": ["images.wrist", "images.left", "images.right"],
            "chunk_size": 16, "n_action_steps": 16, "fps": 20, "vae_batch_windows": 1,
            "attn_mode": "cudnn", "augment": False, "optimizer_lr": 5e-5,
            "sampler": "cosmos_unipc", "num_inference_steps": 4, "guidance_scale": 1.0, "sampler_shift": 5.0,
        },
        "steps": STEPS, "frozen_steps": 2, "trunk_warmup_steps": 3, "heads_warmup_steps": 2,
        "cooldown_start": None, "seed": 42, "windows_per_rank": 1, "grad_accumulation": GRAD_ACCUMULATION,
        "num_workers": 2, "visits_per_epoch": 2, "decoder": "pyav", "shard_size": GPUS,
        "compute_dtype": "bfloat16", "param_dtype": "float32", "reduce_dtype": "float32",
        "activation_checkpointing": True, "reshard_after_forward": True, "ema_sigma_rels": [],
        "log_every": 1, "checkpoint_every": STEPS, "resume": "none",
    }


def read_gpu_peak(path):
    per_gpu = {}
    with path.open() as file:
        for index, memory in csv.reader(file):
            if memory.strip().isdigit():
                per_gpu[index] = max(per_gpu.get(index, 0), int(memory))
    if len(per_gpu) != GPUS:
        raise RuntimeError(f"Expected GPU memory samples for {GPUS} ranks, got {per_gpu}")
    return per_gpu


@app.function(
    image=train_image, gpu=[f"H100:{GPUS}", f"A100-80GB:{GPUS}"], cpu=32, memory=262144, timeout=3600, volumes={"/vol": volume},
    secrets=[modal.Secret.from_name("wandb-secret", required_keys=["WANDB_API_KEY"])], serialized=True,
)
def train_smoke(run_id: str) -> None:
    import wandb

    run = RUNS / run_id
    config = training_config(run)
    config_path = run / "train.json"
    with config_path.open("x") as file:
        json.dump(config, file, indent=2)
    if not (BASE / ".staged").is_file():
        raise FileNotFoundError("Stage the pinned base with flux_action_probe_app.py first")
    (run / "wandb").mkdir()
    try:
        with wandb.init(project=PROJECT, name=run_id, dir=str(run / "wandb"), config={
            **config, "base_model": MODEL, "base_revision": REVISION, "source_code_ref": CODE_REF,
            "split": json.loads((run / "index/split.json").read_text())["episodes_by_source"],
        }) as tracking:
            print(f"W&B URL: {tracking.url}", flush=True)
            command = [
                PYTHON, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={GPUS}",
                "/opt/flux-probe/train.py", str(config_path),
            ]
            env = offline_env()
            env.pop("WANDB_API_KEY", None)
            gpu_log = run / "gpu.csv"
            iterations = []
            with gpu_log.open("w") as samples, (run / "train.log").open("w") as log, subprocess.Popen(
                ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits", "-lms", "200"],
                stdout=samples,
            ) as monitor:
                try:
                    with subprocess.Popen(command, env=env, text=True, stdout=subprocess.PIPE,
                                          stderr=subprocess.STDOUT) as trainer:
                        for line in trainer.stdout:
                            log.write(line)
                            print(line, end="", flush=True)
                            try:
                                record = json.loads(line)
                            except ValueError:
                                continue
                            if isinstance(record, dict) and {"step_time", "lr_trunk"} <= record.keys():
                                iterations.append(record)
                                tracking.log({k: v for k, v in record.items() if k != "step"}, step=record["step"])
                        if trainer.wait():
                            raise subprocess.CalledProcessError(trainer.returncode, command)
                finally:
                    monitor.terminate()
            if [row["step"] for row in iterations] != list(range(1, STEPS + 1)):
                raise RuntimeError("Missing optimizer update metrics")
            if not all(math.isfinite(row["loss"]) and math.isfinite(row["grad_norm"]) for row in iterations):
                raise RuntimeError("Nonfinite loss or gradient norm")
            if iterations[0]["lr_trunk"] != 0 or iterations[-1]["lr_trunk"] <= 0:
                raise RuntimeError("Expected the smoke to cross the trunk warmup")
            summary = {
                "updates": len(iterations),
                "median_s_per_update_last_10": statistics.median(row["step_time"] for row in iterations[-10:]),
                "rank0_peak_allocated_GiB": max(row["peak_mem_gb"] for row in iterations),
                "sampled_peak_MiB_by_gpu": read_gpu_peak(gpu_log),
                "final_loss": iterations[-1]["loss"],
                "first_trunk_lr": iterations[0]["lr_trunk"], "final_trunk_lr": iterations[-1]["lr_trunk"],
                "wandb_url": tracking.url,
            }
            (run / "smoke.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(f"FLUX TRAIN PASS: {json.dumps(summary)}")
    finally:
        volume.commit()


@app.function(image=probe_image, cpu=8, memory=81920, timeout=1800, volumes={"/vol": volume},
              block_network=True, serialized=True)
def export_smoke(run_id: str) -> None:
    run = RUNS / run_id
    if not (run / "smoke.json").is_file():
        raise FileNotFoundError("Smoke did not complete")
    checkpoint = run / "train" / f"step-{STEPS}"
    subprocess.run([
        PYTHON, "-m", "flux_action.cli", "export-checkpoint", "--checkpoint", str(checkpoint),
        "--output", str(run / "export-bf16"), "--dtype", "bfloat16",
    ], env=offline_env(), check=True)
    volume.commit()


@app.function(image=probe_image, gpu="H100", cpu=8, memory=65536, timeout=600, block_network=True,
              restrict_modal_access=True, volumes={"/vol": volume.with_mount_options(read_only=True)}, serialized=True)
def verify_smoke(run_id: str) -> None:
    run = RUNS / run_id
    scratch = Path("/scratch")
    scratch.mkdir(exist_ok=True)
    os.chown(scratch, 10001, 10001)
    env = {
        **offline_env(), "HOME": str(scratch), "TMPDIR": str(scratch), "HF_HOME": str(scratch / "hf"),
        "XDG_CACHE_HOME": str(scratch / "cache"),
    }
    subprocess.run([
        PYTHON, "-B", "/opt/flux-probe/probe.py", "--checkpoint", str(run / "export-bf16"),
        "--stats", str(run / "index/statistics.json"),
    ], cwd=scratch, env=env, user=10001, group=10001, extra_groups=[], check=True)


@app.local_entrypoint()
def main(run_id: str, phase: str = "all") -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_id):
        raise ValueError("run-id must be 1–64 letters, digits, underscores or hyphens and start alphanumeric")
    if subprocess.check_output(["git", "-C", UPSTREAM, "rev-parse", "HEAD"], text=True).strip() != CODE_REF:
        raise RuntimeError(f"Expected FLUX Action source at {CODE_REF}")
    if subprocess.check_output(["git", "-C", UPSTREAM, "status", "--porcelain", "--", "src"], text=True):
        raise RuntimeError("FLUX Action source has local changes")
    phases = {"index": index_data, "train": train_smoke, "export": export_smoke, "verify": verify_smoke}
    selected = {"all": tuple(phases), "smoke": ("train", "export", "verify")}
    for step in selected.get(phase, (phase,)):
        print(f"FLUX {step}: rc-hackathon-data:/flux-finetune/{run_id}/", flush=True)
        phases[step].remote(run_id)
