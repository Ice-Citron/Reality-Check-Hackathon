"""Check one FLUX training window with compiled NATTEN, then reload in v13."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import modal
from modal._vendor import cloudpickle

from flux_action_probe_app import CODE_REF, UPSTREAM, with_probe
from flux_action_train_app import RUNS, app as smoke_app, offline_env, training_config, verify_smoke, volume

cloudpickle.register_pickle_by_value(sys.modules[__name__])

WHEEL = (
    "https://github.com/SHI-Labs/NATTEN/releases/download/v0.21.6/"
    "natten-0.21.6%2Btorch2100cu128-cp312-cp312-linux_x86_64.whl"
)
SOURCE_INDEX = "ur12e-smoke-20-1795906088"
app = modal.App("rc-flux-action-compiled-window").include(smoke_app)
image = with_probe(
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .pip_install("torch==2.10.0", "torchvision==0.25.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("numpy>=2,<2.3", "einops==0.8.1", "safetensors>=0.4.3,<1",
                 "transformers==5.16.1", "huggingface-hub>=0.34,<2", "av>=14,<16", "pyarrow>=19,<22")
    .pip_install(WHEEL)
).add_local_file(Path(__file__).with_name("flux_action_train.py"), "/opt/flux-probe/flux_action_train.py"
).add_local_file(Path(__file__).with_name("flux_action_window.py"), "/opt/flux-probe/window.py")


@app.function(image=image, gpu="H100", cpu=8, memory=131072, timeout=1800,
              block_network=True, volumes={"/vol": volume}, serialized=True)
def train_one_window(run_id: str, backend: str, export: bool):
    run = RUNS / run_id
    run.mkdir()
    run.joinpath("index").symlink_to(RUNS / SOURCE_INDEX / "index", target_is_directory=True)
    config = training_config(run)
    config.update(steps=1, checkpoint_every=1, windows_per_rank=1, grad_accumulation=1,
                  shard_size=None, num_workers=1, in_process_loader=True)
    if os.environ.get("NATTEN_TOKPERM_DEFAULT_IMPL") == "torch":
        config["policy"]["attn_mode"] = "torch"
    config_path = run / "train.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    env = {**offline_env(), "F3_NATTEN_BACKEND": backend}
    try:
        subprocess.run([sys.executable, "/opt/flux-probe/window.py", str(config_path)], env=env, check=True)
        if export:
            subprocess.run([
                sys.executable, "-m", "flux_action.cli", "export-checkpoint",
                "--checkpoint", str(run / "train/step-1"), "--output", str(run / "export-bf16"),
                "--dtype", "bfloat16",
            ], env=env, check=True)
    finally:
        volume.commit()


@app.local_entrypoint()
def main(run_id: str, gpu: str = "H100", verify_existing: bool = False):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_id):
        raise ValueError("run-id must contain at most 64 letters, digits, underscores or hyphens")
    if subprocess.check_output(["git", "-C", UPSTREAM, "rev-parse", "HEAD"], text=True).strip() != CODE_REF:
        raise RuntimeError(f"Expected FLUX Action source at {CODE_REF}")
    if subprocess.check_output(["git", "-C", UPSTREAM, "status", "--porcelain", "--", "src"], text=True):
        raise RuntimeError("FLUX Action source has local changes")
    backends = {"H100": "hopper-fna", "B200": "blackwell-fna", "B300": "blackwell-fna"}
    if gpu not in backends:
        raise ValueError("gpu must be H100, B200, or B300")
    print(f"FLUX compiled window: {gpu} rc-hackathon-data:/flux-finetune/{run_id}/", flush=True)
    if verify_existing or gpu == "H100":
        if not verify_existing:
            train_one_window.remote(run_id, backends[gpu], True)
        make_export_readable.remote(run_id)
        verify_smoke.remote(run_id)
    else:
        env = {"NATTEN_TOKPERM_DEFAULT_IMPL": "torch"} if gpu == "B300" else None
        train_one_window.with_options(gpu=gpu, env=env).remote(run_id, backends[gpu], False)


@app.function(image=modal.Image.debian_slim(python_version="3.12"), block_network=True,
              volumes={"/vol": volume}, serialized=True)
def make_export_readable(run_id: str):
    export = RUNS / run_id / "export-bf16"
    for name in ("config.json", "manifest.json", "model.safetensors"):
        (export / name).chmod(0o644)
    volume.commit()
