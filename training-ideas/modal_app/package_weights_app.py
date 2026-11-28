"""Modal app to package Qwen + pi0 + PaliGemma tokenizer, upload to Hugging Face, and run offline selftest.

Usage (from repo root on sahana-branch):
    modal run training-ideas/modal_app/package_weights_app.py \
        --repo-id Sahana16/rc-qwen-pi0-weights
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TRAINING_IDEAS_DIR = REPO_ROOT / "training-ideas"
STARTER_DIR = REPO_ROOT / "reality-check-practice" / "starter"

APP_NAME = "rc-package-hf-weights"
VOLUME_NAME = "rc-hackathon-data"
HF_SECRET_NAME = "hf-secret"
JUDGED_IMAGE = "ghcr.io/lucasucal/rc-policy:v13"

image = (
    modal.Image.from_registry(JUDGED_IMAGE)
    .entrypoint([])
    .env(
        {
            "HF_HUB_OFFLINE": "0",
            "TRANSFORMERS_OFFLINE": "0",
            "HF_HOME": "/vol/hf_cache",
            "PYTHONPATH": "/app/training-ideas:/app/starter/rc_sdk",
        }
    )
    .add_local_dir(str(TRAINING_IDEAS_DIR), remote_path="/app/training-ideas")
    .add_local_dir(str(STARTER_DIR), remote_path="/app/starter")
)

app = modal.App(APP_NAME, image=image)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.function(
    gpu="A100-80GB",
    timeout=1800,
    volumes={"/vol": volume},
    secrets=[modal.Secret.from_name(HF_SECRET_NAME)],
)
def package_upload_and_selftest(
    repo_id: str = "Sahana16/rc-qwen-pi0-weights",
    planner_source: str = "Qwen/Qwen2.5-VL-3B-Instruct",
    actor_source: str = "lerobot/pi0_base",
    tokenizer_source: str = "google/paligemma-3b-pt-224",
    upload: bool = True,
) -> dict[str, Any]:
    sys.path.insert(0, "/app/training-ideas/scripts")
    from package_weights_hf import package_and_upload

    weights_dir = Path("/vol/weights_bundle")
    pkg_res = package_and_upload(
        repo_id=repo_id,
        out_dir=weights_dir,
        planner_source=planner_source,
        actor_source=actor_source,
        tokenizer_source=tokenizer_source,
        upload=upload,
    )
    volume.commit()

    # Assemble the starter submission directory and run official scripts/selftest.py completely offline.
    import shutil

    sub_dir = Path("/tmp/rc_submission")
    if sub_dir.exists():
        shutil.rmtree(sub_dir)
    sub_dir.mkdir(parents=True)
    shutil.copytree("/app/starter/rc_sdk", sub_dir / "rc_sdk")
    shutil.copytree("/app/starter/scripts", sub_dir / "scripts")
    shutil.copy2("/app/training-ideas/submission/manifest.json", sub_dir / "manifest.json")
    shutil.copytree("/app/training-ideas/submission/policy", sub_dir / "policy")
    shutil.copytree("/app/training-ideas/configs", sub_dir / "configs")
    shutil.copytree("/app/training-ideas/inference", sub_dir / "inference")

    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["PYTHONPATH"] = f"{sub_dir}:{sub_dir / 'rc_sdk'}"
    proc = subprocess.run(
        [sys.executable, str(sub_dir / "scripts" / "selftest.py"), "--weights", str(weights_dir)],
        cwd=str(sub_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    pkg_res["selftest_returncode"] = proc.returncode
    pkg_res["selftest_stdout"] = proc.stdout
    pkg_res["selftest_stderr"] = proc.stderr
    return pkg_res


@app.function(
    gpu="A100-80GB",
    timeout=1800,
    volumes={"/vol": volume},
)
def verify_hf_revision_selftest(
    repo_id: str = "Sahana16/rc-qwen-pi0-weights",
    revision: str = "e9d54afe495874c7cf0288c34852bd211cf6becd",
    policy_repo: str = "Sahanave/rc-qwen-pi0-policy",
    policy_ref: str = "main",
) -> dict[str, Any]:
    """Download the public GitHub policy tarball + public HF snapshot unauthenticated and run offline selftest.py."""
    import io
    import shutil
    import tarfile
    import urllib.request
    from huggingface_hub import snapshot_download

    snap_dir = Path("/tmp/hf_snapshot")
    if snap_dir.exists():
        shutil.rmtree(snap_dir)
    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(snap_dir),
        token=False,
    )

    extract_root = Path("/tmp/rc_submission_extract")
    if extract_root.exists():
        shutil.rmtree(extract_root)
    extract_root.mkdir(parents=True)
    tarball_url = f"https://codeload.github.com/{policy_repo}/tar.gz/{policy_ref}"
    with urllib.request.urlopen(tarball_url) as resp:
        raw = resp.read()
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        tf.extractall(extract_root)
    extracted_dirs = [p for p in extract_root.iterdir() if p.is_dir()]
    if len(extracted_dirs) != 1:
        raise RuntimeError(f"Expected 1 extracted repo dir, got: {extracted_dirs}")
    sub_dir = extracted_dirs[0]

    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env.pop("HF_TOKEN", None)
    env.pop("HUGGING_FACE_HUB_TOKEN", None)
    env["PYTHONPATH"] = f"{sub_dir}:{sub_dir / 'rc_sdk'}"
    proc = subprocess.run(
        [sys.executable, str(sub_dir / "scripts" / "selftest.py"), "--weights", str(snap_dir)],
        cwd=str(sub_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    print(proc.stdout)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"selftest.py failed with returncode={proc.returncode}")
    return {
        "policy_repo": f"https://github.com/{policy_repo}",
        "policy_ref": policy_ref,
        "repo_id": repo_id,
        "revision": revision,
        "selftest_returncode": proc.returncode,
        "selftest_stdout": proc.stdout,
    }


@app.local_entrypoint()
def main(
    repo_id: str = "Sahana16/rc-qwen-pi0-weights",
    planner_source: str = "Qwen/Qwen2.5-VL-3B-Instruct",
    actor_source: str = "lerobot/pi0_base",
    tokenizer_source: str = "google/paligemma-3b-pt-224",
    no_upload: bool = False,
) -> None:
    res = package_upload_and_selftest.remote(
        repo_id=repo_id,
        planner_source=planner_source,
        actor_source=actor_source,
        tokenizer_source=tokenizer_source,
        upload=not no_upload,
    )
    print(json.dumps(res, indent=2))
