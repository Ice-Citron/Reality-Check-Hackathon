"""Run with modal run training-ideas/modal_app/flux_action_probe_app.py."""

import json
import os
import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT.parent / "flux-action"
CODE_REF = "aea7863fbbbda1e282fa7bde2054e290bf09b3f8"
MODEL = "black-forest-labs/flux-3-action-base"
REVISION = "d540a6a8034004c43eb81758d2ca6ab645882126"
VOLUME_PATH = f"/flux-action/base/{REVISION}"
RELEASE = json.loads((ROOT / "reality-check-practice/runtime/release.json").read_text())["image"]
POLICY_IMAGE = f"{RELEASE['repository']}@{RELEASE['platform_digests']['linux/amd64']}"

app = modal.App("rc-flux-action-v13-probe")
volume = modal.Volume.from_name("rc-hackathon-data")
download_image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface-hub==1.33.0")
policy_image = modal.Image.from_registry(POLICY_IMAGE).entrypoint([])


def with_probe(image):
    return (
        image.add_local_dir(UPSTREAM / "src/flux_action", "/opt/flux-probe/flux_action")
        .add_local_file(Path(__file__).with_name("flux_action_probe.py"), "/opt/flux-probe/probe.py")
    )


probe_image = with_probe(policy_image)
download_secrets = [modal.Secret.from_dict({"HF_TOKEN": os.environ["HF_TOKEN"]})] if os.environ.get("HF_TOKEN") else []


@app.function(
    image=download_image, volumes={"/store": volume}, timeout=1800, cpu=4, memory=4096,
    secrets=download_secrets, serialized=True,
)
def stage_base() -> None:
    from huggingface_hub import snapshot_download

    destination = Path("/store" + VOLUME_PATH)
    ready = destination / ".staged"
    if not ready.is_file():
        snapshot_download(
            MODEL, revision=REVISION, token=True, local_dir=destination,
            allow_patterns=["flux-3-action-base.safetensors", "video_vae.safetensors", "text_encoder/*",
                            "LICENSE.md", "README.md"],
        )
        for path in [destination, *destination.rglob("*")]:
            if ".cache" not in path.relative_to(destination).parts:
                path.chmod(0o755 if path.is_dir() else 0o644)
        ready.touch(mode=0o644)
        volume.commit()
    print(f"Staged {MODEL}@{REVISION}")


@app.function(
    image=probe_image, gpu="H100", cpu=8, memory=65536, timeout=600,
    volumes={"/weights": volume.with_mount_options(sub_path=VOLUME_PATH, read_only=True)},
    block_network=True, restrict_modal_access=True, single_use_containers=True, serialized=True,
)
def probe_v13() -> None:
    scratch = Path("/scratch")
    scratch.mkdir(exist_ok=True)
    os.chown(scratch, 10001, 10001)
    env = {
        **os.environ, "HOME": str(scratch), "TMPDIR": str(scratch),
        "HF_HOME": str(scratch / "hf"), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "XDG_CACHE_HOME": str(scratch / "cache"), "F3_NATTEN_BACKEND": "flex-fna",
    }
    subprocess.run(
        ["/opt/venv/bin/python", "-B", "-u", "/opt/flux-probe/probe.py"], cwd=scratch, env=env,
        user=10001, group=10001, extra_groups=[], check=True,
    )


@app.local_entrypoint()
def main() -> None:
    if subprocess.check_output(["git", "-C", UPSTREAM, "rev-parse", "HEAD"], text=True).strip() != CODE_REF:
        raise RuntimeError(f"Expected FLUX Action source at {CODE_REF}")
    if subprocess.check_output(["git", "-C", UPSTREAM, "status", "--porcelain", "--", "src"], text=True):
        raise RuntimeError("FLUX Action source has local changes")
    stage_base.remote()
    probe_v13.remote()
