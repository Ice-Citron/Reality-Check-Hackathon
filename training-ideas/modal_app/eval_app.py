"""Modal GPU app for running Qwen VLM planner + pi0 actor with full telemetry logging.

Usage (from repo root on sahana-branch):
    modal run training-ideas/modal_app/eval_app.py --run-id smoke_test
    modal run training-ideas/modal_app/eval_app.py --config configs/pipeline.yaml --num-steps 3
"""

from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TRAINING_IDEAS_DIR = REPO_ROOT / "training-ideas"
SAMPLE_OBS_DIR = next(
    (
        p
        for p in (
            REPO_ROOT / "scripts" / "sample_obs",
            REPO_ROOT / "reality-check-practice" / "starter" / "scripts" / "sample_obs",
        )
        if p.is_dir()
    ),
    REPO_ROOT / "scripts" / "sample_obs",
)
RC_SDK_DIR = next(
    (
        p
        for p in (
            REPO_ROOT / "rc_sdk",
            REPO_ROOT / "reality-check-practice" / "starter" / "rc_sdk",
        )
        if p.is_dir()
    ),
    REPO_ROOT / "rc_sdk",
)

APP_NAME = "rc-qwen-pi0-pipeline"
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
            "PYTHONPATH": "/app/training-ideas:/app/rc_sdk",
        }
    )
    .add_local_dir(str(TRAINING_IDEAS_DIR), remote_path="/app/training-ideas")
    .add_local_dir(str(SAMPLE_OBS_DIR), remote_path="/app/sample_obs")
    .add_local_dir(str(RC_SDK_DIR), remote_path="/app/rc_sdk")
)

app = modal.App(APP_NAME, image=image)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _load_sample_obs(sample_dir: Path, step: int = 0, episode_id: str = "modal-smoke") -> dict[str, Any]:
    def _b64(name: str) -> str:
        return base64.b64encode((sample_dir / f"{name}.jpg").read_bytes()).decode("ascii")

    return {
        "schema_version": 3,
        "episode_id": episode_id,
        "step": step,
        "task_id": "bolt_to_tray",
        "instruction": "Pick up the bolt and place it in the tray.",
        "images": {
            "wrist": _b64("wrist"),
            "left": _b64("left"),
            "right": _b64("right"),
        },
        "goal": {
            "wrist": _b64("goal-wrist"),
            "left": _b64("goal-left"),
            "right": _b64("goal-right"),
        },
        "proprio": {
            "joint_pos": [-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307],
            "joint_vel": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "gripper": 0.9968,
            "ee_pos": [0.5254, -0.0664, 0.3974],
            "ee_quat": [-0.00399741, 0.00645401, 0.99997064, -0.0010422],
        },
    }


_gpu_env = os.environ.get("RC_MODAL_GPU", "A100-80GB").strip()
DEFAULT_GPU: str | None = None if _gpu_env.lower() in {"", "none", "cpu"} else _gpu_env


@app.function(
    gpu=DEFAULT_GPU,
    timeout=1800,
    volumes={"/vol": volume},
    secrets=[modal.Secret.from_name(HF_SECRET_NAME)],
)
def benchmark_sample_obs(
    config_rel_path: str = "configs/pipeline.yaml",
    run_id: str | None = None,
    num_calls: int = 2,
    planner_override: str | None = None,
    actor_override: str | None = None,
) -> dict[str, Any]:
    """Load DualSystemPolicy on a Modal A100-80GB, run sample_obs calls, and persist JSONL logs."""
    sys.path.insert(0, "/app/training-ideas")
    sys.path.insert(0, "/app/rc_sdk")

    from inference.config import load_config
    from inference.pipeline import DualSystemPolicy

    cfg = load_config(Path("/app/training-ideas") / config_rel_path)
    cfg.logging.enabled = True
    cfg.logging.log_dir = "/vol/logs"
    if run_id:
        cfg.logging.run_id = run_id
    if planner_override:
        cfg.planner.type = planner_override
        if planner_override == "noop":
            cfg.planner.model_path = "noop"
    if actor_override:
        cfg.actor.type = actor_override
        if actor_override == "mock":
            cfg.actor.model_path = "mock"

    policy = DualSystemPolicy(config=cfg, commit_fn=volume.commit)
    policy.load()

    episode_id = f"{cfg.logging.run_id}-ep0"
    responses: list[dict[str, Any]] = []
    step = 0
    for _ in range(num_calls):
        obs = _load_sample_obs(Path("/app/sample_obs"), step=step, episode_id=episode_id)
        resp = policy.act(obs)
        responses.append({"step": step, "type": resp["type"], "chunk_len": resp.get("chunk_len", 1)})
        step += int(resp.get("chunk_len", 1))

    policy.flush_logs()

    log_path = Path(cfg.logging.log_dir) / cfg.logging.run_id / f"{episode_id}.jsonl"
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {
        "run_id": cfg.logging.run_id,
        "log_path_on_volume": str(log_path),
        "num_records": len(records),
        "responses": responses,
        "records_summary": [
            {
                "step": r["step"],
                "component": r["component"],
                "model": r["model"],
                "sub_instruction": r["inputs"]["sub_instruction"],
                "latency_ms": r["latency_ms"],
                "memory_mb": r["memory_mb"],
            }
            for r in records
        ],
    }


@app.local_entrypoint()
def main(
    config: str = "configs/pipeline.yaml",
    run_id: str = "qwen_pi0_smoke",
    num_calls: int = 2,
    planner_override: str = "",
    actor_override: str = "",
) -> None:
    result = benchmark_sample_obs.remote(
        config_rel_path=config,
        run_id=run_id,
        num_calls=num_calls,
        planner_override=planner_override or None,
        actor_override=actor_override or None,
    )
    print(json.dumps(result, indent=2))
