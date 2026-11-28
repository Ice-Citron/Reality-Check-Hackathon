"""Unit and schema v3 contract tests for the config-driven planner + actor pipeline."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import pytest

from inference.actors.mock import MockActor
from inference.config import ActorConfig, LoggingConfig, PipelineConfig, PlannerConfig, load_config
from inference.interfaces import HOME_Q, JOINT_TARGET_LIMITS, MAX_JOINT_DELTA, ActorResult, PlanResult, TargetTracker
from inference.pipeline import DualSystemPolicy
from inference.planners.qwen_vl import parse_planner_json
from inference.validation import InputValidationError, validate_observation

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SAMPLE_DIR = next(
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


def _sample_obs(step: int = 0, episode_id: str = "test-ep", gripper: float = 0.9968) -> dict[str, Any]:
    def _b64(name: str) -> str:
        return base64.b64encode((SAMPLE_DIR / f"{name}.jpg").read_bytes()).decode("ascii")

    return {
        "schema_version": 3,
        "episode_id": episode_id,
        "step": step,
        "task_id": "bolt_to_tray",
        "instruction": "Pick up the bolt and place it in the tray.",
        "images": {"wrist": _b64("wrist"), "left": _b64("left"), "right": _b64("right")},
        "goal": {"wrist": _b64("goal-wrist"), "left": _b64("goal-left"), "right": _b64("goal-right")},
        "proprio": {
            "joint_pos": list(HOME_Q),
            "joint_vel": [0.0] * 6,
            "gripper": gripper,
            "ee_pos": [0.5254, -0.0664, 0.3974],
            "ee_quat": [-0.00399741, 0.00645401, 0.99997064, -0.0010422],
        },
    }


def test_default_yaml_config_and_prompt_load(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RC_DISABLE_PLANNER", raising=False)
    cfg = load_config()
    assert cfg.planner.type == "qwen_vl"
    assert not cfg.planner.disabled
    assert cfg.planner.attn_implementation == "sdpa"
    assert cfg.actor.type == "lerobot_pi0"
    assert cfg.actor.chunk_size == 16
    prompt = cfg.planner.resolve_prompt(base_dir=cfg.base_dir)
    assert "UR12e" in prompt and "actor_instruction" in prompt


def test_parse_planner_json_strict_and_fenced_and_fallback() -> None:
    fenced = '```json\n{"scene_summary":"ok","plan":[{"id":0}],"current_step_index":0,"current_step_status":"in_progress","actor_instruction":"pick smaller bolt"}\n```'
    res = parse_planner_json(fenced, fallback_instruction="fallback")
    assert res.parse_error is None
    assert res.actor_instruction == "pick smaller bolt"
    assert res.current_step_status == "in_progress"

    bad = parse_planner_json("not valid json at all", fallback_instruction="fallback instr")
    assert bad.parse_error is not None
    assert bad.actor_instruction == "fallback instr"


def test_target_tracker_clamps_steps_and_elbow_limit() -> None:
    tracker = TargetTracker(max_joint_delta=MAX_JOINT_DELTA)
    act, clamped = tracker.apply_delta([0.2, -0.2, 0.0, 0.0, 0.0, 0.0], gripper=1.5)
    assert act["values"][0] == pytest.approx(0.05)
    assert act["values"][1] == pytest.approx(-0.05)
    assert act["gripper"] == pytest.approx(1.0)
    assert clamped == 2

    # Push elbow past -160 deg limit (-2.7925 rad) from HOME_Q[2] = -2.076 rad.
    for _ in range(30):
        tracker.apply_delta([0.0, 0.0, -0.05, 0.0, 0.0, 0.0], gripper=0.5)
    assert tracker.target[2] >= -JOINT_TARGET_LIMITS[2] - 1e-9


def test_dual_system_policy_chunking_replan_and_telemetry(tmp_path: Path) -> None:
    committed = {"count": 0}
    cfg = PipelineConfig(
        planner=PlannerConfig(type="noop", model_path="noop", replan_every_chunks=2),
        actor=ActorConfig(type="mock", model_path="mock", chunk_size=16),
        logging=LoggingConfig(
            enabled=True,
            run_id="unit_test_run",
            log_dir=str(tmp_path),
            save_images=True,
            sync_cuda_for_timing=False,
        ),
    )
    policy = DualSystemPolicy(config=cfg, commit_fn=lambda: committed.__setitem__("count", committed["count"] + 1))
    policy.load()

    # Step 0 -> planner + actor
    r0 = policy.act(_sample_obs(step=0, episode_id="ep1"))
    assert r0["type"] == "action_chunk"
    assert r0["chunk_len"] == 16
    assert len(r0["actions"]) == 16
    for a in r0["actions"]:
        assert a["type"] == "joint_delta"
        assert len(a["values"]) == 6
        assert all(-MAX_JOINT_DELTA <= v <= MAX_JOINT_DELTA for v in a["values"])
        assert 0.0 <= a["gripper"] <= 1.0

    # Memoization: identical (episode_id, step) returns identical response without extra logs.
    assert policy.act(_sample_obs(step=0, episode_id="ep1")) == r0

    # Step 16 -> actor only (replan_every_chunks=2)
    r1 = policy.act(_sample_obs(step=16, episode_id="ep1"))
    assert r1["type"] == "action_chunk"

    # Step 32 -> replan triggers (2 chunks since last plan) + actor
    policy.act(_sample_obs(step=32, episode_id="ep1"))
    policy.flush_logs()

    assert committed["count"] == 1
    log_file = tmp_path / "unit_test_run" / "ep1.jsonl"
    assert log_file.is_file()
    records = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    components = [r["component"] for r in records]
    assert components == ["planner", "actor", "actor", "planner", "actor"]
    for rec in records:
        assert "latency_ms" in rec and "episode_act_cumulative_s" in rec["latency_ms"]
        assert "memory_mb" in rec and "combined_cpu_plus_gpu_peak" in rec["memory_mb"]
        assert rec["inputs"]["image_refs"]
        assert rec["inputs"]["obs_spec"]["schema_version"] == 3


@pytest.mark.parametrize(
    ("status", "change_gripper", "next_plan_chunk"),
    [("done", False, 8), ("retry", False, 8), ("in_progress", True, 8), ("in_progress", False, 12)],
)
def test_replan_cooldown_applies_to_all_triggers(
    monkeypatch: pytest.MonkeyPatch, status: str, change_gripper: bool, next_plan_chunk: int
) -> None:
    cfg = PipelineConfig(
        planner=PlannerConfig(type="noop", min_replan_interval_chunks=8, replan_every_chunks=12),
        actor=ActorConfig(type="mock"),
        logging=LoggingConfig(enabled=False, sync_cuda_for_timing=False),
    )
    policy = DualSystemPolicy(config=cfg)
    calls: list[tuple[str, int]] = []

    def plan(obs: dict[str, Any], previous: PlanResult | None) -> PlanResult:
        calls.append((obs["episode_id"], obs["step"]))
        return PlanResult(actor_instruction=obs["instruction"], current_step_status=status)

    monkeypatch.setattr(policy.planner, "plan", plan)
    policy.load()
    for chunk in range(next_plan_chunk + 1):
        gripper = float(chunk % 2 == 0) if chunk < 8 else float(change_gripper)
        obs = _sample_obs(step=chunk * 16, gripper=gripper)
        assert policy.act(obs)["chunk_len"] == 16

    assert calls == [("test-ep", 0), ("test-ep", next_plan_chunk * 16)]
    policy.act(_sample_obs(episode_id="next-ep"))
    assert calls[-1] == ("next-ep", 0)


@pytest.mark.parametrize("enable_via_env", [False, True])
def test_actor_only_passes_task_instruction_without_constructing_planner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enable_via_env: bool
) -> None:
    config_file = tmp_path / "pipeline.yaml"
    disabled = "false" if enable_via_env else "true"
    config_file.write_text(
        f"planner: {{disabled: {disabled}, prompt_file: missing.txt}}\n"
        "actor: {type: mock}\n"
        "logging: {enabled: false, sync_cuda_for_timing: false}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("RC_DISABLE_PLANNER", "1" if enable_via_env else "0")
    instructions: list[str] = []
    predict_chunk = MockActor.predict_chunk

    def capture_instruction(actor: MockActor, obs: dict[str, Any], instruction: str) -> ActorResult:
        instructions.append(instruction)
        return predict_chunk(actor, obs, instruction)

    monkeypatch.setattr(MockActor, "predict_chunk", capture_instruction)
    policy = DualSystemPolicy(config_file)
    assert policy.planner is None
    policy.load()
    obs = _sample_obs()
    del obs["goal"]
    assert policy.act(obs)["chunk_len"] == 16
    assert policy.act({**obs, "step": 16})["chunk_len"] == 16
    other = {**obs, "episode_id": "new-episode", "instruction": "Put the nut on the fixture."}
    assert policy.act(other)["chunk_len"] == 16
    assert instructions == [obs["instruction"], obs["instruction"], other["instruction"]]


def test_observation_validation_catches_bad_schema_views_and_types() -> None:
    good = _sample_obs()
    spec = validate_observation(good, required_views=("wrist", "left", "right"), require_goal_views=("left", "right"))
    assert spec["joint_pos_len"] == 6

    bad_schema = _sample_obs()
    bad_schema["schema_version"] = 2
    with pytest.raises(InputValidationError, match="schema_version"):
        validate_observation(bad_schema)

    missing_view = _sample_obs()
    del missing_view["images"]["wrist"]
    with pytest.raises(InputValidationError, match="wrist"):
        validate_observation(missing_view, required_views=("wrist", "left", "right"))

    bad_proprio = _sample_obs()
    bad_proprio["proprio"]["joint_pos"] = [0.0] * 5
    bad_proprio["proprio"]["gripper"] = 1.5
    with pytest.raises(InputValidationError, match="joint_pos"):
        validate_observation(bad_proprio)

