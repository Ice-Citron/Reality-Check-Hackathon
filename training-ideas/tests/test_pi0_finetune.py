import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from inference.actors.pi0 import Pi0Actor
from inference.actors.ur12e_limits import endpoint_speeds
from inference.config import load_config
from inference.interfaces import HOME_Q
from scripts.merge_pi05_datasets import numeric_stats
from scripts.train_pi0 import main, plot_curve, start_wandb, wandb_metrics


def test_pi05_normalization_fits_quantiles_to_combined_frames() -> None:
    real = np.zeros((9, 7))
    sim = np.broadcast_to(np.arange(1, 8), (1, 7))
    stats = numeric_stats(np.concatenate([real, sim]))
    assert stats["count"] == [10]
    assert stats["q01"] == [0.0] * 7
    assert stats["q99"] == pytest.approx(sim[0] * 0.91)
    assert stats["mean"] == pytest.approx(sim[0] * 0.10)


def test_pi05_normalization_includes_fixture_frames_in_the_union() -> None:
    real = np.zeros((9, 7))
    tray_sim = np.ones((1, 7))
    fixture_sim = np.full((10, 7), 2.0)
    stats = numeric_stats(np.concatenate([real, tray_sim, fixture_sim]))
    assert stats["count"] == [20]
    assert stats["q50"] == [1.5] * 7
    assert stats["q99"] == [2.0] * 7


def test_finetuned_camera_keys_are_explicit_and_match_checkpoint() -> None:
    actor = Pi0Actor(load_config().actor)
    assert actor.config.camera_keys == {
        "left": "observation.images.base_0_rgb",
        "wrist": "observation.images.left_wrist_0_rgb",
        "right": "observation.images.right_wrist_0_rgb",
    }
    features = dict.fromkeys(reversed(tuple(actor.config.camera_keys.values())))
    actor._validate_camera_keys(features)

    actor.config.camera_keys["right"] = actor.config.camera_keys["wrist"]
    with pytest.raises(ValueError, match="must map each checkpoint image feature exactly once"):
        actor._validate_camera_keys(features)


def test_finetuned_absolute_targets_become_clamped_deltas() -> None:
    actor = Pi0Actor(load_config().actor)
    first = [HOME_Q[0] + 0.08, *HOME_Q[1:], 0.7]
    second = [HOME_Q[0] + 0.08, *HOME_Q[1:], 0.4]

    result = actor._to_schema_actions([first, second])

    assert [action["type"] for action in result.actions] == ["joint_delta", "joint_delta"]
    assert result.actions[0]["values"] == pytest.approx([0.05, 0, 0, 0, 0, 0])
    assert result.actions[1]["values"] == pytest.approx([0.03, 0, 0, 0, 0, 0])
    assert [action["gripper"] for action in result.actions] == [0.7, 0.4]
    assert result.clamped_joints == 1


@pytest.mark.parametrize("action_mode", ("abs_to_delta", "delta_direct"))
def test_pi0_tracks_speed_limited_targets_across_a_chunk(action_mode: str) -> None:
    cfg = load_config().actor
    cfg.action_mode = action_mode
    cfg.max_joint_delta = 0.10
    actor = Pi0Actor(cfg)
    start = np.array(HOME_Q)
    assert max(endpoint_speeds(start + 0.05, np.full(6, 0.05))) > 1.5
    desired = [
        [*(start + 0.05 * (i + 1) if action_mode == "abs_to_delta" else [0.05] * 6), 0.25]
        for i in range(16)
    ]

    chunk = actor._to_schema_actions(desired)

    actual_target = start.copy()
    for action in chunk.actions:
        delta = np.asarray(action["values"])
        assert np.max(np.abs(delta)) <= 0.05
        assert action["gripper"] == 0.25
        actual_target += delta
        assert max(endpoint_speeds(actual_target, delta)) <= 1.5
    assert len(chunk.actions) == 16
    assert chunk.clamped_joints > 0
    assert actor.tracker.target == pytest.approx(actual_target)
    assert np.all(actual_target < start + 0.8)


def test_plot_curve_renders_training_loss(tmp_path: Path) -> None:
    curve = tmp_path / "loss.csv"
    curve.write_text("step,train_loss\n25,1.2\n50,0.8\n")
    output = tmp_path / "loss.png"

    plot_curve(curve, output)

    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_plot_curve_rejects_empty_training_run(tmp_path: Path) -> None:
    curve = tmp_path / "loss.csv"
    curve.write_text("step,train_loss\n")

    with pytest.raises(RuntimeError, match="no training loss measurements"):
        plot_curve(curve, tmp_path / "loss.png")


def test_wandb_starts_only_with_a_key_and_uses_training_metadata(monkeypatch) -> None:
    experiment = object()
    kwargs = {}
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(
        init=lambda **options: kwargs.update(options) or experiment,
        Settings=lambda **options: options,
    ))
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    assert start_wandb("seed-0") is None
    assert not kwargs

    monkeypatch.setenv("WANDB_API_KEY", "test-only")
    monkeypatch.setenv("RC_TRAINING_METADATA", '{"steps": 3000, "batch_size": 8}')
    assert start_wandb("seed-0") is experiment
    assert kwargs["project"] == "rc-pi0-finetune"
    assert kwargs["name"] == "seed-0"
    assert kwargs["config"] == {"steps": 3000, "batch_size": 8}
    assert not kwargs["save_code"]


def test_nonzero_training_rank_does_not_write_loss_artifacts(tmp_path, monkeypatch) -> None:
    calls = []
    monkeypatch.setenv("RANK", "8")
    monkeypatch.setattr(sys, "argv", ["train_pi0.py", str(tmp_path), "--steps=20"])
    monkeypatch.setitem(sys.modules, "lerobot.scripts.lerobot_train", SimpleNamespace(
        main=lambda: calls.append(sys.argv[1:]),
    ))
    monkeypatch.setitem(sys.modules, "lerobot.utils.logging_utils", SimpleNamespace(MetricsTracker=object))

    main()

    assert calls == [["--steps=20"]]
    assert not list(tmp_path.iterdir())


def test_wandb_metrics_preserve_trainer_window_averages() -> None:
    values = {"loss": 0.04, "lr": 2.5e-5, "grad_norm": 1.6, "samples_per_s": 35.0, "gpu_mem_gb": 20.57}
    tracker = SimpleNamespace(metrics={name: SimpleNamespace(avg=value) for name, value in values.items()})
    assert wandb_metrics(tracker) == {f"train_{name}": value for name, value in values.items()}
