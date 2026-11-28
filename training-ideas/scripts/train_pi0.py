"""Run the native LeRobot trainer and write its exact loss windows to CSV and PNG."""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import re
import sys
from pathlib import Path
from typing import Any


def start_wandb(run_id: str) -> Any:
    if not os.environ.get("WANDB_API_KEY"):
        return None
    try:
        import wandb

        return wandb.init(
            project="rc-pi0-finetune", name=run_id,
            config=json.loads(os.environ["RC_TRAINING_METADATA"]), save_code=False,
            settings=wandb.Settings(console="off", disable_git=True, init_timeout=30),
        )
    except Exception as exc:
        print(f"W&B unavailable ({type(exc).__name__}); continuing with volume logging.", file=sys.stderr)
        return None


def plot_curve(curve: Path, output: Path) -> None:
    from matplotlib import pyplot as plt

    with curve.open(newline="") as stream:
        points = [(int(row["step"]), float(row["train_loss"])) for row in csv.DictReader(stream)]
    if not points:
        raise RuntimeError("LeRobot emitted no training loss measurements")
    steps, losses = zip(*points)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(steps, losses, marker="." if len(points) > 1 else "o")
    ax.set(xlabel="Training step", ylabel="Flow-matching loss", title="Policy fine-tuning on Reality Check")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def wandb_metrics(tracker: Any) -> dict[str, float]:
    return {
        f"train_{name}": float(tracker.metrics[name].avg)
        for name in ("loss", "lr", "grad_norm", "samples_per_s", "gpu_mem_gb")
        if name in tracker.metrics
    }


def main() -> None:
    from lerobot.scripts.lerobot_train import main as lerobot_train
    from lerobot.utils.logging_utils import MetricsTracker

    output = Path(sys.argv.pop(1))
    if os.environ.get("RANK", "0") != "0":
        lerobot_train()
        return

    curve = output / "training_curve.csv"
    factory = logging.getLogRecordFactory()
    experiment = start_wandb(output.name)
    wandb_logging = experiment is not None
    if not wandb_logging and os.environ.get("RC_REQUIRE_WANDB") == "1":
        raise RuntimeError("W&B is required for distributed training but initialization failed")
    if experiment is not None:
        if url := getattr(experiment, "url", None):
            print(f"W&B run: {url}", flush=True)
        experiment.define_metric("train_step")
        experiment.define_metric("train_*", step_metric="train_step")
        experiment.define_metric("checkpoint_step", step_metric="train_step")
    with curve.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("step", "train_loss"))

        def record_loss(*args, **kwargs):
            nonlocal wandb_logging
            record = factory(*args, **kwargs)
            values = {}
            if isinstance(record.msg, MetricsTracker) and "loss" in record.msg.metrics:
                loss = float(record.msg.metrics["loss"].avg)
                if not math.isfinite(loss):
                    raise RuntimeError(f"Non-finite training loss at step {record.msg.steps}: {loss}")
                writer.writerow((record.msg.steps, loss))
                stream.flush()
                values = {"train_step": record.msg.steps, **wandb_metrics(record.msg)}
            elif wandb_logging and isinstance(record.msg, str):
                checkpoint = re.fullmatch(r"Checkpoint policy after step (\d+)", record.getMessage())
                if checkpoint:
                    step = int(checkpoint[1])
                    values = {"train_step": step, "checkpoint_step": step}
            if wandb_logging and values:
                try:
                    experiment.log(values)
                except Exception as exc:
                    wandb_logging = False
                    print(f"W&B logging disabled ({type(exc).__name__}).", file=sys.stderr)
            return record

        logging.setLogRecordFactory(record_loss)
        try:
            lerobot_train()
        finally:
            logging.setLogRecordFactory(factory)
            if experiment is not None:
                try:
                    experiment.finish()
                except Exception as exc:
                    print(f"W&B sync did not finish ({type(exc).__name__}).", file=sys.stderr)
    plot_curve(curve, output / "training_curve.png")


if __name__ == "__main__":
    main()
