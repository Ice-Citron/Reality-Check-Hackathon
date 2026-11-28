"""Run the native LeRobot trainer and write its exact loss windows to CSV and PNG."""

from __future__ import annotations

import csv
import json
import logging
import math
import os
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
    ax.set(xlabel="Training step", ylabel="Flow-matching loss", title="pi0 fine-tuning on Reality Check")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main() -> None:
    from lerobot.scripts.lerobot_train import main as lerobot_train
    from lerobot.utils.logging_utils import MetricsTracker

    output = Path(sys.argv.pop(1))
    curve = output / "training_curve.csv"
    factory = logging.getLogRecordFactory()
    experiment = start_wandb(output.name)
    wandb_logging = experiment is not None
    with curve.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("step", "train_loss"))

        def record_loss(*args, **kwargs):
            nonlocal wandb_logging
            record = factory(*args, **kwargs)
            if isinstance(record.msg, MetricsTracker) and "loss" in record.msg.metrics:
                loss = float(record.msg.metrics["loss"].avg)
                if not math.isfinite(loss):
                    raise RuntimeError(f"Non-finite training loss at step {record.msg.steps}: {loss}")
                writer.writerow((record.msg.steps, loss))
                stream.flush()
                if wandb_logging:
                    try:
                        experiment.log({"train_loss": loss}, step=record.msg.steps)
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
