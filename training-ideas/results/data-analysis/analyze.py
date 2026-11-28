"""Compare the pinned train datasets and public simulator starts."""

import argparse
import io
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


CAMERAS = ("left", "wrist", "right")
LABELS = ("Real 93", "M1 sim expert")
COLORS = ("#2166ac", "#e66101")


def load(root):
    info = json.loads((root / "meta/info.json").read_text())
    frames = pd.read_parquet(root / "data").sort_values(["episode_index", "frame_index"])
    episodes = pd.read_parquet(root / "meta/episodes").sort_values("episode_index")
    tasks = pd.read_parquet(root / "meta/tasks.parquet").reset_index()
    counts = frames.groupby("episode_index").size()
    assert counts.to_dict() == episodes.set_index("episode_index").length.to_dict()
    assert frames.groupby("episode_index").task_index.nunique().eq(1).all()
    assert (len(episodes), len(frames)) == (info["total_episodes"], info["total_frames"])
    state, action = (np.stack(frames[k]) for k in ("observation.state", "action"))
    first = ~frames.episode_index.duplicated().to_numpy()
    last = ~frames.episode_index.duplicated(keep="last").to_numpy()
    assert np.array_equal(last, frames["next.done"].to_numpy())
    assert np.isfinite(state).all() and np.isfinite(action).all()
    return info, frames, episodes, tasks, state, action, first, last


def frame(video, time):
    data = subprocess.check_output(["ffmpeg", "-v", "error", "-ss", f"{time:.6f}", "-i", str(video),
                                   "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-threads", "1", "-"])
    return Image.open(io.BytesIO(data)).convert("RGB")


def image_row(root, ep, midpoint):
    return [
        frame(root / "samples" / f"{cam}.mp4",
              ep[f"videos/observation.images.{cam}/from_timestamp"] + (ep.length // 2 if midpoint else 0) / 20)
        for cam in CAMERAS
    ]


def save(figure, path):
    figure.savefig(path, dpi=135, bbox_inches="tight")
    plt.close(figure)


def plot_frames(rows, path):
    fig, axes = plt.subplots(len(rows), 3, figsize=(10, len(rows) * 2.0), squeeze=False)
    stats = []
    for i, (label, images) in enumerate(rows):
        for j, (ax, camera, image) in enumerate(zip(axes[i], CAMERAS, images)):
            ax.imshow(image)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(camera)
            if j == 0:
                ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=9)
            rgb = np.asarray(image).mean(axis=(0, 1))
            stats.append({"row": label, "camera": camera, "size": list(image.size),
                          "rgb": rgb.round(1).tolist(), "luma": round(float(rgb @ [0.2126, 0.7152, 0.0722]), 1)})
    save(fig, path)
    return stats


def vector_stats(values):
    return {label: func(values, axis=0).tolist() for label, func in
            [("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std)]}


def distribution(datasets, starts, out):
    names = datasets[0][0]["features"]["action"]["names"]
    fig, ax = plt.subplots(figsize=(7, 3.3))
    edges = np.arange(90, 421, 20)
    for label, color, data in zip(LABELS, COLORS, datasets):
        ep = data[2]
        ax.hist(ep.length, bins=edges, histtype="step", linewidth=2, color=color, label=label)
    ax.set(xlabel="Episode length (frames, 20 Hz)", ylabel="Episodes")
    ax.secondary_xaxis("top", functions=(lambda x: x / 20, lambda x: x * 20)).set_xlabel("Seconds")
    ax.legend()
    save(fig, out / "episode_lengths.png")

    fig, axes = plt.subplots(len(names), 2, figsize=(9, 13))
    for i, name in enumerate(names):
        for column, kind in enumerate(("Measured state", "Action target")):
            ax = axes[i, column]
            samples = [data[4 + column][:, i] for data in datasets]
            edges = np.linspace(min(a.min() for a in samples), max(a.max() for a in samples), 49)
            for label, color, values in zip(LABELS, COLORS, samples):
                ax.hist(values, bins=edges, density=True, histtype="step", color=color, label=label)
            ax.set(xlabel=name + (" [rad]" if i < 6 else " [0–1]"))
            ax.set_yticks([])
            if i == 0:
                ax.set_title(kind)
                ax.legend(fontsize=8)
    save(fig, out / "joint_and_gripper_distributions.png")

    fig, axes = plt.subplots(2, 3, figsize=(10, 6))
    sim = np.asarray([x["joints"] for x in starts])
    for i, ax in enumerate(axes.flat):
        stacks = [d[4][mask, i] for d in datasets for mask in (d[6], d[7])] + [sim[:, i]]
        ax.boxplot(stacks, tick_labels=["Real S", "Real E", "M1 S", "M1 E", "Pub S"])
        ax.set_title(names[i])
        ax.set_ylabel("rad")
        ax.tick_params(axis="x", labelrotation=25)
    fig.tight_layout()
    save(fig, out / "start_end_poses.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    summary = {}
    for label, color, data in zip(LABELS, COLORS, datasets):
        info, f, ep, tasks, state, action, first, last = data
        eligible = ~first[1:]
        action_change = np.abs(np.diff(action[:, :6], axis=0)[eligible])
        state_change = np.abs(np.diff(state[:, :6], axis=0)[eligible])
        target_gap = np.abs(action[:, :6] - state[:, :6])
        for values, ax, title in zip((action_change, target_gap), axes,
                                     ("Consecutive action targets", "Current action vs measured state")):
            per_step = np.sort(values.max(axis=1))
            ax.plot(per_step, np.arange(1, len(per_step) + 1) / len(per_step), color=color, label=label)
            ax.axvline(0.05, color="black", linestyle=":")
            ax.set(xlabel="Largest |joint delta| in step (rad)", title=title, xscale="symlog", xlim=(0, None))
        mix = f[["episode_index", "task_index"]].drop_duplicates().groupby("task_index").size()
        summary[label] = {
            "tasks": [(row.task, int(mix[row.task_index]), int((f.task_index == row.task_index).sum()))
                      for row in tasks.itertuples()],
            "length": vector_stats(ep.length.to_numpy()),
            "length_median": float(ep.length.median()),
            "state": vector_stats(state), "action": vector_stats(action),
            "start": vector_stats(state[first]), "end": vector_stats(state[last]),
            "gripper": {name: np.unique(v[:, 6].round(2), return_counts=True)[0:2]
                        for name, v in [("state", state), ("action", action)]},
            "gripper_closed_by_threshold": [float(np.mean(v[:, 6] < .5)) for v in (state, action)],
            "deltas": {key: {"steps": len(v), "fraction_any_joint": float((v.max(axis=1) > .05).mean()),
                             "fraction_per_joint": (v > .05).mean(axis=0).tolist(),
                             "max": float(v.max()), "p95": float(np.quantile(v.max(axis=1), .95))}
                       for key, v in [("state_change", state_change), ("action_change", action_change),
                                      ("target_vs_state", target_gap)]},
            "next_measured_target_match": float(np.isclose(action[:-1][eligible, :6], state[1:][eligible, :6],
                                                         rtol=0, atol=1e-5).all(axis=1).mean()),
        }
    axes[0].set_ylabel("Cumulative fraction of steps")
    axes[1].legend()
    fig.tight_layout()
    save(fig, out / "delta_distributions.png")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("real", "m1", "sim", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    data = [load(root) for root in (args.real, args.m1)]
    sim = json.loads((args.sim / "starts.json").read_text())
    summary = distribution(data, sim, args.output)
    real_ep = data[0][2]
    real_ep = real_ep[np.logical_and.reduce([real_ep[f"videos/observation.images.{cam}/file_index"] == 1
                                           for cam in CAMERAS])]
    mid_rows = []
    start_rows = []
    for task, _, _ in summary[LABELS[0]]["tasks"]:
        ep = next(row for _, row in real_ep.iterrows() if row.tasks[0] == task)
        label = f"Real ep. {ep.episode_index}"
        mid_rows.append((label, image_row(args.real, ep, midpoint=True)))
        start_rows.append((label, image_row(args.real, ep, midpoint=False)))
    m1ep = data[1][2].iloc[0]
    label = f"M1 sim ep. {m1ep.episode_index}"
    mid_rows.append((label, image_row(args.m1, m1ep, midpoint=True)))
    start_rows.append((label, image_row(args.m1, m1ep, midpoint=False)))
    summary["image_stats"] = {"real_vs_m1": plot_frames(mid_rows, args.output / "recorded_cameras.png")}
    for task in ("bolt_to_tray", "bolt_and_nut_to_fixture"):
        sim_rows = [(row["room"], [Image.open(args.sim / row["images"][view]).convert("RGB") for view in CAMERAS])
                    for row in sim if row["task"] == task and row["forced_room"] is None]
        summary["image_stats"][task] = plot_frames([*start_rows, *sim_rows], args.output / f"{task}_cameras.png")
    summary["sim_starts"] = [{k: v for k, v in row.items() if k != "images"} for row in sim]
    (args.output / "measurements.json").write_text(json.dumps(summary, indent=2, default=lambda a: a.tolist()) + "\n")
    print(f"Analyzed {len(data[0][1]):,} real frames, {len(data[1][1]):,} M1 frames and {len(sim)} public starts")


if __name__ == "__main__":
    main()
