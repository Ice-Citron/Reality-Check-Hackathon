"""Build the UR12e FLUX index and fit normalization on the train split only."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

CAMERAS = {
    "wrist": "observation.images.wrist",
    "left": "observation.images.left",
    "right": "observation.images.right",
}
SOURCES = {
    "real": ("w3joe/reality-check-dataset", "2eb5cd598faf0d3289081b6f3a0e5fbc12bc406f"),
    "m1": ("RA-1-618/reality-check-m1-bolt-to-tray", "6875d8a301bb6b57b45e6da31400fda6593283cf"),
    "fixture": ("RA-1-618/reality-check-public-task2-fixture", "508e2f681faf887bb3fbe6b373f6a8743482a52a"),
}
MERGED = "-".join(revision[:12] for _, revision in SOURCES.values())
SEED = 42
CHUNK_SIZE = 16


def episode_signatures(root):
    import pyarrow.parquet as pq

    rows = [
        row
        for path in sorted((root / "meta/episodes").rglob("*.parquet"))
        for row in pq.read_table(path, columns=["episode_index", "length", "tasks"]).to_pylist()
    ]
    rows.sort(key=lambda row: row["episode_index"])
    if not rows or [row["episode_index"] for row in rows] != list(range(len(rows))):
        raise ValueError(f"Expected contiguous episode indices in {root}")
    return [(row["length"], tuple(sorted(row["tasks"]))) for row in rows]


def merged_episode_sources(merged, originals):
    stitched = [item for episodes in originals.values() for item in episodes]
    if merged != stitched:
        raise ValueError("Merged episode length/task metadata does not match the pinned sources in order")
    return [source for source, episodes in originals.items() for _ in episodes]


def assign_split(episodes, sources):
    groups = defaultdict(list)
    for episode in episodes:
        source = sources[episode["episode_index"]]
        groups[source, episode["caption"]].append(episode)
    report = []
    for (source, task), group in sorted(groups.items()):
        ordered = sorted(group, key=lambda episode: hashlib.sha256(
            f'{SEED}:{source}:{episode["episode_index"]}'.encode()
        ).digest())
        count = min(len(group) - 1, max(1, round(0.2 * len(group))))
        for i, episode in enumerate(ordered):
            episode["split"] = "val" if i < count else "train"
        report.append({
            "source": source,
            "task": task,
            "train_episodes": sorted(e["episode_index"] for e in group if e["split"] == "train"),
            "val_episodes": sorted(e["episode_index"] for e in group if e["split"] == "val"),
            "train_frames": sum(e["n_frames"] for e in group if e["split"] == "train"),
            "val_frames": sum(e["n_frames"] for e in group if e["split"] == "val"),
        })
    return report


def build_index(dataset_dir, output):
    from flux_action.data.lerobot import index

    source_root = dataset_dir / MERGED
    sources = merged_episode_sources(
        episode_signatures(source_root),
        {name: episode_signatures(dataset_dir / revision) for name, (_, revision) in SOURCES.items()},
    )
    manifest = index.build_manifest(source_root, CAMERAS, chunk_size=CHUNK_SIZE,
                                    dataset_id="reality-check/local-real93-m1-fix", only_available=True)
    if (manifest["state_dim"], manifest["action_dim"], manifest["fps"]) != (7, 7, 20):
        raise ValueError("Expected 7-D state/action at 20 Hz")
    if len(manifest["episodes"]) != len(sources) or manifest["total_frames"] != 50352:
        raise ValueError(f"Merged episodes unavailable or ineligible: {manifest['counts']}")
    rows_path = output / index.ROWS_FILENAME
    result = index.build_rows(source_root, manifest, rows_path)
    if result["rejected"]:
        raise ValueError(f"Invalid episodes: {result['rejected']}")
    split = assign_split(manifest["episodes"], sources)
    training = [e for e in manifest["episodes"] if e["split"] == "train"]
    rows = index.open_rows(rows_path, manifest["total_frames"], manifest["rows"]["width"])
    stats = index.build_statistics({**manifest, "episodes": training}, rows,
                                   action_parameterization="absolute", absolute_action_dims=())
    counts = Counter((sources[e["episode_index"]], e["split"]) for e in manifest["episodes"])
    summary = {
        source: {fold: counts[source, fold] for fold in ("train", "val")}
        for source in SOURCES
    }
    if any(not all(folds.values()) for folds in summary.values()):
        raise ValueError(f"Every source must have both train and validation episodes: {summary}")
    manifest["counts"].update(train_episodes=len(training), val_episodes=len(sources) - len(training))
    index.write_statistics(stats, output / index.STATISTICS_FILENAME)
    index.write_manifest(manifest, output / "manifest.json")
    provenance = {
        "seed": SEED, "sources": SOURCES, "episodes_by_source": summary,
        "normalization_episodes": stats["episodes"], "normalization_frames": stats["frames"],
        "groups": split,
    }
    (output / "split.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"FLUX INDEX PASS: {len(sources)} episodes; {summary}; train-only stats on {stats['frames']} frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build_index(args.dataset_dir, args.output)
