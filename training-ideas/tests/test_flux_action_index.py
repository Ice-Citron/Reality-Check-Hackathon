import pytest

from scripts.flux_action_index import assign_split, merged_episode_sources


def test_merge_provenance_requires_original_episode_lengths_and_tasks_in_order():
    originals = {"real": [(80, ("place bolt",))], "sim": [(50, ("place bolt",)), (70, ("turn nut",))]}
    assert merged_episode_sources([*originals["real"], *originals["sim"]], originals) == ["real", "sim", "sim"]
    with pytest.raises(ValueError, match="does not match"):
        merged_episode_sources([*originals["sim"], *originals["real"]], originals)
    with pytest.raises(ValueError, match="does not match"):
        merged_episode_sources([(80, ("turn nut",)), *originals["sim"]], originals)


def test_holdout_is_by_source_and_task_and_preserves_singletons_in_train():
    episodes = [
        {"episode_index": i, "caption": caption, "n_frames": 80 + i}
        for i, caption in enumerate(["bolt"] * 5 + ["nut"] + ["bolt"] * 2)
    ]
    sources = ["real"] * 6 + ["sim"] * 2
    report = assign_split(episodes, sources)
    assert assign_split(list(reversed(episodes)), sources) == report
    assert [(row["source"], row["task"], len(row["train_episodes"]), len(row["val_episodes"])) for row in report] == [
        ("real", "bolt", 4, 1),
        ("real", "nut", 1, 0),
        ("sim", "bolt", 1, 1),
    ]
    train = {i for row in report for i in row["train_episodes"]}
    val = {i for row in report for i in row["val_episodes"]}
    assert not train & val
    assert train | val == set(range(len(episodes)))
    for row in report:
        for split in ("train", "val"):
            assert row[f"{split}_frames"] == sum(episodes[i]["n_frames"] for i in row[f"{split}_episodes"])
            assert all(episodes[i]["split"] == split for i in row[f"{split}_episodes"])
