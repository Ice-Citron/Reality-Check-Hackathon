"""Export the start observations sent to policies in the public practice matrix."""

import argparse
import base64
import json
from pathlib import Path

from rc_engine.schema import encode_obs
from rc_engine.tasks import builtin_catalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    catalog = builtin_catalog()
    for task in ("bolt_to_tray", "bolt_and_nut_to_fixture"):
        env = catalog.make(task)
        try:
            for room in (None, "real_cell"):
                for seed in range(4):
                    raw = env.reset(seed, {"room": room} if room else None)
                    obs = encode_obs(env.spec, 0, raw, 80)
                    stem = f"{task}-{room or 'draw'}-{seed}"
                    images = {}
                    for camera, image in obs["images"].items():
                        filename = f"{stem}-{camera}.jpg"
                        (args.output / filename).write_bytes(base64.b64decode(image))
                        images[camera] = filename
                    rows.append({
                        "task": task, "seed": seed, "forced_room": room,
                        "room": env.episode.room, "instruction": obs["instruction"],
                        "joints": obs["proprio"]["joint_pos"], "gripper": obs["proprio"]["gripper"],
                        "images": images,
                        "part_xy": {p.name: list(env.part_pose(p.name)[0][:2]) for p in env.task.parts},
                    })
        finally:
            env.close()
    (args.output / "starts.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Captured {len(rows)} simulator start observations")


if __name__ == "__main__":
    main()
