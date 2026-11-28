"""Draw public seed conditions with the pack's own engine and no steps."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys


TABLE = Path(__file__).with_name("seed_table.parquet")


def release_hash(release):
    doc = json.dumps(release, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(doc.encode()).hexdigest()


def draw(env, task, seed):
    from rc_engine.tasks.fixture import FIXTURE_ORIGIN, NOMINAL_YAW
    from rc_engine.tasks.tabletop import _yaw_quat
    env._use_variant(env.task_def.variant_index(seed))
    ep, layout = env._draw_episode(seed, "public")
    parts = []
    for name, start in layout.items():
        parts.append({"name": name, "asset": env._parts[name].part.part_id,
                      "state": start.pose, "position_m": start.pos.tolist(),
                      "yaw_rad": start.yaw, "quat_wxyz": start.quat.tolist(),
                      "clutter": False})
    for name, (xy, yaw) in ep.clutter_pose.items():
        part = env._parts[name].part
        parts.append({"name": name, "asset": part.part_id, "state": "lying",
                      "position_m": [*xy.tolist(), part.lying_radius],
                      "yaw_rad": yaw, "quat_wxyz": list(_yaw_quat(yaw)),
                      "clutter": True})
    dx, dy = ep.fixture.x - FIXTURE_ORIGIN[0], ep.fixture.y - FIXTURE_ORIGIN[1]
    distance = math.hypot(dx, dy)
    yaw = math.degrees(ep.fixture.yaw - NOMINAL_YAW)
    main = env.task.goals[0].part
    cameras = {name: {"translation_m": xyz.tolist(),
                      "rotation_vector_rad": rotation.tolist()}
               for name, (xyz, rotation) in ep.camera_offset.items()}
    return {
        "task": task, "seed": seed, "variant": env.variant, "room": ep.room,
        "fixture_xy_m": [ep.fixture.x, ep.fixture.y],
        "fixture_offset_xy_m": [dx, dy], "fixture_offset_m": distance,
        "fixture_yaw_deg": math.degrees(ep.fixture.yaw),
        "fixture_yaw_delta_deg": yaw,
        "offset_bucket": "near" if distance <= 0.025 else "far",
        "yaw_bucket": "small" if abs(yaw) <= 7.5 else "large",
        "main_part": main, "main_state": layout[main].pose, "parts": parts,
        "clutter_count": len(ep.clutter_pose), "instruction": ep.instruction,
        "light_direction": ep.light_dir.tolist(),
        "light_scale_rgb": ep.light_scale.tolist(),
        "ambient": ep.ambient_scale,
        "lighting_bucket": "dim" if ep.ambient_scale < 1 else "bright",
        "table_rgb": ep.table_rgb.tolist(),
        "fixture_rgb": ep.fixture_rgb.tolist(),
        "part_rgb": ep.part_rgb.tolist(), "sky_quarter_turns": ep.sky_turns,
        "camera_shifts": cameras,
    }


def worker():
    from rc_engine.tasks import make_env
    request = json.load(sys.stdin)
    for task in request["tasks"]:
        env = make_env(task)
        for seed in request["seeds"]:
            print(json.dumps(draw(env, task, seed), allow_nan=False))


def build(image):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from common import PUBLIC, SETS, atomic_path, load_json, pack_path
    pack = pack_path()
    seeds = sorted(set().union(*SETS.values()))
    mount = f"type=bind,src={pack}/engine/rc_engine,dst=/app/rc_engine,ro"
    script = f"type=bind,src={Path(__file__).resolve()},dst=/seed_table.py,ro"
    cmd = ["docker", "run", "--pull", "never", "-i", "--rm", "--network",
           "none", "--mount", mount, "--mount", script, "-e", "PYTHONPATH=/app",
           "--entrypoint", "python", image, "-B", "/seed_table.py", "--draw"]
    request = json.dumps({"tasks": PUBLIC, "seeds": seeds})
    raw = subprocess.check_output(cmd, input=request, text=True)
    rows = [json.loads(line) for line in raw.splitlines()]
    expected = {(t, s) for t in PUBLIC for s in seeds}
    received = {(r["task"], r["seed"]) for r in rows}
    if len(rows) != len(expected) or received != expected:
        raise ValueError("The engine returned an incomplete seed table.")
    for row in rows:
        row["seed_sets"] = [k for k, v in SETS.items() if row["seed"] in v]
    release = load_json(pack / "runtime/release.json")
    meta = {"published_from": (pack / "PUBLISHED_FROM").read_text().strip(),
            "release_sha256": release_hash(release)}
    table = pa.Table.from_pylist(rows).replace_schema_metadata(meta)
    with atomic_path(TABLE) as stage:
        pq.write_table(table, stage, compression="zstd")
    print(f"{len(rows)} task/seed rows in {TABLE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="rc-engine:dev")
    parser.add_argument("--draw", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.draw:
        worker()
    else:
        build(args.image)
