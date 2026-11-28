"""Paths, fixed seed sets and the local episode archive."""

import contextlib
import fcntl
import json
import os
from pathlib import Path
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq


OUT = Path.home() / "hackathon/eval_out"
PUBLIC = ("bolt_to_tray", "bolt_and_nut_to_fixture")
SETS = {
    "screening": range(100, 120),
    "full": range(100, 180),
    "holdout": range(1000, 1040),
    "hunt_pool": range(2000, 4000),
}


def pack_path():
    if not os.environ.get("RC_PACK"):
        raise ValueError("Set RC_PACK to the installed organisers' pack.")
    return Path(os.environ["RC_PACK"]).expanduser().resolve(strict=True)


def load_json(path):
    return json.loads(path.read_text())


@contextlib.contextmanager
def atomic_path(path):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        stage = Path(tmp.name)
    try:
        yield stage
        stage.replace(path)
    finally:
        stage.unlink(missing_ok=True)


def save_json(path, value):
    with atomic_path(path) as stage:
        stage.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


@contextlib.contextmanager
def lock(path, *, wait=True):
    with path.open("a") as handle:
        flags = fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB)
        try:
            fcntl.flock(handle, flags)
        except BlockingIOError:
            raise ValueError(f"Another evaluation holds {path.name}") from None
        yield


def register_holdout(meta):
    path = OUT / "holdout_uses.json"
    with lock(OUT / ".holdout.lock"):
        data = load_json(path) if path.exists() else {"count": 0, "uses": []}
        data["uses"].append({k: meta[k] for k in (
            "run_id", "start_time", "tasks", "pose_source", "label")})
        data["count"] = len(data["uses"])
        save_json(path, data)


def index_episodes(meta, rows):
    """Append once per run. Arrow maps retain arbitrary joint names."""
    if not rows:
        return
    string, integer, number = pa.string(), pa.int64(), pa.float64()
    counts = pa.map_(string, integer)
    fields = {
        "run_id": string, "seed_set": string, "pose_source": string,
        "label": string, "task": string, "seed": integer,
        "success": pa.bool_(), "score": number, "steps": integer,
        "quality": number, "quality_limit": string, "end_reason": string,
        "failure_code": string, "clamps": pa.map_(string, counts),
        "held": counts, "safety_peaks": pa.map_(string, number),
        "act": pa.struct([("calls", integer), ("total_s", number),
                          ("p50_ms", number), ("p95_ms", number)]),
    }
    tags = {k: meta[k] for k in ("run_id", "seed_set", "pose_source", "label")}
    records = [{**row, **tags} for row in rows]
    extras = set().union(*(row.keys() for row in records)) - fields.keys()
    for name in sorted(extras):
        fields[name] = pa.array([r.get(name) for r in records]).type
    schema = pa.schema(list(fields.items()))
    batch = pa.Table.from_pylist(records, schema=schema)
    path = OUT / "episodes.parquet"
    with lock(OUT / ".episodes.lock"):
        if path.exists():
            old = pq.read_table(path)
            if meta["run_id"] in old["run_id"].unique().to_pylist():
                return
            batch = pa.concat_tables([old, batch], promote_options="default")
        with atomic_path(path) as stage:
            pq.write_table(batch, stage, compression="zstd")
