# Reality Check synthetic demonstrations

M1 covers `m30_tray_lying`. It uses a physical pinch grasp and the
public simulator's success signal. All eight phase labels appear in the slice.

## Run from the repository root

Set `RC_PACK` to the local organisers' pack. It must contain
`engine/rc_engine`. The following commands create the project environment:

```sh
uv venv --python 3.12 synth/.venv
uv pip install --python synth/.venv/bin/python --torch-backend cpu -r synth/requirements.txt
```

The skill, evaluator and recorder run offline after this install.
Use the following settings for the same local recording setup:

```sh
export MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export HF_HOME="$HOME/hackathon/synth_out/.cache/huggingface"
export TMPDIR="$HOME/hackathon/synth_out/.cache/tmp"
mkdir -p "$TMPDIR"
synth/.venv/bin/python -m synth.generate
```

The default uses seeds from 10000 until it accepts 20 episodes.
Each seed gets a checkpoint. An interrupted run reuses complete checkpoints
for that generator revision. The final dataset appears at
`~/hackathon/synth_out/slice` after all shards pass the simulator checks.

## Use the skill with another pose source

Import `SKILLS` from `synth.skills`. Look up the skill ID and pass a
`PoseSource`. Advance the iterator after each waypoint and its settle time.
Each waypoint gives the phase, desired TCP pose, absolute gripper target
and settle steps. The skill queries the held bolt again after lift.

- `part(name)` returns a live part-body pose.
- `seat(part, seat)` returns the desired part-body pose for that seat.
- Each `Pose` uses metres and a body-to-base rotation matrix.
  The origin is the UR base mounting plane.
- `synth.simulator.TruePoses` adapts the public engine. A camera estimator
  can implement both methods and import the skill without the public pack.
- `synth.poses.NoisyPoses` wraps either source. It draws a separate,
  fixed translation and rotation bias per queried object and goal.
  Position error is the vector length in millimetres. Angular error is
  the rotation angle in degrees. Random directions repeat with the seed.

Run the paired benchmark and save its aggregate CSV and per-seed records:

```sh
out="$HOME/hackathon/synth_out/checks"
mkdir -p "$out"
synth/.venv/bin/python -m synth.evaluate --skill m30_tray_lying \
  --seeds 10000-10019 --noise 0 0 --noise 5 5 \
  > "$out/noise.csv" 2> "$out/noise-trials.jsonl"
```

Each CSV row gives successes, attempts, the simulator success rate and the
count that also passes all data filters. Use `--noise` more than once
for a curve. The seed list accepts comma-separated values and closed ranges.

## Load and check the slice

```python
from pathlib import Path
from lerobot.datasets import LeRobotDataset

root = Path.home() / "hackathon/synth_out/slice"
dataset = LeRobotDataset("local/slice", root=root, video_backend="pyav")
sample = dataset[0]
```

Each row contains the pre-action three-view observation. The action's first
six values equal the next measured joints. The seventh is the current gripper
command. The terminal observation supplies the final target. The loader returns
a high-level instruction from the local task table.

Each `sidecars/NNNN/` directory contains the three episode goal JPEGs,
`episode.json` and `frames.jsonl`. Join on `episode_index` and `frame_index`.
Poses use xyz metres followed by wxyz quaternions in the UR base frame.
`gripper_target_base` refers to the waypoint at the `gripperframe` TCP.
Pixel coordinates use the top-left pixel centre as (0, 0). A projection
behind the camera is null. Coordinates outside the image keep their values.

For the proof, save the real v3.0 `meta/info.json` under
`~/hackathon/synth_out/checks/real-v3.0-info.json`, or pass its local
path through `--reference`. Run:

```sh
synth/.venv/bin/python -m synth.verify
```

The verifier checks the entire feature dictionary and every numeric action.
It loads three samples per episode and compares the first RGB sample and
all goal JPEGs with an independent reset. It exports three labelled
left/right/wrist videos under `~/hackathon/synth_out/previews/`.
