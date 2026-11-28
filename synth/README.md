# Reality Check synthetic demonstrations

M1 covers `m30_tray_lying`. It uses a physical pinch grasp and the
public simulator's success signal. All eight phase labels appear in the slice.

M2 adds seven tray skills, three bores, three hex pockets, six ordered
pairings and the two public tasks. Each JSON filename in `tasks/` is
also its skill ID, without the extension.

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
synth/.venv/bin/python -m synth.generate --skill bolt_to_tray \
  --first-seed 29102 --count 12
```

The generator defaults to M4 and uses ground-truth poses. Each attempted
seed gets a checkpoint. A complete dataset appears under
`~/hackathon/synth_out/m4/<skill>/<first-seed>-n<count>/`.

## M4 randomisation

Each seed selects a tier, a hover offset and a possible recovery move.
The engine draws the task, start state, clutter, room and visual values.
About 30% of seeds use the wider tier. About 15% of all seeds use the
nominal fixture in the real cell. The latter draw selects among existing
real-cell seeds so that the four rooms retain their uniform distribution.

| Factor | Public tier | Wide tier |
| --- | --- | --- |
| Fixture XY / yaw | ±4 cm / ±15° | ±6 cm / ±25° |
| Tripod translation / rotation | ±1.5 cm / ±1.5° | ±3 cm / ±3° |
| Clutter count | Up to 2 | Up to 3 from the task pool |
| Light intensity / ambient | Engine public profile | 0.7–1.3 / 0.8–1.2 |
| Colour temperature / tints | Engine public profile | 4000–7500 K / double tint ranges |
| Part / pad / table friction | Nominal | Independent factors in 0.7–1.3 |
| Part mass and inertia | Nominal | One common factor in 0.7–1.5 |
| Expert speed | 0.8–1.0 | 0.6–1.0 |
| Elevated approach offset | ±2 mm in X and Y | Same XY, ±20 mm in Z |

Physics changes take effect after reset and last one rollout. Every part
shares the drawn mass factor and the drawn part friction factor.
Grasp and insertion targets use the skill's measured poses.
On about 10% of seeds the open gripper moves 8–15 mm sideways at the
first hover. It then returns to the planned hover before descent.

Each episode sidecar records the draw, realised scene and physics factors.
`recovery_requested` records the seed choice. `recovery` records an
executed offset. `recovery_corrected` records completion of the return
command sequence. Per-frame `recovery_step` marks the offset and correction.
These labels are independent of the existing skill regrasp flag.

Replay the example dataset and check its action, frame and camera labels:

```sh
synth/.venv/bin/python -m synth.verify \
  --dataset "$HOME/hackathon/synth_out/m4/bolt_to_tray/29102-n12"
```

The public-only benchmark retains its original motion and simulator profile.
Use `--mode public-only` with the recorder for historical M1/M2 collections.
That mode uses the original `slice/` and `skills/<skill>/` output paths.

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
- `synth.poses.NoisyPoses` draws fresh errors on every part and seat
  request, including repeated requests for the same object. Position
  error is the displacement length in millimetres. Rotation error is
  the angle in degrees. The random directions repeat with the seed.

Run the paired benchmark and save its aggregate CSV and per-seed records:

```sh
out="$HOME/hackathon/synth_out/checks"
mkdir -p "$out"
synth/.venv/bin/python -m synth.evaluate --skill m30_tray_lying \
  --seeds 10000-10019 \
  > "$out/noise.csv" 2> "$out/noise-trials.jsonl"
```

Each CSV row gives successes, attempts, the simulator success rate and the
count that also passes all data filters. The default levels are true poses,
2 mm, 5 mm and 10 mm. Each noisy level uses 10 degrees of rotation error.
Repeat `--noise MM DEG` to supply other levels. The seed list accepts
comma-separated values and closed ranges.

For M2, establish one true-pose success per skill. Tune on the 5 mm /
10 degree condition. Use a separate seed panel to measure all four levels.
A skill needs at least 80% simulator success at 5 mm to pass M2.
For M5, the recorder runs the finished skill with true poses.

The skill holds the arm still while it measures part or seat poses for
fine alignment. Each sample uses a separate control frame. The same
controller accepts true poses, noisy poses, or camera estimates.

Run the full report on a fresh seed panel. The report uses the same
seeds for every noise level and balances goal order and start state.

```sh
synth/.venv/bin/python -m synth.m2_report --first-seed 47000 \
  --output "$HOME/hackathon/synth_out/m2/noisy/panel-47000"
```

`by-skill.csv` gives the numerator, denominator and 5 mm gate.
`by-start-and-order.csv` splits the results by start state and goal order.
`trials.jsonl` retains each simulator result.

## Test a group by start state

```sh
synth/.venv/bin/python -m synth.benchmark --group D --first-seed 16000 --per-state 5
```

The benchmark selects a seed panel from the public spawn weights for
each combination of variant and goal-part start poses. It reports the
actual start states returned by the simulator's layout draw. The simulator
can substitute a lying start when a leaning bolt lacks room. Each trial
ends on simulator completion, skill exhaustion, a failed lift or an
unreachable waypoint. The CSV reports successes, attempts and episodes
that pass all data filters. The JSONL preserves the seed and reason codes.
Both files go under `~/hackathon/synth_out/m2/`.

Each paired JSON has two ordered variants. The first places the bolt
first. The second places the nut first. A different-size bolt is a decoy.
Each bolt size and nut size occurs in two of the six pairings.
To call a variant directly, use `SKILLS[id](poses, variant=index)`.
The public simulator adapter selects the variant for its seed.

For a planner-selected target, call the primitive directly:

```python
from synth.placements import Placement, placement

goal = Placement(name="small_bolt", part="bolt_m16x50", seat="bore_m16")
waypoints = placement(poses, goal, crowded=True)
```

Use the observed object ID for `name` and the kit ID for `part`.
Advance the iterator as each waypoint finishes. The later waypoints
use fresh part estimates. Multi-part scenes use fixture clearance
when choosing a grasp. They allow one new grasp after a missed lift.
The `regrasp` flag marks intermediate staging or recovery waypoints.

The arm controller checks the wrist limit on elevated approach, transport
and retreat moves. If that limit blocks IK, it plans a lift to at least
405 mm above the tabletop and turns the wrist there. It sends the turn
through the ordinary bounded joint-delta interface. The simulator
controls the episode deadline and supplies the success flag.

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
