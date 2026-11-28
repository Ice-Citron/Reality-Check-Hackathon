# Public engine and recording contract

## Load a task

Set `RC_PACK` to the public pack checkout and put its `engine`
directory on the import path. Read a local task JSON object, then call
`TableTask.from_json(doc, default_visibility="public")` and
`TabletopEnv(task)`. Call `configure_episode("three_view", None)` then
`reset(seed, {"profile": "public"})`. The first slice uses the bolt
variant of the public tray task with the start pose fixed to lying.
The public engine also accepts external JSON files through `packs.load_packs`.

## Camera streams and actions

- `reset` returns `RawObs`. Each `step` returns the next `RawObs` in
  `StepResult.obs`. The three RGB arrays have shape 360 × 640 × 3.
- `_capture_episode_goal` uses a separate scene state with the same
  fixture, room, clutter and lights. It seats the targets and parks the arm.
  `env.spec.episode_goal` caches its three views for the whole episode.
- `schema.encode_policy_images(raw.images, 90)` and
  `env.spec.episode_goal.jpeg(90)` give the default policy JPEGs.
  Decode those live JPEGs before H.264 compression. Save the goal JPEGs once.
- The UR12e starts at `HOME_Q` with an open Robotiq 2F-140.
  The servo tracks an accumulated target with ten physics steps per 20 Hz action.
  The joint increment limit is 0.05 rad. TCP and elbow speed also have limits.
- Record current measured joints, velocity and aperture. Record next measured
  joints and the current absolute aperture command as the action.
  The last row uses the terminal observation for its target.
- The real v3.0 dataset uses H.264, yuv420p, GOP 2, CRF 18 and 20 fps.
  Its three real task labels are skill IDs. Synthetic instructions come
  from the public phrasing pool as requested.

## Parts, seats and success

The manifest lists seven target parts and six clutter parts. Part density
is 680 kg/m³. Part friction is (1.2, 0.04, 0.001).
Every target can use the tray. Intended direct fixture goals are:

| Part | Seat |
| --- | --- |
| M16, M24, M30 bolts | 20, 28, 35 mm bores, respectively |
| M24, M30, M36 nuts | 41, 51, 60 mm pockets, respectively |
| M33 washer | Flat over any of the three bores |

The washer's 60 mm outside diameter clears all three chamfered mouths.
The checker measures tilt, height and centring. The washer rests on the
fixture top. The public schema also supports stacks with compatible bolts.
The requested skill groups assign only the tray to the washer.

`_check_fit` tests geometry. It admits the M24 bolt in the M30 bore
and smaller nuts in larger pockets. A task scores its declared seat.
Use the requested size matches. A forbidden decoy placement invalidates
the result. The simulator requires six consecutive successful evaluations.
`StepResult.success` ends a judged run. Stop the slice on that transition.

## Realised scene

After reset, `env.episode` contains a `variation.Episode` instance.
It holds the fixture pose, room, instruction, active clutter, light direction
and RGB scale, ambient scale, tints, side camera offsets and sky turns.
Read actual settled part poses separately. The draw stores the combined
light scale. Separate Kelvin and intensity require replay of the visual
random stream. The public profile includes four rooms and up to two clutter
parts. The nominal profile has different visuals. A future nominal-fixture
subset must preserve its other random draws.

## Reusable skills and noise evaluation

All skills take a `PoseSource` with part and goal-seat queries. Both
return the target body pose in robot base coordinates. Use metres and
document quaternion order. `TruePoses` adapts `part_pose` (matrix) and
`seated_pose` (wxyz). `NoisyPoses` wraps a source. A later camera estimator
can implement the same interface. Skills receive no live simulator object.

The motion controller uses damped least squares on MuJoCo site Jacobians
in a separate kinematics state. The recorder and evaluator own the simulator.
Keep all skill calls offline. Run the same seed list at each pose noise level.
Report attempted episodes, simulator successes and success rate with noise
units. Include the zero-noise baseline. Keep true labels independent of noise.

## Sources

- Public pack modules: `tasks/tabletop.py`, `tasks/variation.py`,
  `tasks/rooms.py`, `tasks/fixture.py`, `cameras.py`, `embodiment.py`,
  `schema.py`, `episode.py`, `score.py`, `packs.py`.
- Public task, fixture, variation and fastener assets. Contest rules and API.
- [Real dataset card](https://huggingface.co/datasets/w3joe/reality-check-dataset/blob/v3.0/README.md)
  and [v3.0 features](https://huggingface.co/datasets/w3joe/reality-check-dataset/blob/v3.0/meta/info.json).
- [Planner prompt](https://github.com/Sahanave/rc-qwen-pi0-policy/blob/main/configs/prompts/qwen_planner_v1.txt).
