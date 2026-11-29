# Public simulator and pose labels

## Cameras and timing

Set `RC_PACK` to the public practice pack. Add its `engine` directory to
the Python path. Use `MUJOCO_GL=egl` and `PYTHONDONTWRITEBYTECODE=1`.
Load a public task with `TableTask.from_json`. Call
`env.configure_episode("three_view", None)` then
`env.reset(seed, {"profile": "public"})`. Each live RGB array has shape
`(360, 640, 3)`. The HTTP interface uses base64 JPEGs at default quality 90.
It also supplies three episode goal images, an instruction and proprioception.

On the RTX 5070 Laptop, `bolt_m16x50_to_bore_m16` took 297.4 ms at the first
reset. The next five resets took 13.5–30.7 ms, median 30.0 ms.
Seeds were 20000–20005. Timing includes all three current views and the
engine's goal capture. It excludes JPEG compression and file writes.
The dataset captures only the final live views after any scene edits.

## Frames

MuJoCo world z is zero on the table. Subtract `cell.BASE_Z = 0.187` from
world z to express points in UR base coordinates. The observation already
applies this offset to the palm. Palm quaternions use wxyz order.

Read each optical centre from `data.cam_xpos[id]`. Multiply
`data.cam_xmat[id].reshape(3,3)` on the right by `diag(1,-1,-1)`.
The columns then map OpenCV right, down and forward to world axes.
Use `f = 180 / tan(fovy / 2)` with the vertical field of view in radians.
Use pixel centres (319.5, 179.5), square pixels and zero distortion.
The side views have 54.9° vertical FOV. The wrist has 61.1°.

The wrist optical centre in the reported palm frame is
`(-0.1103, 0.0140, -0.0665)` m. These values came from the compiled model.
Use the palm site's transposed rotation to express the centre offset
and optical basis in palm coordinates. The optical-to-palm rotation is

```text
[ 0.0,  0.9238808145, 0.3826803374]
[-1.0,  0.0,          0.0         ]
[ 0.0, -0.3826803374, 0.9238808145]
```

Compose this transform with the reported palm pose for each observation.
The XML mount origin and the reported palm site differ.
At home, the gripper can hide a part from the left camera.
The wrist can miss the parts entirely.

## Scene and labels

- The public profile varies the fixture about (0.594, 0.009) m and −90°.
  It allows ±0.04 m per axis and ±15° yaw.
- Each tripod varies by ±0.015 m and ±1.5° per axis. Use the live camera
  matrices for labels. The policy has no access to these offsets.
- The public profile covers workshop, office, industrial bay and real cell.
  Each scene shares one grey shade across all fasteners.
- The manifest has seven target kinds and six smaller clutter kinds.
  The engine allows lying, standing and leaning bolts. Nuts can lie flat
  or rest on edge. Washers can only lie flat at reset.
- A bolt's body +X points at its head. Use `env.bolt_points` for head
  centre and tip. Nut and washer axes follow body Z. Nut flats face ±X.
- Use `env.seated_pose(goal, *env._tray_slots().get(goal.part, (0, 1)))`.
  Write the returned world position and wxyz quaternion into the free joint
  with `env._set_part`. Call `mj_forward` before label capture and render.
- For evaluation, a seat centre is at the mouth of a bore or pocket.
  The tray centre is on its floor. Pocket flat normals face fixture ±Y.
- The skills' `PoseSource.part(name)` takes a task instance name.
  Its `seat(part, seat)` returns the desired part-body pose in the base
  frame. The skill adapter must know which kit kind each instance denotes.

## P1 reproduction

Choose the pack path in the shell. These commands run from the worktree root.

```sh
export RC_PACK="$PWD/reality-check-practice"  # Select this checkout's pack.
export MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
uv venv --python 3.12 perception/.venv
uv pip install --python perception/.venv/bin/python -r perception/requirements.txt
perception/.venv/bin/python -m perception.generate
perception/.venv/bin/python -m perception.train \
  --imagenet "$HOME/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth"
perception/.venv/bin/python -m perception.evaluate
```

The pretrained torchvision ResNet-18 checkpoint has SHA-256
`f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`.
Its parameters load strictly into the `timm` ResNet-18 before trunk selection.
Inference creates its own model offline and loads the saved safetensors file.

The dataset root is `~/hackathon/perception_out/stage-a-p1`.
Each split has JPEG files under `images/` and one label table per shard.
Each image name consists of the seed and camera name.
A Parquet row contains base-frame poses, optical extrinsics, intrinsics,
all five proprioception fields, the scene identifiers and per-instance labels.
The public tray task can spawn a target-sized M24 nut as clutter.
Presence means a kit kind physically exists, so this nut gets a positive label.
The part's role and the requested goal remain distinct.

Stage A uses the two side images and six joint angles. It returns the fixture
and all seven part estimates in base coordinates. It also derives seven
seat centres from the public geometry. Each part has a presence probability.
Its confidence estimates the joint event that it exists and its position
error meets 25 mm. That score has no post-training calibration.

Call `CoarseEstimator(weights).predict(obs)` from `perception.coarse`.
The input accepts policy JPEG strings or decoded RGB arrays.
The result keeps all probabilities, including those below the 0.5 threshold.
The hex phase stores sine and cosine of six times the flat-normal angle.
`geometry.axis_frame` defines its reference plane for tilted parts.
A bolt uses a directed tip-to-head axis. Ring axes are unoriented.

The P1 run restarted after epoch 22. To continue after an interruption,
pass `--warm-start` with the same epoch limit and training arguments.
This loads the validation-best weights and resumes the cosine schedule.
AdamW starts with fresh first and second moments.

## CameraPoses in the skill loop

Import `CameraPoses` from `perception.camera_poses`. Pass the Stage A weights
directory and the planner's instance-to-kit mapping, e.g. `{"bolt":"bolt_m30x100"}`.
Pass the ordered goal dictionaries for tray slots, standing goals and stacks.
Call `source.update(obs)` on each new policy observation. Give `source` to the
scripted skill. Its first query computes a pose from that observation.
`part(name)` raises `LookupError` when presence falls below the threshold.
`get(name)` returns the rich estimate or `None`. `get_seat(name)` returns
seat geometry. `seat(part, seat)` returns the desired part-body pose.
Run `python -m perception.skill_check --weights WEIGHTS` for the public demo.

## Wider table and wrist close-ups

The default Stage A path is `/weights/perception/modal-p1-epoch24`. Pass
`weights="/weights/perception/uniform-stage-a"` to use the later fine-tune.
In a separate checkout, add the perception worktree to `PYTHONPATH`.
Pass the checkpoint paths that exist on that machine.

For a close-up, call `source.refine(target_id, obs)` with the target in view.
Give the observation its three JPEGs, joint angles, palm position and palm
quaternion in wxyz order. Supply the Stage B directory with `fine_weights`.
The default resolves a sibling `fine-stage-b` directory. Refine returns a
base-frame estimate for that target. Later queries on the same observation
use the refined geometry. The coarse presence gate still applies to `get`.
Use a new `update` when the next observation arrives. A close-up assumes
the named target is present.

The wrist model selects one of 14 heatmaps. A spatial softmax locates the
target. The depth and orientation heads use local and global image features.
The code converts the location to optical-frame metres with the calibrated
intrinsics, then uses the measured palm pose and wrist mount. For a bolt,
the tip-to-head axis and kit dimensions define the two endpoints.

Use the modules below with the project Python interpreter. Replace each
uppercase path with the corresponding local directory.

```sh
python -m perception.fine_data WRIST_DATA
python -m perception.train_fine WRIST_DATA WRIST_WEIGHTS --imagenet IMAGENET
python -m perception.evaluate_fine WRIST_DATA WRIST_WEIGHTS RESULTS
python -m perception.selfcheck --sample SAVED_OBS --coarse EPOCH24 --fine WRIST_WEIGHTS
```

The fine model uses sim wrist JPEGs at 640×360. The sampler draws lateral
offsets inside a 100 mm disk and heights from 200 to 300 mm. It rejects
invalid IK, contact penetration, and witnesses outside a 12-pixel margin.
The dataset has one specific part and one specific seat per seed. Test metrics
use the policy input and report errors in base coordinates.

The fixture has fixed base-frame height and vertical seat axes. For seats,
the deployed wrist estimator intersects the predicted pixel ray with the tray
floor or block top. The wrist evaluation also retains the network’s raw
depth and axis errors. Parts use the learned depth and axis. The separate
validation comparison uses no test labels.

## Side-camera crop checkpoint

Pass the local `uniform-stage-a` directory as `weights` and the local
`side-crop-selected` directory as `side_weights` to `CameraPoses`.
Call `update(obs)` and query a part as usual. One scene inference refines
all seven target classes. The checkpoint config includes nominal camera
projections and the SHA-256 of its required Stage A weights. The
existing wrist method remains available through `refine(target_id, obs)`.

Use `python -m perception.crop_data` to prepare crops from JPEGs and
Parquet labels. Set `RC_PACK` to the public pack for this preparation.
`perception.train_crop` fits a candidate, `perception.select_crop`
selects the stereo mix on validation and `perception.evaluate_crop`
scores the saved policy JPEGs. Each module accepts `--help`. Pass
`--side` and its matching `--coarse` to `perception.selfcheck`.

The public side-camera snapshot stores both checkpoints in `perception/`.
From its root, `CoarseEstimator("perception").predict(obs)` uses both.
The released `stage-a.json` sets `side_crop` to true. A separate coarse
checkpoint retains its own behavior. For explicit skill-adapter paths,
`side_weights` selects the desired refiner.
