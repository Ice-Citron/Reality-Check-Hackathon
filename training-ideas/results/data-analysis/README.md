# What changes between the real demos and public practice?

**The largest observed mismatch is what the robot is asked to do, not its starting arm pose.** The 93 real demos never show the public two-part fixture task end to end; the real tray demos use one object-agnostic sentence for both bolts and small round parts. Practice explicitly names the object or asks the policy to choose a smaller bolt among alternatives. The cameras show a second gap: operator occlusion, real reflections, and workspace markings are absent or different in the simulator, including its scanned `real_cell`. These are plausible explanations for poor transfer, not proof of why π₀ failed.

## What the three cameras see

- [Tray: real and M1 starts vs all four public rooms](bolt_to_tray_cameras.png)
- [Fixture: real and M1 starts vs all four public rooms](bolt_and_nut_to_fixture_cameras.png)
- [Recorded demonstrations at mid-episode, showing the hand/gripper interaction](recorded_cameras.png)

![Tray start observations, one column per camera](bolt_to_tray_cameras.png)

Rows are deliberately an illustration, not a random sample. The three real rows are one episode per task (ep. 31 tray, 33 nut fixture, 48 bolt fixture); M1 is sim ep. 0, bolt-to-tray only. Public rows are seed-drawn starts, not frames taken after the learned policy moved. All three sources are **640 × 360 RGB**. Left and right are fixed views; wrist moves with the arm. The public starts are reconstructed with the public engine, not cropped from the spectator MP4s.

| Start example | Mean luma (left / wrist / right, 0–255) |
|---|---:|
| Real ep. 31 | 106.1 / 121.5 / 104.4 |
| Real ep. 33 | 105.2 / 118.3 / 104.7 |
| Real ep. 48 | 103.0 / 117.7 / 105.1 |
| M1 sim ep. 0 | 61.5 / 87.6 / 80.3 |
| Public tray, office | 88.5 / 78.3 / 74.9 |
| Public tray, scanned real_cell | 68.8 / 104.2 / 92.9 |
| Public tray, industrial_bay | 98.5 / 95.4 / 94.7 |
| Public tray, workshop | 78.2 / 95.3 / 81.1 |

The left fixed view shows different room backgrounds and how much of the tabletop is visible; small parts can be hard to see in it. The right fixed view shows more of the tabletop, but the layout shifts between rooms. The real wrist view has glare and yellow/black tape; the simulated wrist view has rendered shadows, a different table edge and fixture rotation, and no human hand. M1 looks most like a simulation render, not another real cell recording. Luma is the Rec. 709 weighted mean of the decoded RGB values; [measurements.json](measurements.json) has the mean R/G/B and luma for every panel in both task grids. These samples do not measure intrinsic camera field-of-view or quantify the entire corpus.

The start resets also expose object layout: in the four public fixture starts, the small bolt, large bolt, and nut are all present. The sampled nut X position is 0.785–0.824 m and small-bolt Y is −0.303 to −0.157 m in engine coordinates. A blue fixture is visible in the same general area in all views, but angle and relative object positions vary. The real converted feature schema does not expose part poses, so there is no metric real-to-sim comparison of physical spawn positions here.

## Which instructions are represented?

| Source | Exact recorded task text | Episodes | Frames |
|---|---|---:|---:|
| Real | Move the object from the table into the tray. | 50 | 12,259 |
| Real | Pick the hex nut and seat it in the matching hexagonal pocket on the fixture. | 25 | 5,616 |
| Real | Pick the bolt and insert it into the matching round hole on the fixture. | 18 | 5,246 |
| M1 | Set the bolt down in the tray. | 4 | 759 |
| M1 | Place the bolt in the tray. | 2 | 406 |
| M1 | Carry the bolt over to the tray. | 2 | 296 |
| M1 | Put the bolt in the tray. | 4 | 736 |
| M1 | Move the bolt to the tray. | 7 | 1,151 |
| M1 | Drop the bolt into the tray. | 1 | 152 |

| Public seed / room | Exact `bolt_to_tray` instruction | Exact `bolt_and_nut_to_fixture` instruction |
|---|---|---|
| 0 / office | Set the bolt down in the tray. | Seat the smaller bolt in its matching hole and the nut in its matching hex pocket. |
| 1 / real_cell | Pick up the washer and put it in the tray. | Place the nut in the hex pocket that matches its size and the smaller bolt in the hole that matches its size. |
| 2 / industrial_bay | Place the bolt in the tray. | Seat the smaller bolt in its matching hole and the nut in its matching hex pocket. |
| 3 / workshop | Put the washer in the tray. | Put the smaller bolt in the hole that matches its size and the nut in the hex pocket. |

Forced `real_cell` kept the same instruction per seed. These are the sampled phrases, not the engine's complete instruction pool. Joining the real conversion-provenance source path to the published visual annotations matches all 93 episodes: the 50 tray demos are **39 bolts and 11 washer/small-nut examples**, with the same instruction. There are **no** real episodes of placing both bolt and nut in the fixture or using “smaller bolt” as a selection cue. M1 exactly matches two sampled public tray phrases but has no washer or fixture demonstrations.

## Motion, timing, and gripper

[Episode-length histogram](episode_lengths.png) · [State, action, and gripper histograms](joint_and_gripper_distributions.png) · [Start/end pose spread](start_end_poses.png) · [Per-step delta cumulative distributions](delta_distributions.png)

| Dataset | Length min / median / max (frames) | Length min / median / max (seconds) | Mean ± SD (s) |
|---|---:|---:|---:|
| Real 93 | 99 / 240 / 400 | 4.95 / 12.00 / 20.00 | 12.43 ± 2.61 |
| M1 | 135 / 157.5 / 271 | 6.75 / 7.88 / 13.55 | 8.75 ± 1.85 |

Both datasets carry six joint **positions in radians** and one gripper scalar. The separate six-value velocity observation is not the action. Within episodes, **100%** of observed action vectors agree in their six joints with the following measured state to within `1e-5 rad` in both datasets. The seventh action value is the current gripper command. In policy inference the adapter converts absolute arm targets into limited deltas; it does not control the robot with a raw velocity prediction.

| Position-delta definition | Real over 0.05 rad (any joint) | M1 over 0.05 rad (any joint) |
|---|---:|---:|
| Consecutive measured positions, excluding episode boundaries | 310 / 23,028 (1.35%) | 0 / 3,480 |
| Consecutive absolute action targets, excluding episode boundaries | 310 / 23,028 (1.35%) | 0 / 3,480 |
| Current absolute target minus current measured position | 310 / 23,121 (1.34%) | 0 / 3,500 |

Largest target-versus-state joint delta: **0.0812 rad** real vs **0.0430 rad** M1. The real tail comes from wrist joints (wrist 1: 96 steps, wrist 2: 10, wrist 3: 208; some overlap). These are training-data deltas, not a reconstruction of engine clamp events or its separate TCP and elbow speed limits.

In slot order (shoulder pan/lift, elbow, wrists 1–3), all 16 sampled public starts are approximately `[-2.932, -1.279, -2.076, -1.366, 1.570, 0.615]` rad. All six coordinates lie inside the real start ranges; this does not imply the joint distribution or later trajectories match. M1 starts within `1e-5 rad` of the public vector. Real starts are broader (e.g. wrist 3: 0.354–1.200 rad), and endpoints vary substantially; see the pose plot and [per-joint min/max/mean/std](measurements.json) for state, action, start, and end. The gripper already differs at reset: real measured opening averages **0.804**, versus **0.997** in M1 and public practice. Across all frames, opening/command below 0.5 occurs in **43.2% / 44.6%** real vs **60.7% / 58.4%** M1. Real commands round most often to **0.80 (51.2%)** and **0.00 (24.5%)**; M1 commands are **only 0 or 1**. The threshold summarizes this sample; it does not mean a held object is absent whenever the gripper is below 0.5.

## Can we add M1?

**Yes, as a separately tracked simulator source for bolt-to-tray, not as more real data and not as a fix for the fixture task.** The public event allows public data, but neither pinned dataset declares a license in its card or has a license file at the root. Confirm usage and redistribution terms before republishing a merged dataset; public visibility is not a license grant.

| Compatibility check | w3joe real | RA-1-618 M1 |
|---|---|---|
| Pinned source | [`2eb5cd598faf0d3289081b6f3a0e5fbc12bc406f`](https://huggingface.co/datasets/w3joe/reality-check-dataset/tree/2eb5cd598faf0d3289081b6f3a0e5fbc12bc406f) | [`6875d8a301bb6b57b45e6da31400fda6593283cf`](https://huggingface.co/datasets/RA-1-618/reality-check-m1-bolt-to-tray/tree/6875d8a301bb6b57b45e6da31400fda6593283cf) |
| Origin | Real UR12e + Robotiq 2F-140, 62 JSON and 31 MCAP source recordings | MuJoCo scripted expert, same robot schema and 20 Hz |
| Format and fields | LeRobot v3.0, 7 state / 7 action / separate 6 velocity; `next.done` | Same |
| Camera keys | `observation.images.{left,wrist,right}`, 640×360, H.264 at 20 Hz | Same |
| Size | 93 episodes / 23,121 action frames | 20 episodes / 3,500 action frames |
| Outcomes | Conversion annotations provisionally mark all 93 successful from sampled visual review; no independent ground-truth flag per frame | All 20 simulator trials accepted and marked successful; sidecars carry seeds, phases and goal images |
| Other labels | No standardized room or operator field in LeRobot data; real raw sources and visual annotations are separate artifacts | Separate metadata from recorded simulator, not interchangeable with real labels |

No joint unit conversion, resampling, or camera rename **between datasets** is needed. Keep the existing explicit dataset-to-model camera map, remap unique episode/frame/task indices or use a version-pinned multisource loader, and never sample a chunk across episode boundaries. Refit normalization on **the actual training split/mix**, including the state/action quantiles π₀.₅ expects. Keep domain labels, preserve the original task text (or relabel with auditable evidence), split before mixing, and hold out real data plus unseen sim seeds. A simple concatenation makes M1 **13.1% of frames** but tray **61.9% of episodes**, so inspect task/domain sampling and measure separate bolt/washer/fixture results. Add public-like two-part fixture and washer demonstrations separately if those are the target.

## Most plausible sources of confusion, ranked

1. **Task and language coverage.** Choosing the smaller bolt from a decoy and completing two placements are absent from both training sets. For tray, a single real-language label maps to multiple objects, while public prompts choose bolt vs washer. M1 adds six bolt prompts but no new task coverage.
2. **Image and interaction cues.** Hand occlusions, glare, tape, table markings, room and object poses differ; the right fixed view and moving wrist view see different amounts and angles of the object. The appearance gap remains in `real_cell`. This can affect localization and hand-off timing; the grids show the change, not what the trained model attended to.
3. **Action execution and closed-loop recovery.** Near-home joint starts align, which makes a gross start-pose mismatch less compelling. Gripper command distributions differ, and training labels are achieved next positions rather than original controller commands. A learner can fit frequent small moves offline yet progressively drift when it must act on its own prior errors. The modest clamp-exceedance tail alone does not explain the scores.

To distinguish these explanations, hold the checkpoint and seeds fixed and compare the current evaluation against (a) the same tray/fixture scenes with controlled paraphrases, (b) matched scenes across room renderings, and (c) an action trace that measures first object contact, gripper close, and wrist/TCP limiting separately. Do not infer causality from just the loss or practice score.

## Additional source: public task 2 fixture demonstrations

[`RA-1-618/reality-check-public-task2-fixture` @ `508e2f681faf887bb3fbe6b373f6a8743482a52a`](https://huggingface.co/datasets/RA-1-618/reality-check-public-task2-fixture/tree/508e2f681faf887bb3fbe6b373f6a8743482a52a)
(the pinned `v3.0` branch) is compatible without changing units, keys or video rate. It has
**38 scripted MuJoCo episodes / 23,731 frames**. The LeRobot v3.0 features match the pinned real
release exactly: same UR12e/Robotiq, seven float32 state/action values, three 640×360 H.264
views at 20 Hz and separate velocity. Across all 38 Parquet files, the six action joints match
the next measured state within each episode, and the largest absolute action-minus-state joint
step was 0.04352 rad. As in the other releases, the seventh action value is the gripper command;
here it ranges from 0.203 to 1.0, whereas M1 uses only 0 and 1.

Unlike the real single-part insertions, **each kept replay chooses the smaller bolt in the
presence of a larger decoy, places it in the matching hole, then seats the nut in the hex
pocket**. All 38 trials report both goals complete and no clamps; the publisher selected them
from 64 attempts after applying success, contact, clamp and decoy checks. That selection is
not an evaluation of the learned policy. The dataset includes all three fixture wordings
listed in the public table above (18 episodes total), among nine prompt variants. All kept
replays use bolt-first order even though the public task accepts either order. Their reported
seeds (20001–22055) do not overlap the practice seeds 0–3. As with the other sources, the data
card does not declare a dataset license; it separately credits the fastener assets as CC BY 4.0.

**Why train on all three?** The real videos teach the appearance and motion of a physical
arm and all the individual skills. M1 adds bolt-to-tray practice in the simulator, with
explicit bolt wording. The task 2 replays add the sequence missing from both earlier sources:
choose the right bolt, finish its placement, then switch to the nut. A simple merge gives
**151 episodes / 50,352 frames**: 45.9% real, 7.0% M1 and 47.1% fixture-sim frames.
Recompute normalization on that full mix and keep all instruction texts. Measure simulated
bolt, washer and two-part fixture performance separately: neither simulator source teaches
washer-to-tray, and successful scripted replays omit many recovery behaviors.

## Reproduce

`analyze.py REAL_ROOT M1_ROOT SIM_STARTS OUTPUT` reads the pinned Parquet shards and checks episode length, terminal marker and task accounting against metadata. For the illustrative grids it expects the three real video file-001 clips and three M1 file-000 clips copied to `samples/{left,wrist,right}.mp4` within each dataset root. It requires pandas, pyarrow, NumPy, matplotlib, Pillow and FFmpeg. `capture_sim_starts.py SIM_STARTS` uses the public `rc_engine` (MuJoCo 4.0.1, headless EGL) to reconstruct 16 reset observations. Plots do not require model inference, a GPU, or training.
