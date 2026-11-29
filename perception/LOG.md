# Perception log

## 28 November 2026, P0

- Started the local branch from the team's `data/synth` commit `f6fe819`.
- The shared GPU showed 926 MiB in use and 0% utilisation at 19:08 UTC.
- No perception shards existed under `synth_out/perception/`.
- A six-seed benchmark measured the standard three-view reset. See `NOTES.md`.
- P1 uses 2,000 training seeds, 250 validation seeds and all 500 test seeds.

## P1 generation and training

- The first 500 training examples took 13.31 s (37.56 samples/s).
- Train, validation and test generation took 47.86 s, 12.36 s and 17.20 s.
- All 2,750 seeds were unique. The three splits contain 8,250 JPEGs.
- The training set has 618 wide-tier scenes, 620 moved arms and 368 seated scenes.
- All four rooms and every engine-supported start appeared in training.
- A replay at ten seeds checked the wrist mount against live camera matrices.
- Across 2,000 scenes, the seat transform and bolt endpoint offsets reproduced
  the engine labels within 1e−12 m. The baseline uses no simulator labels
  as input. Checkpoint selection uses validation loss.
- Every stored JPEG decoded at the expected resolution. Each split also
  loaded as one Parquet dataset with a common nested schema.
- The public tray task can spawn M24 nut clutter. Its presence label follows
  its physical kind. The labels retain its role and drawn start state.
- The first trainer process received SIGTERM after epoch 22. It had saved
  the validation-best weights. The last two epochs used a fresh AdamW state
  and the remaining two epochs of the original cosine schedule.

## P1 result and review gate

Validation selected epoch 24. The 24 completed epoch durations totalled
338.29 s. Peak PyTorch allocation during training was 1,465.4 MiB.

| Test target | Median mm | P90 mm | Max mm |
| --- | --- | --- | --- |
| Parts, 969 physical instances | 20.7 | 54.4 | 231.6 |
| Fixture XY, 500 scenes | 4.1 | 10.6 | 36.8 |
| Seats, 3,500 centres | 4.4 | 11.2 | 45.5 |

- Part presence accuracy was 98.4%. Recall was 96.2%.
- The part median and P90 exceeded the 10 mm and 25 mm goals.
  Each of the seven fixture-derived seat centres met both goals.
- M24 nuts had 81.1 mm P90. Seven appeared as clutter. The model detected
  three of those seven and had 127.2 mm median error across the seven.
- Forty warm host policy calls took 4.75 ms median and 4.94 ms P90.
  Peak PyTorch allocation was 119.5 MiB on the RTX 5070 Laptop.
- Full tables, held-out rows and timings are under
  `~/hackathon/perception_out/p1-eval/`.
- Checkpoint and config are under `~/hackathon/weights_out/perception/`.
  The safetensors SHA-256 is
  `79b516beff332a6b8a013cedf476ce5d851b1839391233ffd6813a59fc651ace`.
- Proposed P2 change: train per-view keypoint heatmaps, with separate head
  and tip channels. Use the camera labels to supervise 2D projections.
  Triangulate with nominal side cameras and model their pose uncertainty.
  Compare both approaches on validation data under each camera jitter tier.
- P1 ends at Rucha's review gate.

## Stage A baseline release, 28 November

Published the Modal epoch-24 checkpoint to Hugging Face. The model snapshot
includes the offline inference code, the config and both simulator test tables.
An anonymous download matched SHA-256 for all eleven release files.

- Hugging Face revision: `e894a9a06e2bd44c056882ea4e536be7a6375658`.
- Checkpoint SHA-256: `554a32534622dcb7e55c95321f6e5f31ddc52600d08a07333dd70732bd77bd92`.
- Original / shifted part P90: 55.1 / 82.7 mm. Seat P90: 11.3 / 12.2 mm.
- A saved observation produced finite outputs for all seven parts and seats
  in the read-only v13 judged image with the network disabled.

[Pinned model and evaluation](https://huggingface.co/RA-1-618/reality-check-perception-stage-a/tree/e894a9a06e2bd44c056882ea4e536be7a6375658).

## CameraPoses and skill integration

The public Modal epoch 24 weights drove the bolt-to-tray skill through policy
JPEGs. On test seeds 31000–31002, one plan finished and two lost the bolt
after lift. The simulator scored zero successes. The network-disabled v13
image also completed the first plan. Results are in `perception_out/next-stage`.

## Epoch 24 diagnostics

- Evaluated 969 present parts on the 500 original test seeds at threshold 0.50.
  Position median / P90 was 20.6 / 55.1 mm. Among detections it was
  20.4 / 53.8 mm. One instance showed direct robot occlusion in either view.
- A 60 mm +X, +Y or −Y pad shift gave pooled median errors of 39.0, 40.1
  and 42.3 mm. The −Y direction retained 496 seeds. Four individual draws
  fell outside the public spawn bounds. The original and −X sets retain 500.
- For free parts across all layouts, within-task/kind/tier rank correlations
  with error were 0.52 for spawn distance, 0.04 for tripod translation and
  0.07 for tripod rotation. The associations use 3,596 part/layout pairs.
- Tables, matched labels and projection data are in `perception_out/next-stage`.

## Reachable-table fine-tune

The fit added 6,000 scenes to the original 2,000. It started from the Modal
epoch 24 parameters and ran 16 epochs. Validation selected epoch 16.
Generation, fit and all five tests took 22 min 59 s. The original part
median / P90 changed from 20.6 / 55.1 to 18.6 / 46.1 mm. Directional P90
fell to 56.0, 88.8, 64.3 and 70.3 mm in −X, +X, +Y and −Y order.
The new weights are in `weights_out/perception/uniform-stage-a`.
The seed and JPEG audit found no fitting/evaluation intersection.

## Wrist close-ups

The sampler accepted 15,000 training, 500 validation and 1,000 test views.
It covered all seven parts and seven seats. Measured target height was
200–300 mm and lateral radius was at most 100 mm. The first to 500th
training JPEG write interval was 10.97 s, or 45.5 views/s.
Ground-truth camera labels round-tripped through the policy wrist transform
on all 500 validation examples with maximum endpoint error below 0.00002 mm.

The fixed-scene tripod test matched 2,000 full-jitter JPEGs to the archived
images. Full jitter added 4.3 mm mean error on original layouts and 4.1 mm
on +X. A +X spawn shift at nominal camera poses added 26.6 mm.

The laptop suspended during wrist epoch 6. After wake, the trainer stopped
consuming batches. We froze validation-best epoch 5 and stopped the local
trainer. The full 1,000-view test gave part median / P90 of 7.4 / 24.2 mm,
and seats 1.6 / 6.3 mm with the public fixture plane. Twenty-eight of 214
bolts had directed axis error above 90°. Both stages passed the v13 offline
self-check on saved policy JPEGs. The wrist weights are in
`weights_out/perception/fine-stage-b`.

The uniform Stage A checkpoint recalled 964/969 parts at 0.25 on original
views and 967/969 after the simulated arm parked. Precision was 96.50% and
96.03%. The fixed base remained in view. Every parked scene had zero arm
pixels directly in front of a part in either view. Reports and per-example
errors are in `perception_out/next-stage/REPORT.md`.

## Side-camera crop refinement and persistent skill errors

The 2,000-scene pilot reached 10.5 / 26.2 mm median / P90 on the original
500 test scenes. The 8,000-scene fit reused the 6,000 reachable-table
scenes and the original 2,000. Validation selected epoch 31 and a 0.5
stereo correction weight. The selected model reached 8.3 / 20.2 mm on
969 parts. The frozen coarse prior scored 18.6 / 46.1 mm. M16 endpoint
error fell from 25.9 / 61.2 mm to 8.9 / 22.1 mm. At a 0.5 cutoff the
crop model detected 960 parts with 16 false positives. The coarse model
detected 959 with 11 false positives. The maximum error rose to 249 mm.

The 2,520-trial persistent-bias panel used all 21 scripted skills. With
10° rotation bias, 376/420, 287/420 and 143/420 succeeded at 5, 10
and 20 mm. Seats and part identities were exact. Six skills reached
80% at 10 mm. The fresh-noise panel had averaged 12 readings at rest.

On four matched seeds for each of three insertion skills, the crop model
physically lifted 11/12 pieces. All 11 lost visual detection after lift.
The coarse model lifted 8/12. Both completed 0/12. The policy adapter
accepts optional side weights. Combined side inference took 9.9 ms
median on the laptop and passed the network-disabled v13 self-check.
The tables and image overlays are in `perception_out/side-refiner`.

## Public side-camera release

The public model now bundles the reachable-table Stage A weights and the
selected crop refiner. The existing estimator call loads both from the
snapshot. The public revision is
`95866cf0fd8c6adef40241ecb778b946db4736fe`. Anonymous download and SHA-256
checks covered all 19 release files. The offline v13 run reproduced
960 true positives, 16 false positives and 9 misses across 500 test scenes.
Class recall and precision rose from 96.49% / 97.70% to 99.07% / 98.36%.
Seven M24 nuts in the class benchmark had clutter roles. When only task
parts counted, recall and precision rose to 99.17% / 97.75%.

## Blind live MuJoCo validation of the public release

All 500 official test seeds had prior results. The new validation panel
used seeds 30600–30755. None occurred in 375 prior perception shards.
The release was frozen at `95866cf0fd8c6adef40241ecb778b946db4736fe`.
MuJoCo 4.0.1 rendered the policy views for 150 seeds on the usual pads
and on pads shifted 40 mm along both X and Y. No fresh image pair matched
the 8,500 prior training and selection pairs in the archived JPEG format.

The usual layout had 97.95% recall, 97.95% precision and 7.3 / 19.2 mm
median / P90 part error. The shifted layout scored 97.95%, 98.63% and
9.7 / 29.2 mm. For 219 of 228 task parts that physically moved at least
30 mm, a fresh estimate beat reusing the previous centre. The six
separate live grasps all lifted their parts and lost detection after lift.
The camera completed 0/6 insertions and the matched true-pose control
completed 6/6. The report, seed 30600 overlays and seed 30750 H.264 video
are in `perception_out/live-unseen-30600`.
