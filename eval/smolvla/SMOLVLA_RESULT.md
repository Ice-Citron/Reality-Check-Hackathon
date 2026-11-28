# SmolVLA checkpoint on the practice evaluator: result and diagnosis

Date: 2026-11-28. Machine: Rucha's laptop, RTX 5070 Laptop GPU (8 GB).
Evaluator: organisers' practice tool, judged mode, engine `rc-engine:dev`,
policy image `rc-policy-v13`
(`sha256:2f1c2229eb45fd94bba7bdaf0bee623246d96f2664f24396ff41adc872842f99`).

## 1. What ran

| Item | Value |
| --- | --- |
| Checkpoint | `shng2025/reality-check-hackathon__smolvla-20ep__SFT`, folder `checkpoints/smolvla-20ep_run1/epoch-6` |
| Base model | `lerobot/smolvla_base` (SmolVLM2-500M backbone, vision encoder frozen) |
| Training data | `w3joe/reality-check-dataset` v3.0, 90 real-robot episodes, 22,410 frames |
| Training length | 28,020 steps, batch 16, epoch 6 of a 20-epoch run |
| Inputs | views wrist, left, right (640x360); state = 6 joints + gripper |
| Output | 7 values: next absolute joint position (rad) x6, gripper 0..1; chunk 50 |
| Adapter | converts absolute targets to clamped `joint_delta` by tracking the commanded target from `HOME_Q` |
| Run | both public tasks, seeds 0 and 1, 1,200 steps each, `--judged` |

## 2. Result

| Measurement | Organisers' example policy | SmolVLA epoch 6 |
| --- | --- | --- |
| Public mean, both tasks | 0.00 pts | 0.00 pts |
| Partial-credit `quality`, all 4 episodes | 0.0 | 0.0 |
| Peak TCP force, `bolt_to_tray` seed 0 | 0 N | 88.9 N |
| Peak momentum | 0.02 kg m/s | 6.1 to 7.4 kg m/s |
| Peak mechanical power | 0 W | 63 to 78 W |
| Load to ready | 2.2 s | 23.9 s |
| `/act` time per 1,200-step repetition | 2.4 s | 25.0 s (of 90 s) |
| Peak memory, CPU + GPU | 0.3 GiB | 3.7 GiB |
| Clamps, held steps, safety notices | 0 | 0 |

The policy loads, runs inside the budget and moves the arm. It never
completes a grasp. A later 600-step journaled episode peaked at 175 N of
tool force, which the engine flags as a real-arm safety stop.

## 3. What the arm actually does

Source: `journal/episode-1.jsonl`, task `bolt_to_tray`, seed 0, 600 steps,
instruction "Set the bolt down in the tray."

| Step | Joints (rad) | Gripper | Palm z (m) |
| --- | --- | --- | --- |
| 0 | [-2.92, -1.31, -2.07, -1.33, 1.58, 0.63] | 0.87 | 0.388 |
| 50 | [-2.69, -1.98, -2.06, -0.74, 1.62, 1.15] | 0.80 | 0.042 |
| 100 | [-2.73, -2.07, -2.02, -0.68, 1.64, 1.16] | 0.07 | 0.000 |
| 200 | [-2.88, -1.61, -2.07, -0.91, 1.58, 0.81] | 0.81 | 0.265 |
| 300 | [-2.88, -1.95, -1.95, -0.79, 1.64, 1.01] | 0.07 | 0.108 |
| 400 | [-2.90, -1.59, -2.01, -1.06, 1.61, 0.85] | 0.80 | 0.302 |
| 500 | [-2.91, -1.90, -1.91, -0.95, 1.60, 1.03] | 0.07 | 0.154 |

The pattern repeats every 200 steps: descend, close the gripper on nothing,
lift, open, descend again. The gripper was commanded closed for 331 of the
600 steps. The pose it descends to is the mean pose of the training set:

| | shoulder pan | shoulder lift | elbow | wrist 1 | wrist 2 | wrist 3 |
| --- | --- | --- | --- | --- | --- | --- |
| Dataset mean (`meta/stats.json`) | -2.81 | -1.87 | -2.04 | -0.85 | 1.55 | 1.00 |
| Policy at step 100 | -2.73 | -2.07 | -2.02 | -0.68 | 1.64 | 1.16 |

This is mean regression. The policy has learned one average pick-and-place
motion and replays it without reference to where the part is. The 175 N peak
is the arm driving into the table at the bottom of that cycle.

## 4. Why

### 4.1 Real photos in training, rendered frames at test time

The dataset is footage of the real cell: a wood table, a person at a
screen, a Christmas tree, real lighting, real camera noise. The engine
renders a clean MuJoCo scene with a blue fixture and a window. The
checkpoint's config has `freeze_vision_encoder: true`, so no part of the
image pathway adapted during the fine-tune. The rendered frames fall
outside what the encoder was tuned on, and the policy behaves as if it had
proprioception only. This is the main cause.

### 4.2 The instruction text never matches

The dataset carries exactly three task strings (`meta/tasks.parquet`):

- "Move the object from the table into the tray."
- "Pick the bolt and insert it into the matching round hole on the fixture."
- "Pick the hex nut and seat it in the matching hexagonal pocket on the fixture."

The engine sends one of eight phrasings per task, for example "Set the bolt
down in the tray." or "Carry the washer over to the tray." None of them
occur in training. A control run with the dataset's own tray sentence forced
in still scored 0.00 on both seeds with no grasp, so language is not the
limiter today. It will become one once vision works.

### 4.3 Too little data, too early a checkpoint

The tray task has 47 episodes, 30 human and 17 policy rollouts. Epoch 6 of
20 at batch 16 is early for a flow-matching policy on this little data.
Mean regression is the expected behaviour at this point even in-domain.

### 4.4 Gaps the scorer will punish even after vision is fixed

- The second public task, `bolt_and_nut_to_fixture`, is not in the dataset.
  The dataset has bolt-to-fixture and nut-to-fixture as separate single-part
  tasks. The two-part ordered task was never demonstrated.
- The engine randomises part poses by several centimetres and tens of
  degrees per seed, and `bolt_to_tray` uses a washer on odd seeds. A policy
  that replays a fixed trajectory cannot score under that variation.

### 4.5 Things that are not the cause

- Camera wiring: the checkpoint's saved preprocessor renames wrist, left,
  right to camera1, camera2, camera3, matching training.
- Joint order and gripper convention: identical between dataset and engine
  (0 closed, 1 open).
- Action limits: zero clamps and zero held steps in all runs. The adapter's
  delta conversion did not bottleneck the motion.

## 5. Packaging finding for any SmolVLA submission

The checkpoint's `config.json` names the backbone by hub id,
`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`. The judged image is offline,
so the first load attempt failed with a connection error. SUBMIT.md
("Configs inside a model") documents the fix:

1. Put the backbone's config and processor files, about 5 MB and no
   weights, in the model repo next to the checkpoint.
2. In `load()`, set `config.vlm_model_name` to that `/weights/...` path and
   `config.load_vlm_weights = False`. The fine-tuned weights, including the
   backbone, then come from the checkpoint's `model.safetensors`.

Without this the judged load fails and the submission scores nothing.

## 6. What fixes the score

The policy needs demonstrations rendered by this engine, with the engine's
own instruction pool as the task strings. The team repo's `data/synth`
branch (scripted tray, bore and pocket skills plus the LeRobot slice
recorder, commits of 2026-11-28) is that pipeline. Fine-tuning SmolVLA or
ACT on those episodes removes causes 4.1 and 4.2 together and covers the
two-part fixture task. Further training on the real dataset alone will not
score in this simulator.

## 7. Reproduce

Scratchpad root (session-specific, may be lost on cleanup):
`/tmp/claude-1000/-home-rucha/cb754343-afaf-4ee1-89b6-dc4f8e5b1825/scratchpad/`

- `smolvla_repo/` : copy of the organisers' `starter/` with
  `policy/smolvla_shng.py` and the manifest pointing at it.
- `weights/smolvla-shng-run/` : `policy/` (epoch-6 checkpoint) and
  `smolvlm2-500m-video-instruct/` (backbone config, no weights).
- `judged_smolvla_shng_run.log`, `judged_smolvla_override.log`,
  `journal_run.log`, `journal/episode-1.jsonl` : the runs above.

```bash
cd ~/hackathon/Reality-Check-Hackathon/reality-check-practice
S=/tmp/claude-1000/-home-rucha/cb754343-afaf-4ee1-89b6-dc4f8e5b1825/scratchpad
runner/.venv/bin/python -m practice run --repo $S/smolvla_repo --gpus all \
  --weights-dir $S/weights/smolvla-shng-run \
  --seeds 0-1 --tasks bolt_to_tray,bolt_and_nut_to_fixture --judged
```

Practice output is a functional check on this laptop. It is not judged
hardware, timing or memory, and not a hidden-task score.
