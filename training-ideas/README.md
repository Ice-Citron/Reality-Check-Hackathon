# Qwen VLM Planner + π₀ Actor Pipeline (`training-ideas/`)

Config-driven dual-system inference pipeline for the Reality Check Hackathon (UR12e + Robotiq 2F-140), designed to run identically on **Modal GPUs** (with full JSONL telemetry logging) and inside the **offline judged container** (`ghcr.io/lucasucal/rc-policy:v13`).

## Layout

- `configs/pipeline.yaml` — swap planner model/prompt, actor/chunking model (`lerobot_pi0`, `lerobot_smolvla`, `mock`), chunk size (`1..16`), denoising steps, and logging flags without code edits.
- `configs/prompts/qwen_planner_v1.txt` — configurable system prompt for Qwen VLM (compares live + goal views, outputs strict JSON sub-task plan and `actor_instruction`).
- `inference/interfaces.py` — `BasePlanner`, `BaseActor`, registries (`PLANNER_REGISTRY`, `ACTOR_REGISTRY`), and `TargetTracker` (`HOME_Q` delta tracking + UR12e ±0.05 rad/step and joint-limit clamping).
- `inference/planners/` — `qwen_vl.py` (`Qwen2.5-VL` / `Qwen3-VL` with `attn_implementation="sdpa"`), `noop.py`.
- `inference/actors/` — `pi0.py` (`lerobot` `PI0Policy` with 16-step `action_chunk`), `smolvla.py`, `mock.py`.
- `inference/telemetry.py` — logs inputs (with saved JPEG refs), outputs, CUDA-synced latency vs. the 90 s `/act` budget, and combined CPU RSS + GPU peak memory to JSONL on a Modal Volume.
- `inference/pipeline.py` — `DualSystemPolicy(rc_sdk.policy.Policy)`.
- `modal_app/eval_app.py` — runs `DualSystemPolicy` on a Modal `A100-80GB` using the judged image (`ghcr.io/lucasucal/rc-policy:v13`) and persists logs to the `rc-hackathon-data` volume.
- `modal_app/judging_rehearsal_app.py` — downloads the pinned public weights, then runs and films both public MuJoCo tasks with the offline judged runtime.
- `tests/test_pipeline.py` — local unit & schema v3 contract tests.

## Quickstart

### Public judging rehearsal and MP4 download

From the repository root, with Modal 1.6.4 or later authenticated to the
`venkatesh-sahana1606` workspace:

```sh
modal run --detach training-ideas/modal_app/judging_rehearsal_app.py::app.main --run-id my-rehearsal --reps 1
modal volume get rc-judging-rehearsal-runs /my-rehearsal ./rehearsal_videos
```

Use a new run ID each time. Set `--reps 4` for four public seeds per task. The
online staging function downloads the public Hugging Face commit without
credentials and stores it in `rc-hackathon-data`. To select another commit of the
same model repo, set `RC_REHEARSAL_WEIGHTS_REVISION` to its full SHA before running.

The offline function mounts that snapshot read-only at `/weights`, uses
`/scratch` for policy caches and temporary files, and runs the submission over
HTTP with the published v13 runtime. The official episode runner enforces
60 simulated seconds and a cumulative 90-second `/act` budget per repetition.
Each MP4 shows MuJoCo's left view in simulation time, not wall-clock time.
`report.json` records scores, seeds, episode ends, and video filenames, plus
latencies for `/act` calls recorded by the judging runner (mean/p50/p95/max),
charged time against 90 s,
and sampled peak memory per repetition. CPU memory is the summed policy-process
tree RSS, and GPU memory is the used memory of the dedicated GPU from
`nvidia-smi` (including allocator cache). The 0.5 s samples can miss brief peaks.
The report also links successful real-world examples from the pinned
`w3joe/reality-check-dataset` annotations: one tray example, and separate bolt
and nut examples for the combined fixture task. No recorded robot actions are
fed to the policy or replayed in the simulator.

This is a public rehearsal, not an official score: it uses public seeds rather
than the judging seeds, an A100-80GB by default rather than the judging GPU,
and local HTTP inside one network-blocked Modal container rather than the
judge's separate containers and read-only policy root filesystem. Isaac Sim is
a separate simulator; matching the robot, fixture, cameras and action/observation
contract there would require a separate port and would not recreate the MuJoCo score.

See [shared rehearsal results](results/) for the recorded episodes and video viewer.

### Fine-tune pi0 and rehearse its checkpoint

The training app pins the historical 93-episode, 20 Hz release
(`2eb5cd59`); the newer participant release has 90 episodes. It trains on
the dataset's absolute joint targets and gripper command with a 16-step
horizon and saves the dataset mean/std in the policy processors. The actor
converts the denormalized absolute targets into per-step deltas, clamps them
to ±0.05 rad, and prelimits TCP and elbow speed using the standard UR12e
and Robotiq geometry. The gripper remains an absolute target in `[0, 1]`.

```sh
modal run --detach training-ideas/modal_app/pi0_finetune_app.py --run-id pi0-real-93-seed-0
modal volume get rc-hackathon-data /pi0-finetune/pi0-real-93-seed-0/training_curve.png .

# After the training call finishes:
RC_REHEARSAL_FINETUNE_RUN_ID=pi0-real-93-seed-0 \
  modal run --detach training-ideas/modal_app/judging_rehearsal_app.py::app.main \
  --run-id pi0-real-93-seed-0-actor-only --reps 1 --disable-planner
modal volume get rc-judging-rehearsal-runs /pi0-real-93-seed-0-actor-only ./rehearsal_videos
```

Use a new run ID for each training or rehearsal run. Training outputs are stored under
`/pi0-finetune/<run-id>/` on `rc-hackathon-data`: the checkpoint to rehearse
is `weights/pi0/`, with curve data in `training_curve.csv` and
`training_curve.png`. The offline fine-tuned rehearsal bypasses Qwen and
passes each episode's task instruction directly to pi0, including the correct
bolt or washer instruction for the tray variant. It uses the pinned PaliGemma
tokenizer and does not upload weights to Hugging Face.

Training and rehearsal map the left, wrist, and right views explicitly to
`base_0_rgb`, `left_wrist_0_rgb`, and `right_wrist_0_rgb`, respectively.
These are inherited checkpoint slot names; the right view is a tripod view
in both the dataset and the rehearsal. Actor loading fails on a feature mismatch.

If the Modal environment has a `wandb-secret` with a `WANDB_API_KEY`,
rank 0 logs hyperparameters, loss, learning rate, gradient norm, samples/s,
GPU memory and checkpoint events to the W&B project `rc-pi0-finetune`.
Single-GPU training can run without that secret; distributed training requires
it. W&B does not receive weights or data.

### Distributed pi0 training

On one eight-GPU Modal node, `--batch-size` is per GPU. To run 2,500 updates
at global batch 128, with a checkpoint every 500 updates:

```sh
modal run --detach training-ideas/modal_app/pi0_finetune_app.py \
  --run-id pi0-real-93-run2 --nodes 1 --batch-size 16 --steps 2500 \
  --save-freq 500 --peak-lr 0.0001 --warmup 200
```

Use `RC_PI0_MULTINODE=1`, `--nodes 2` and `--batch-size 8` for the same
global batch on two eight-GPU nodes, if the workspace has capacity for 16
concurrent GPUs. Probe with a different run ID and, for example, `--steps 20
--save-freq 10 --warmup 2` first. The cosine schedule falls to one tenth of
the peak LR. The volume keeps each policy under
`training/checkpoints/<step>/pretrained_model/`, the final export under
`weights/pi0/`, and rank-zero-node device samples in `gpu.csv`.

### Combined-data pi0.5 training

Pass `--pi05` to start from `lerobot/pi05_base` at
`22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0` and train on the pinned
93 real episodes plus the 20 M1 simulated bolt-to-tray episodes. The app
merges the sources on the Modal volume, preserves their instructions,
and fits seven-value state/action quantiles on the 26,621 combined
frames. It does not publish the dataset or weights to Hugging Face.

```sh
modal run --detach training-ideas/modal_app/pi0_finetune_app.py \
  --pi05 --nodes 1 --run-id pi05-real93-m1-run2-smoke --steps 20 \
  --batch-size 16 --save-freq 20 --warmup 2 --wait

modal run --detach training-ideas/modal_app/pi0_finetune_app.py \
  --pi05 --nodes 1 --run-id pi05-real93-m1-run2 --steps 2500 \
  --batch-size 16 --save-freq 500 --peak-lr 0.0001 --warmup 200
```

Add `--fixture` to both commands to include the 38 simulated two-part
fixture demonstrations at pinned revision
`508e2f681faf887bb3fbe6b373f6a8743482a52a`. Use separate run IDs
`pi05-real93-m1-fix-run2-smoke` and `pi05-real93-m1-fix-run2` for this mix.
If Modal cannot allocate eight A100s, set `RC_PI0_NODE_GPU=H100` before
both commands to use one eight-H100 node without changing the batch size.

The full run uses eight GPUs, 16 examples per GPU, and 16-step
absolute-action chunks. It freezes PaliGemma and trains the action
expert and projections. Artifacts live under
`rc-hackathon-data:/pi0-finetune/<run-id>/`, with a final
export in `weights/pi05/` and the tokenizer in `weights/paligemma_tokenizer/`.
The existing pi0 submission needs a separate pi0.5 actor before it can
use this checkpoint.

### 1. Local unit & contract tests
```sh
PYTHONPATH=training-ideas:rc_sdk pytest training-ideas/tests/test_pipeline.py -v
```

### 2. Run on Modal with telemetry logging
```sh
# One-time setup (uses MODAL_TOKEN_ID, MODAL_TOKEN_SECRET, HF_TOKEN)
modal volume create rc-hackathon-data
modal secret create hf-secret HF_TOKEN="$HF_TOKEN"

# Run Qwen VLM + pi0 on Modal A100-80GB against sample_obs (override GPU via RC_MODAL_GPU=L4 or cpu)
modal run training-ideas/modal_app/eval_app.py --run-id qwen_pi0_smoke --num-calls 2

# CPU smoke test without GPU credits (noop planner + mock actor)
RC_MODAL_GPU=cpu modal run training-ideas/modal_app/eval_app.py \
  --run-id cpu_smoke --num-calls 2 --planner-override noop --actor-override mock

# Pull JSONL logs + saved frames locally
modal volume get rc-hackathon-data /logs/qwen_pi0_smoke ./modal_logs/
```

### 3. Swapping planner prompt, planner model, or actor model
Edit `training-ideas/configs/pipeline.yaml` (or pass `--config` / `RC_PIPELINE_CONFIG`):
- **Swap Qwen prompt:** change `planner.prompt_file`.
- **Swap planner model:** change `planner.model_path` (e.g. `Qwen/Qwen2.5-VL-7B-Instruct`) or set `planner.type: noop`.
- **Swap actor/chunking model:** change `actor.type` (`lerobot_pi0` | `lerobot_smolvla` | `mock`), `actor.model_path`, `actor.chunk_size` (`1..16`), or `actor.num_denoising_steps`.
- **Offline judged run:** set `planner.model_path: /weights/qwen`, `actor.model_path: /weights/pi0`, `logging.enabled: false`.

## Submission & Deployment Repos

- **Public submission policy repo (code link):** [Sahanave/rc-qwen-pi0-policy](https://github.com/Sahanave/rc-qwen-pi0-policy) (`manifest.json` + `policy/dual_system.py` + `configs/` + `inference/` + `rc_sdk/` + `scripts/`, no weights)
- **Public Hugging Face weights repo (model link):** [Sahana16/rc-qwen-pi0-weights](https://huggingface.co/Sahana16/rc-qwen-pi0-weights) (pinned commit `e9d54afe495874c7cf0288c34852bd211cf6becd`, subfolders `qwen/`, `pi0/`, `paligemma_tokenizer/`)

### Rebuild & verify submission
```sh
# 1. Re-package weights to Hugging Face and run offline selftest on Modal
modal run training-ideas/modal_app/package_weights_app.py \
  --repo-id Sahana16/rc-qwen-pi0-weights

# 2. Assemble the clean submission repo directory (ready to push to Sahanave/rc-qwen-pi0-policy)
python3 training-ideas/scripts/build_submission_repo.py --out-dir /tmp/rc-qwen-pi0-policy

# 3. Verify the exact public GitHub repo + public HF commit offline on Modal
modal run training-ideas/modal_app/package_weights_app.py::verify_hf_revision_selftest \
  --repo-id Sahana16/rc-qwen-pi0-weights \
  --revision e9d54afe495874c7cf0288c34852bd211cf6becd
```
