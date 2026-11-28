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
- `tests/test_pipeline.py` — local unit & schema v3 contract tests.

## Quickstart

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
