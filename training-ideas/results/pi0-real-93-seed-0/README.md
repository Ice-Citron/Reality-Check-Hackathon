# Fine-tuned pi0 public judging rehearsal · seed 0

This run evaluates the fine-tuned pi0 actor **without Qwen** on the two
public MuJoCo tasks. The actor receives the original task instruction
from the engine. The scorer is engine-v2 in the v13 policy runtime on a
Modal A100-80GB. These are public rehearsal scores, not leaderboard scores.

## Training

- Base: [`lerobot/pi0_base` at `6e245399`](https://huggingface.co/lerobot/pi0_base/tree/6e245399ad403ccf02b8112b73cfdc2633068f38).
- Data: [`w3joe/reality-check-dataset` at `2eb5cd59`](https://huggingface.co/datasets/w3joe/reality-check-dataset/tree/2eb5cd598faf0d3289081b6f3a0e5fbc12bc406f),
  93 real episodes, 23,121 frames, 20 Hz.
- Checkpoint: `rc-hackathon-data:/pi0-finetune/pi0-real-93-seed-0/weights/pi0`.
  The saved processors' seven state and seven action means and standard
  deviations match the dataset metadata.
- Published weights: [`Sahana16/rc-qwen-pi0-weights` at `56f6d870`](https://huggingface.co/Sahana16/rc-qwen-pi0-weights/tree/56f6d87016b380b3bbe654bb7c3e4521f1cf9fe5/pi0).
  All eight inference files, including the tokenizer artifact, match the
  rehearsed volume export by SHA-256. The previously submitted revision is
  unchanged and still reachable.
- Training: 3,000 updates, batch size 8, seed 0, bf16 mixed precision,
  gradient checkpointing, and a frozen PaliGemma backbone. The Gemma
  action expert and projections account for 578 million trainable parameters
  out of 4.03 billion. AdamW used a peak learning rate of `2.5e-5`, cosine
  decay to `2.5e-6`, 100 effective warmup steps, `betas=(0.9, 0.95)`,
  `eps=1e-8`, weight decay 0.01, and gradient clipping at 1.0. Four workers
  decoded the dataset with PyAV.
- Actions: 16 steps per chunk, trained on absolute joint targets and
  gripper commands. The actor converts joints to speed-limited deltas.

![Flow-matching training loss over 3,000 updates](training_curve.png)

[Download the training loss CSV](training_curve.csv). The loss is the
average over each 25-update window, not a validation metric.

| Update | Training loss |
| ---: | ---: |
| 25 | 0.7416 |
| 100 | 0.1370 |
| 500 | 0.1095 |
| 1,000 | 0.0805 |
| 1,500 | 0.0688 |
| 2,000 | 0.0618 |
| 2,500 | 0.0435 |
| 3,000 | 0.0522 |

## Rehearsal videos

[Open the video player](index.html) or download the MP4s:
[Bolt to tray](bolt_to_tray-seed-0.mp4?raw=true) ·
[Bolt and nut to fixture](bolt_and_nut_to_fixture-seed-0.mp4?raw=true).
The videos show the left camera at 20 frames per simulated second; playback
duration is not inference time. See [report.json](report.json) for the raw
rehearsal measurements.

## Scores

**Public-task mean: 0.0 points.** Neither task completed, but both ran for the
full 1,200 steps (60 simulated seconds) without hitting the 90-second cumulative
`/act` budget. The [zero-shot baseline](../public-seed-0-metrics/) also scored
0.0 on both tasks, but reached the `/act` budget first.

| Task (seed 0) | Zero-shot score | Fine-tuned score | Zero-shot steps | Fine-tuned steps |
| --- | ---: | ---: | ---: | ---: |
| Bolt to tray | 0.0 | 0.0 | 672 | 1,200 |
| Bolt and nut to fixture | 0.0 | 0.0 | 832 | 1,200 |

## Latency

| Task | Calls | Mean | p50 | p95 | Max | Charged / budget | Zero-shot mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bolt to tray | 75 | 432.1 ms | 432.4 ms | 446.1 ms | 469.1 ms | 32.408 / 90 s | 2,138.5 ms |
| Bolt and nut to fixture | 75 | 428.8 ms | 428.9 ms | 443.0 ms | 443.6 ms | 32.159 / 90 s | 1,695.4 ms |

Load to readiness took 144.79 s and 126.22 s, respectively. Three warm-up
calls took another 1.47 s and 1.35 s, respectively. Neither is charged to the
repetition.

## Peak memory

| Task | Zero-shot CPU RSS | Fine-tuned CPU RSS | Zero-shot GPU used | Fine-tuned GPU used |
| --- | ---: | ---: | ---: | ---: |
| Bolt to tray | 8,790.52 MiB | 8,782.54 MiB | 24,363 MiB | 16,487 MiB |
| Bolt and nut to fixture | 9,896.40 MiB | 8,776.02 MiB | 24,363 MiB | 16,487 MiB |

CPU RSS sums the policy process tree; GPU usage is device-wide and includes
cached allocations. Peaks were sampled every 0.5 s. The zero-shot baseline
used Qwen, while this rehearsal disabled it and used a different actor adapter.
The speed and memory differences cannot be attributed to fine-tuning alone.
