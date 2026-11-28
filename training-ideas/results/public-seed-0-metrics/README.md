# Public judging rehearsal · seed 0

This run evaluated the public MuJoCo tasks on a Modal A100-80GB GPU using
the published v13 policy runtime, a pinned
[Hugging Face weight snapshot](https://huggingface.co/Sahana16/rc-qwen-pi0-weights/tree/e9d54afe495874c7cf0288c34852bd211cf6becd),
and the engine-v2 scorer. These are rehearsal scores for the public tasks only,
not the hackathon leaderboard score. See [report.json](report.json) for full
measurements, image and weight revisions, and example dataset recordings.

## View the videos

[Open the video player on raw.githack.com](https://raw.githack.com/Ice-Citron/Reality-Check-Hackathon/devin/judging-rehearsal/training-ideas/results/public-seed-0-metrics/index.html)
and select **Open the page** if you see an external-content notice. The MP4s
are also available directly:

- Bolt to tray: [MP4 via raw.githack.com](https://raw.githack.com/Ice-Citron/Reality-Check-Hackathon/devin/judging-rehearsal/training-ideas/results/public-seed-0-metrics/bolt_to_tray-seed-0.mp4) · [Download from GitHub](bolt_to_tray-seed-0.mp4?raw=true)
- Bolt and nut to fixture: [MP4 via raw.githack.com](https://raw.githack.com/Ice-Citron/Reality-Check-Hackathon/devin/judging-rehearsal/training-ideas/results/public-seed-0-metrics/bolt_and_nut_to_fixture-seed-0.mp4) · [Download from GitHub](bolt_and_nut_to_fixture-seed-0.mp4?raw=true)

These URLs use the pushed `devin/judging-rehearsal` branch. After merging,
replace `devin/judging-rehearsal` in the URLs with `sahana-branch`. To watch
offline, download the folder and open its `index.html` with both MP4s next to
it. The videos show the left camera at 20 frames per simulated second;
playback duration is not inference time.

## Scores

**Public-task mean: 0.0 points.** Both repetitions stopped at the 90-second
cumulative `/act` limit before completing the task.

| Task | Seed | Score | Completed | End reason | Steps | Simulated time |
| --- | ---: | ---: | --- | --- | ---: | ---: |
| Bolt to tray | 0 | 0.0 | No | `act_budget_exceeded` | 672 | 33.60 s |
| Bolt and nut to fixture | 0 | 0.0 | No | `act_budget_exceeded` | 832 | 41.60 s |

## Latency

| Task | Calls measured | Mean | p50 | p95 | Max | Charged / budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bolt to tray | 42 | 2,138.5 ms | 451.9 ms | 3,921.9 ms | 4,000.8 ms | 90.000 / 90 s |
| Bolt and nut to fixture | 52 | 1,695.4 ms | 449.6 ms | 4,165.4 ms | 4,176.2 ms | 90.000 / 90 s |

The latency distribution uses timed calls recorded by the official runner.
The charged time can be higher because a pending call at the deadline
consumes the remaining budget. Load to readiness took 157.65 s for the first
task and 154.93 s for the second; three warm-up calls took another 5.69 s
and 5.91 s, respectively. Neither is charged to the repetition.

## Peak memory

| Task | CPU policy RSS | GPU used |
| --- | ---: | ---: |
| Bolt to tray | 8,790.52 MiB | 24,363 MiB |
| Bolt and nut to fixture | 9,896.40 MiB | 24,363 MiB |

Memory peaks are sampled during each repetition (0.5 s between samples).
CPU RSS sums the policy process tree. GPU usage is device-wide as reported
by `nvidia-smi` on the dedicated GPU and includes cached allocations.
Sampling can miss short-lived peaks.
