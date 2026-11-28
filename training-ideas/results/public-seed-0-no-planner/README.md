# Public judging rehearsal · Pi0 only · seed 0

This run used the published [submission commit `7b9bbb2`](https://github.com/Sahanave/rc-qwen-pi0-policy/commit/7b9bbb2bf02efa4c03f65af5e52d2e70cdfb111d) with Qwen off by default. Pi0 received the original simulator task instruction, current camera views and proprioception, not a Qwen-written subtask. The [pinned weights](https://huggingface.co/Sahana16/rc-qwen-pi0-weights/tree/e9d54afe495874c7cf0288c34852bd211cf6becd) still contain the unfine-tuned `lerobot/pi0_base` checkpoint.

Both public MuJoCo tasks ran offline in the v13 policy image on separate Modal A100-80GB workers. The same pinned submission and weights were used for the offline self-test. See [report.json](report.json) for per-call timings, setup, and artifact provenance. These are rehearsal scores, not leaderboard scores.

## View the videos

[Watch both videos via raw.githack.com](https://raw.githack.com/Ice-Citron/Reality-Check-Hackathon/sahana-branch/training-ideas/results/public-seed-0-no-planner/index.html). If prompted, choose **Open the page**.

- Bolt to tray: [MP4 via raw.githack.com](https://raw.githack.com/Ice-Citron/Reality-Check-Hackathon/sahana-branch/training-ideas/results/public-seed-0-no-planner/bolt_to_tray-seed-0.mp4) · [Download from GitHub](bolt_to_tray-seed-0.mp4?raw=true)
- Bolt and nut to fixture: [MP4 via raw.githack.com](https://raw.githack.com/Ice-Citron/Reality-Check-Hackathon/sahana-branch/training-ideas/results/public-seed-0-no-planner/bolt_and_nut_to_fixture-seed-0.mp4) · [Download from GitHub](bolt_and_nut_to_fixture-seed-0.mp4?raw=true)

To watch offline, open `index.html` with both MP4s alongside it. Playback shows the left camera at simulation speed, not inference speed.

## Results vs. the original Qwen-enabled rehearsal

Both Pi0-only repetitions reached the full **1,200 steps (60 simulated seconds)** using about **37 of 90 seconds** of cumulative `/act` time. **Neither policy scored on either task.** The new run isolates a faster baseline for the unfine-tuned actor; it does not test whether a fine-tuned actor benefits from a planner.

| Task | Policy | Score | Steps | Simulated time | `/act` calls | Charged / budget |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Bolt to tray | Qwen + Pi0 | 0.0 | 672 | 33.60 s | 42 | 90.000 / 90 s |
| Bolt to tray | Pi0 only | 0.0 | 1,200 | 60.00 s | 75 | 37.346 / 90 s |
| Bolt and nut to fixture | Qwen + Pi0 | 0.0 | 832 | 41.60 s | 52 | 90.000 / 90 s |
| Bolt and nut to fixture | Pi0 only | 0.0 | 1,200 | 60.00 s | 75 | 37.219 / 90 s |

| Task | Policy | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) | Peak policy RSS (MiB) | Peak GPU used (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bolt to tray | Qwen + Pi0 | 2,138.5 | 451.9 | 3,921.9 | 4,000.8 | 8,790.52 | 24,363 |
| Bolt to tray | Pi0 only | 497.9 | 492.2 | 547.6 | 587.1 | 9,354.70 | 16,487 |
| Bolt and nut to fixture | Qwen + Pi0 | 1,695.4 | 449.6 | 4,165.4 | 4,176.2 | 9,896.40 | 24,363 |
| Bolt and nut to fixture | Pi0 only | 496.3 | 493.7 | 522.2 | 580.6 | 8,946.44 | 16,487 |

The original [planner-on results](../public-seed-0-metrics/) predate the replan cooldown change. The comparison uses the same image, weights, GPU type and seeds, but was run at separate times and is not a benchmark against the newer cooldown. Reported latencies cover completed calls. Memory peaks were sampled every 0.5 s; GPU usage is device-wide. Readiness and warm-up are outside the `/act` budget.

The [Modal run](https://modal.com/apps/venkatesh-sahana1606/main/ap-waHRX20YyBgZ7xpOxT6YVh) executed the self-test and two episodes in parallel on separate network-blocked workers. The self-test reported `10 passed · 0 skipped · 0 notes` and `ALL PASS`.
