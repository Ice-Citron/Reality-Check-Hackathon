# Public practice — fine-tuned π₀

- Submission commit: [2f2c98f9784af6d0b72e33a6ca554e46c81c6949](https://github.com/Sahanave/rc-qwen-pi0-policy/commit/2f2c98f9784af6d0b72e33a6ca554e46c81c6949)
- Model: [56f6d87016b380b3bbe654bb7c3e4521f1cf9fe5](https://huggingface.co/Sahana16/rc-qwen-pi0-weights/tree/56f6d87016b380b3bbe654bb7c3e4521f1cf9fe5)
- Published policy image: `ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4`
- Renderers: egl
- Actor-only defaults. The Modal harness uses the public engine, published policy runtime and judged checks and settings. GPU usage is sampled at device level and can include the engine renderer.

All 16 repetitions reached 1,200 steps without an inference timeout or a reported failure code, but none earned points. Five repetitions crossed the 150 N simulated TCP force limit (161–378 N); the policy is not validated for real-arm use.

[Watch bolt-to-tray, seed 0](https://raw.githack.com/Ice-Citron/Reality-Check-Hackathon/sahana-branch/training-ideas/results/practice-2f2c98f9784af6d0b72e33a6ca554e46c81c6949/seed-drawn/bolt_to_tray/0/bolt_to_tray-seed-0.mp4). The tables link to each run's MP4.

## Seed-drawn rooms

| Task | Seed | Room | Score | Steps | Result | Ready (s) | /act p50/p95/max (ms) | /act (s) | CPU/GPU peak (MiB) |
| --- | ---: | --- | ---: | ---: | --- | ---: | --- | ---: | --- |
| [bolt_to_tray](seed-drawn/bolt_to_tray/0/bolt_to_tray-seed-0.mp4) | 0 | office | 0.0 | 1200 | unfinished | 136.96 | 264.1/268.2/268.9 | 19.799 | 8765.3/16880.0 |
| [bolt_to_tray](seed-drawn/bolt_to_tray/1/bolt_to_tray-seed-1.mp4) | 1 | real_cell | 0.0 | 1200 | unfinished | 138.81 | 263.7/271.8/274.9 | 19.878 | 9245.98/17125.0 |
| [bolt_to_tray](seed-drawn/bolt_to_tray/2/bolt_to_tray-seed-2.mp4) | 2 | industrial_bay | 0.0 | 1200 | unfinished | 139.01 | 266.4/271.8/272.1 | 19.987 | 8769.63/16881.0 |
| [bolt_to_tray](seed-drawn/bolt_to_tray/3/bolt_to_tray-seed-3.mp4) | 3 | workshop | 0.0 | 1200 | unfinished | 135.79 | 260.9/284.7/293.9 | 19.691 | 8764.78/17124.0 |
| [bolt_and_nut_to_fixture](seed-drawn/bolt_and_nut_to_fixture/0/bolt_and_nut_to_fixture-seed-0.mp4) | 0 | office | 0.0 | 1200 | unfinished | 138.96 | 271.1/278.2/280.3 | 20.368 | 8823.55/16880.0 |
| [bolt_and_nut_to_fixture](seed-drawn/bolt_and_nut_to_fixture/1/bolt_and_nut_to_fixture-seed-1.mp4) | 1 | real_cell | 0.0 | 1200 | unfinished | 135.68 | 266.6/270.7/273.2 | 20.004 | 9244.29/16884.0 |
| [bolt_and_nut_to_fixture](seed-drawn/bolt_and_nut_to_fixture/2/bolt_and_nut_to_fixture-seed-2.mp4) | 2 | industrial_bay | 0.0 | 1200 | unfinished; safety notice | 136.96 | 272.6/281.3/284.5 | 20.457 | 8792.36/16877.0 |
| [bolt_and_nut_to_fixture](seed-drawn/bolt_and_nut_to_fixture/3/bolt_and_nut_to_fixture-seed-3.mp4) | 3 | workshop | 0.0 | 1200 | unfinished | 136.04 | 265.0/269.4/271.0 | 19.902 | 8769.79/16881.0 |

- bolt_to_tray: 0.000000 points
- bolt_and_nut_to_fixture: 0.000000 points

**VERDICT: public mean 0.000000 pts · 8 repetitions · 0 with clamps · 1 with safety notices**

## Forced scanned real cell

| Task | Seed | Room | Score | Steps | Result | Ready (s) | /act p50/p95/max (ms) | /act (s) | CPU/GPU peak (MiB) |
| --- | ---: | --- | ---: | ---: | --- | ---: | --- | ---: | --- |
| [bolt_to_tray](real_cell/bolt_to_tray/0/bolt_to_tray-seed-0.mp4) | 0 | real_cell | 0.0 | 1200 | unfinished; safety notice | 147.53 | 469.1/578.8/640.6 | 35.023 | 9329.95/16885.0 |
| [bolt_to_tray](real_cell/bolt_to_tray/1/bolt_to_tray-seed-1.mp4) | 1 | real_cell | 0.0 | 1200 | unfinished | 136.04 | 269.4/273.6/274.4 | 20.172 | 8764.96/17129.0 |
| [bolt_to_tray](real_cell/bolt_to_tray/2/bolt_to_tray-seed-2.mp4) | 2 | real_cell | 0.0 | 1200 | unfinished | 147.35 | 320.5/341.9/426.6 | 24.351 | 8795.5/16880.0 |
| [bolt_to_tray](real_cell/bolt_to_tray/3/bolt_to_tray-seed-3.mp4) | 3 | real_cell | 0.0 | 1200 | unfinished; safety notice | 145.03 | 324.2/335.4/359.2 | 24.354 | 8771.48/17123.0 |
| [bolt_and_nut_to_fixture](real_cell/bolt_and_nut_to_fixture/0/bolt_and_nut_to_fixture-seed-0.mp4) | 0 | real_cell | 0.0 | 1200 | unfinished | 134.92 | 272.7/278.4/294.9 | 20.491 | 9268.02/16885.0 |
| [bolt_and_nut_to_fixture](real_cell/bolt_and_nut_to_fixture/1/bolt_and_nut_to_fixture-seed-1.mp4) | 1 | real_cell | 0.0 | 1200 | unfinished; safety notice | 141.47 | 328.7/342.9/355.9 | 24.688 | 8878.11/16880.0 |
| [bolt_and_nut_to_fixture](real_cell/bolt_and_nut_to_fixture/2/bolt_and_nut_to_fixture-seed-2.mp4) | 2 | real_cell | 0.0 | 1200 | unfinished | 139.06 | 270.3/290.1/301.4 | 20.382 | 8765.55/16881.0 |
| [bolt_and_nut_to_fixture](real_cell/bolt_and_nut_to_fixture/3/bolt_and_nut_to_fixture-seed-3.mp4) | 3 | real_cell | 0.0 | 1200 | unfinished; safety notice | 135.93 | 270.7/275.8/278.2 | 20.314 | 8762.6/16885.0 |

- bolt_to_tray: 0.000000 points
- bolt_and_nut_to_fixture: 0.000000 points

**VERDICT: public mean 0.000000 pts · 8 repetitions · 0 with clamps · 4 with safety notices**
