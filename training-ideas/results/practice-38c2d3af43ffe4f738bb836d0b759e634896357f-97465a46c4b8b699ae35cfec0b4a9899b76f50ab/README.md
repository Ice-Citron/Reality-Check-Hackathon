# Judged public practice — π0.5 step 2,500

Policy: [38c2d3af43ffe4f738bb836d0b759e634896357f](https://github.com/Sahanave/rc-qwen-pi0-policy/commit/38c2d3af43ffe4f738bb836d0b759e634896357f)
Weights: [97465a46c4b8b699ae35cfec0b4a9899b76f50ab](https://huggingface.co/Sahana16/rc-qwen-pi0-weights/tree/97465a46c4b8b699ae35cfec0b4a9899b76f50ab)
Published policy image: `ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4`

Each repetition ran against the public practice engine with Qwen disabled and a 90-second cumulative /act budget. GPU memory is measured at the device level.
Three repetitions were retried with OSMesa after EGL engine disconnects: seed-drawn fixture seed 2, forced `real_cell` fixture seed 3, and forced `real_cell` tray seed 0. The table and files show the scored retries.

| Mode | Task | Seed | Room | Points | Success | Steps | /act (s) | GPU / renderer | Peak CPU / GPU MiB | Peak force N | Video | Verdict |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: | --- | ---: | ---: | --- | --- |
| seed-drawn | bolt_to_tray | 0 | office | 0.000000 | no | 1200 | 20.338 | NVIDIA H100 80GB HBM3 / egl | 9360.2 / 17569.0 | 454.6 | [MP4](seed-drawn/bolt_to_tray/0/bolt_to_tray-seed-0.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 1 safety notice](seed-drawn/bolt_to_tray/0/practice.txt) |
| seed-drawn | bolt_to_tray | 1 | real_cell | 0.000000 | no | 1200 | 20.470 | NVIDIA H100 80GB HBM3 / egl | 9366.03 / 17815.0 | 89.4 | [MP4](seed-drawn/bolt_to_tray/1/bolt_to_tray-seed-1.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 0 safety notices](seed-drawn/bolt_to_tray/1/practice.txt) |
| seed-drawn | bolt_to_tray | 2 | industrial_bay | 0.000000 | no | 1200 | 19.611 | NVIDIA H100 80GB HBM3 / egl | 9363.02 / 17569.0 | 348.4 | [MP4](seed-drawn/bolt_to_tray/2/bolt_to_tray-seed-2.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 1 safety notice](seed-drawn/bolt_to_tray/2/practice.txt) |
| seed-drawn | bolt_to_tray | 3 | workshop | 0.000000 | no | 1200 | 18.447 | NVIDIA H100 80GB HBM3 / egl | 9857.07 / 17815.0 | 241.5 | [MP4](seed-drawn/bolt_to_tray/3/bolt_to_tray-seed-3.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 1 safety notice](seed-drawn/bolt_to_tray/3/practice.txt) |
| seed-drawn | bolt_and_nut_to_fixture | 0 | office | 0.000000 | no | 1200 | 20.508 | NVIDIA H100 80GB HBM3 / egl | 9366.11 / 17685.0 | 60.2 | [MP4](seed-drawn/bolt_and_nut_to_fixture/0/bolt_and_nut_to_fixture-seed-0.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 0 safety notices](seed-drawn/bolt_and_nut_to_fixture/0/practice.txt) |
| seed-drawn | bolt_and_nut_to_fixture | 1 | real_cell | 0.000000 | no | 1200 | 20.946 | NVIDIA H100 80GB HBM3 / egl | 9360.96 / 17573.0 | 115.7 | [MP4](seed-drawn/bolt_and_nut_to_fixture/1/bolt_and_nut_to_fixture-seed-1.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 0 safety notices](seed-drawn/bolt_and_nut_to_fixture/1/practice.txt) |
| seed-drawn | bolt_and_nut_to_fixture | 2 | industrial_bay | 0.000000 | no | 1200 | 22.977 | NVIDIA H100 80GB HBM3 / osmesa | 9365.38 / 17189.0 | 32.8 | [MP4](seed-drawn/bolt_and_nut_to_fixture/2/bolt_and_nut_to_fixture-seed-2.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 0 safety notices](seed-drawn/bolt_and_nut_to_fixture/2/practice.txt) |
| seed-drawn | bolt_and_nut_to_fixture | 3 | workshop | 0.000000 | no | 1200 | 18.361 | NVIDIA H100 80GB HBM3 / egl | 9366.01 / 17569.0 | 427.3 | [MP4](seed-drawn/bolt_and_nut_to_fixture/3/bolt_and_nut_to_fixture-seed-3.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 1 safety notice](seed-drawn/bolt_and_nut_to_fixture/3/practice.txt) |
| real_cell | bolt_to_tray | 0 | real_cell | 0.000000 | no | 1200 | 20.590 | NVIDIA H100 80GB HBM3 / osmesa | 9367.44 / 17189.0 | 240.1 | [MP4](real_cell/bolt_to_tray/0/bolt_to_tray-seed-0.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 1 safety notice](real_cell/bolt_to_tray/0/practice.txt) |
| real_cell | bolt_to_tray | 1 | real_cell | 0.000000 | no | 1200 | 20.457 | NVIDIA H100 80GB HBM3 / egl | 9363.3 / 17815.0 | 81.1 | [MP4](real_cell/bolt_to_tray/1/bolt_to_tray-seed-1.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 0 safety notices](real_cell/bolt_to_tray/1/practice.txt) |
| real_cell | bolt_to_tray | 2 | real_cell | 0.000000 | no | 1200 | 20.977 | NVIDIA H100 80GB HBM3 / egl | 9848.69 / 17573.0 | 78.5 | [MP4](real_cell/bolt_to_tray/2/bolt_to_tray-seed-2.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 0 safety notices](real_cell/bolt_to_tray/2/practice.txt) |
| real_cell | bolt_to_tray | 3 | real_cell | 0.000000 | no | 1200 | 24.076 | NVIDIA H100 80GB HBM3 / egl | 9398.73 / 17815.0 | 33.2 | [MP4](real_cell/bolt_to_tray/3/bolt_to_tray-seed-3.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 0 safety notices](real_cell/bolt_to_tray/3/practice.txt) |
| real_cell | bolt_and_nut_to_fixture | 0 | real_cell | 0.232189 | no | 1200 | 21.412 | NVIDIA H100 80GB HBM3 / egl | 9366.94 / 17574.0 | 73.3 | [MP4](real_cell/bolt_and_nut_to_fixture/0/bolt_and_nut_to_fixture-seed-0.mp4) | [VERDICT: public mean 0.23 pts · 1 repetition · 0 with clamps · 0 safety notices](real_cell/bolt_and_nut_to_fixture/0/practice.txt) |
| real_cell | bolt_and_nut_to_fixture | 1 | real_cell | 0.000000 | no | 1200 | 18.578 | NVIDIA H100 80GB HBM3 / egl | 9364.43 / 17581.0 | 74.7 | [MP4](real_cell/bolt_and_nut_to_fixture/1/bolt_and_nut_to_fixture-seed-1.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 0 safety notices](real_cell/bolt_and_nut_to_fixture/1/practice.txt) |
| real_cell | bolt_and_nut_to_fixture | 2 | real_cell | 0.000000 | no | 1200 | 26.818 | NVIDIA H100 80GB HBM3 / egl | 10004.18 / 17573.0 | 118.4 | [MP4](real_cell/bolt_and_nut_to_fixture/2/bolt_and_nut_to_fixture-seed-2.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 0 safety notices](real_cell/bolt_and_nut_to_fixture/2/practice.txt) |
| real_cell | bolt_and_nut_to_fixture | 3 | real_cell | 0.132562 | no | 1200 | 19.964 | NVIDIA H100 80GB HBM3 / osmesa | 9857.04 / 17189.0 | 77.8 | [MP4](real_cell/bolt_and_nut_to_fixture/3/bolt_and_nut_to_fixture-seed-3.mp4) | [VERDICT: public mean 0.13 pts · 1 repetition · 0 with clamps · 0 safety notices](real_cell/bolt_and_nut_to_fixture/3/practice.txt) |

## Matrix summary

- seed-drawn, bolt_to_tray: 0.000000 mean points.
- seed-drawn, bolt_and_nut_to_fixture: 0.000000 mean points.
- real_cell, bolt_to_tray: 0.000000 mean points.
- real_cell, bolt_and_nut_to_fixture: 0.091188 mean points.
- Overall: 0.022797 mean points; 0/16 successful; 5/16 with safety notices.
- /act budget used: 18.361–26.818 s.
- Peak CPU across repetitions: 9360–10004 MiB; peak device GPU: 17189–17815 MiB.
