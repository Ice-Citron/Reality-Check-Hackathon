# Judged public practice — π0.5 step 2,000

Policy: [38c2d3af43ffe4f738bb836d0b759e634896357f](https://github.com/Sahanave/rc-qwen-pi0-policy/commit/38c2d3af43ffe4f738bb836d0b759e634896357f)
Weights: [08c0ab1ea8151d30c0045a68b1b7b3c88f6a9bca](https://huggingface.co/Sahana16/rc-qwen-pi0-weights/tree/08c0ab1ea8151d30c0045a68b1b7b3c88f6a9bca)
Published policy image: `ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4`

Each repetition ran against the public practice engine with Qwen disabled and a 90-second cumulative /act budget. GPU memory is measured at the device level.
The forced `real_cell` fixture run at seed 3 was retried with OSMesa after an EGL engine disconnect; the table and files show the scored retry.

| Mode | Task | Seed | Room | Points | Success | Steps | /act (s) | GPU / renderer | Peak CPU / GPU MiB | Peak force N | Video | Verdict |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: | --- | ---: | ---: | --- | --- |
| seed-drawn | bolt_to_tray | 0 | office | 0.000000 | no | 1200 | 22.355 | NVIDIA H200 / egl | 9366.38 / 17569.0 | 191.6 | [MP4](seed-drawn/bolt_to_tray/0/bolt_to_tray-seed-0.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 1 safety notice](seed-drawn/bolt_to_tray/0/practice.txt) |
| seed-drawn | bolt_to_tray | 1 | real_cell | 0.000000 | no | 1200 | 33.684 | NVIDIA A100-SXM4-80GB / egl | 9263.5 / 17612.0 | 132.3 | [MP4](seed-drawn/bolt_to_tray/1/bolt_to_tray-seed-1.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 0 safety notices](seed-drawn/bolt_to_tray/1/practice.txt) |
| seed-drawn | bolt_to_tray | 2 | industrial_bay | 0.000000 | no | 1200 | 22.656 | NVIDIA L40S / egl | 9251.31 / 17379.0 | 120.9 | [MP4](seed-drawn/bolt_to_tray/2/bolt_to_tray-seed-2.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 0 safety notices](seed-drawn/bolt_to_tray/2/practice.txt) |
| seed-drawn | bolt_to_tray | 3 | workshop | 0.000000 | no | 1200 | 18.338 | NVIDIA H100 80GB HBM3 / egl | 9361.57 / 17815.0 | 0.0 | [MP4](seed-drawn/bolt_to_tray/3/bolt_to_tray-seed-3.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 0 safety notices](seed-drawn/bolt_to_tray/3/practice.txt) |
| seed-drawn | bolt_and_nut_to_fixture | 0 | office | 0.121532 | no | 1200 | 21.796 | NVIDIA H200 / egl | 9363.36 / 17569.0 | 77.2 | [MP4](seed-drawn/bolt_and_nut_to_fixture/0/bolt_and_nut_to_fixture-seed-0.mp4) | [VERDICT: public mean 0.12 pts · 1 repetition · 0 with clamps · 0 safety notices](seed-drawn/bolt_and_nut_to_fixture/0/practice.txt) |
| seed-drawn | bolt_and_nut_to_fixture | 1 | real_cell | 0.000000 | no | 1200 | 21.570 | NVIDIA H200 / egl | 9363.33 / 17575.0 | 400.9 | [MP4](seed-drawn/bolt_and_nut_to_fixture/1/bolt_and_nut_to_fixture-seed-1.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 1 safety notice](seed-drawn/bolt_and_nut_to_fixture/1/practice.txt) |
| seed-drawn | bolt_and_nut_to_fixture | 2 | industrial_bay | 0.000000 | no | 1200 | 33.869 | NVIDIA A100-SXM4-80GB / egl | 9761.52 / 17365.0 | 120.2 | [MP4](seed-drawn/bolt_and_nut_to_fixture/2/bolt_and_nut_to_fixture-seed-2.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 0 safety notices](seed-drawn/bolt_and_nut_to_fixture/2/practice.txt) |
| seed-drawn | bolt_and_nut_to_fixture | 3 | workshop | 0.000000 | no | 1200 | 27.566 | NVIDIA H100 80GB HBM3 / egl | 10013.57 / 17569.0 | 339.2 | [MP4](seed-drawn/bolt_and_nut_to_fixture/3/bolt_and_nut_to_fixture-seed-3.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 1 safety notice](seed-drawn/bolt_and_nut_to_fixture/3/practice.txt) |
| real_cell | bolt_to_tray | 0 | real_cell | 0.000000 | no | 1200 | 37.994 | NVIDIA A100 80GB PCIe / egl | 9263.8 / 17369.0 | 124.2 | [MP4](real_cell/bolt_to_tray/0/bolt_to_tray-seed-0.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 0 safety notices](real_cell/bolt_to_tray/0/practice.txt) |
| real_cell | bolt_to_tray | 1 | real_cell | 0.000000 | no | 1200 | 18.521 | NVIDIA H100 80GB HBM3 / egl | 9362.84 / 17815.0 | 129.6 | [MP4](real_cell/bolt_to_tray/1/bolt_to_tray-seed-1.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 0 safety notices](real_cell/bolt_to_tray/1/practice.txt) |
| real_cell | bolt_to_tray | 2 | real_cell | 0.000000 | no | 1200 | 24.565 | NVIDIA H100 80GB HBM3 / egl | 9397.38 / 17573.0 | 214.6 | [MP4](real_cell/bolt_to_tray/2/bolt_to_tray-seed-2.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 1 safety notice](real_cell/bolt_to_tray/2/practice.txt) |
| real_cell | bolt_to_tray | 3 | real_cell | 0.000000 | no | 1200 | 22.652 | NVIDIA H100 80GB HBM3 / egl | 9362.35 / 17815.0 | 90.8 | [MP4](real_cell/bolt_to_tray/3/bolt_to_tray-seed-3.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 0 safety notices](real_cell/bolt_to_tray/3/practice.txt) |
| real_cell | bolt_and_nut_to_fixture | 0 | real_cell | 0.000000 | no | 1200 | 21.956 | NVIDIA H100 80GB HBM3 / egl | 9367.34 / 17573.0 | 399.3 | [MP4](real_cell/bolt_and_nut_to_fixture/0/bolt_and_nut_to_fixture-seed-0.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 1 safety notice](real_cell/bolt_and_nut_to_fixture/0/practice.txt) |
| real_cell | bolt_and_nut_to_fixture | 1 | real_cell | 0.000000 | no | 1200 | 20.645 | NVIDIA H100 80GB HBM3 / egl | 9366.25 / 17573.0 | 0.0 | [MP4](real_cell/bolt_and_nut_to_fixture/1/bolt_and_nut_to_fixture-seed-1.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 0 safety notices](real_cell/bolt_and_nut_to_fixture/1/practice.txt) |
| real_cell | bolt_and_nut_to_fixture | 2 | real_cell | 0.000000 | no | 1200 | 22.347 | NVIDIA H100 80GB HBM3 / egl | 9363.39 / 17573.0 | 411.5 | [MP4](real_cell/bolt_and_nut_to_fixture/2/bolt_and_nut_to_fixture-seed-2.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 1 safety notice](real_cell/bolt_and_nut_to_fixture/2/practice.txt) |
| real_cell | bolt_and_nut_to_fixture | 3 | real_cell | 0.000000 | no | 1200 | 20.613 | NVIDIA H100 80GB HBM3 / osmesa | 9363.65 / 17189.0 | 234.2 | [MP4](real_cell/bolt_and_nut_to_fixture/3/bolt_and_nut_to_fixture-seed-3.mp4) | [VERDICT: public mean 0.00 pts · 1 repetition · 0 with clamps · 1 safety notice](real_cell/bolt_and_nut_to_fixture/3/practice.txt) |

## Matrix summary

- seed-drawn, bolt_to_tray: 0.000000 mean points.
- seed-drawn, bolt_and_nut_to_fixture: 0.030383 mean points.
- real_cell, bolt_to_tray: 0.000000 mean points.
- real_cell, bolt_and_nut_to_fixture: 0.000000 mean points.
- Overall: 0.007596 mean points; 0/16 successful; 7/16 with safety notices.
- /act budget used: 18.338–37.994 s.
- Peak CPU across repetitions: 9251–10014 MiB; peak device GPU: 17189–17815 MiB.
