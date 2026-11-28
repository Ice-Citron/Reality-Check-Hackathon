# Public judging rehearsal · seed 0 · planner cooldown

Both public tasks reached **1,200 steps (60.0 simulated seconds)** within the
90-second cumulative `/act` budget. Neither task succeeded; the mean score was
still 0.0. The cooldown reduced total inference time, not the latency of an
individual Qwen call.

| Task | Run | Result | Steps | Calls | Mean (ms) | p50 (ms) | p95 (ms) | Charged / budget (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bolt to tray | Baseline | `act_budget_exceeded` | 672 | 42 | 2,138.5 | 451.9 | 3,921.9 | 90.000 / 90 |
| Bolt to tray | Cooldown | 60.0 s sim limit | 1,200 | 75 | 945.0 | 496.6 | 4,267.8 | 70.872 / 90 |
| Bolt and nut to fixture | Baseline | `act_budget_exceeded` | 832 | 52 | 1,695.4 | 449.6 | 4,165.4 | 90.000 / 90 |
| Bolt and nut to fixture | Cooldown | 60.0 s sim limit | 1,200 | 75 | 932.9 | 499.2 | 4,528.3 | 69.967 / 90 |

The judged policy plans on episode start, permits replanning on status or gripper
changes after at least eight actor chunks, and otherwise replans after 12 chunks.
It still returns up to 16 pi0 actions per call. The [baseline](../public-seed-0-metrics/)
and [rerun](report.json) used the same rehearsal harness, A100-80GB GPU, pinned
v13 policy image, and weight snapshot (`e9d54afe`). Startup and warm-up calls are
not charged to the repetition.

- [Modal rehearsal run](https://modal.com/apps/venkatesh-sahana1606/main/ap-Ox1PcQ9w0X3FFWAEDhXN2T)
- [Offline self-test](https://modal.com/apps/venkatesh-sahana1606/main/ap-oeN0G7NG9SumoaeVIKXKOp): `ALL PASS`
- Rehearsal videos: [Bolt to tray](bolt_to_tray-seed-0.mp4), [Bolt and nut to fixture](bolt_and_nut_to_fixture-seed-0.mp4)
