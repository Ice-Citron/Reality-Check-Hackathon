# Fine-tuned pi0 actor-only rehearsal from Hugging Face · seed 0

This offline run used the v13 policy runtime and engine-v2 scorer on a Modal
A100-80GB, with Qwen disabled. It pulled the
[`f5fcdc38` weights snapshot](https://huggingface.co/Sahana16/rc-qwen-pi0-weights/tree/f5fcdc3861fd34219b535193a628d9402749a3e1).
The [final published revision, `56f6d870`](https://huggingface.co/Sahana16/rc-qwen-pi0-weights/tree/56f6d87016b380b3bbe654bb7c3e4521f1cf9fe5),
has identical inference files; it scopes the tokenizer LFS rule to `pi0/`.

[Video player](index.html) · [Bolt to tray MP4](bolt_to_tray-seed-0.mp4?raw=true) ·
[Bolt and nut to fixture MP4](bolt_and_nut_to_fixture-seed-0.mp4?raw=true) ·
[Raw report](report.json) · [Modal run](https://modal.com/apps/venkatesh-sahana1606/main/ap-4FNoZSbePInaQPOBD5PgoA)

## Scores

**Public-task mean: 0.095694 points.** Both repetitions reached 1,200 steps
(60 simulated seconds) without hitting the `/act` budget. Neither task
completed; the fixture run earned partial credit.

| Task | Hub score | Volume score | Steps | Completed |
| --- | ---: | ---: | ---: | --- |
| Bolt to tray | 0.0000 | 0.0000 | 1,200 | No |
| Bolt and nut to fixture | 0.1914 | 0.0000 | 1,200 | No |

## Latency and peak memory

| Task | Calls | Mean | p50 | p95 | Max | Charged / budget | CPU RSS | GPU used |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bolt to tray | 75 | 497.3 ms | 493.3 ms | 533.7 ms | 539.8 ms | 37.295 / 90 s | 8,805.09 MiB | 16,487 MiB |
| Bolt and nut to fixture | 75 | 495.5 ms | 492.3 ms | 522.9 ms | 558.9 ms | 37.163 / 90 s | 8,779.43 MiB | 16,487 MiB |

Compared with the [volume rehearsal](../pi0-real-93-seed-0/), GPU usage and
step counts matched, mean call latency was about 65–67 ms higher, and the
fixture score differed despite matching inference files. Seed 0 labels the
public task setup; these measurements are not a determinism claim.
