# Synthetic data work log

## M0 · 28 November 2026

- Started local `data/synth` at team main `399af82`.
- Checked 13 parts, seven seats, four public rooms and two public tasks.
- The washer has a scored flat-over-hole pose for all three bore sizes.
- The simulator applies the velocity limit after its joint checks.
- The real dataset card reports 90 episodes and 22,410 frames at v3.0.
- Rucha added the reusable offline skill library and pose-noise benchmark.
  M1 must use the same skill through either pose source.
- M1 review gate: 20 accepted episodes, stock LeRobot load, schema proof,
  three three-camera videos and the measured success rate.

## M1 · controller and recorder

- True poses: 20/20 simulator successes on seeds 10000–10019.
- Paired 5 mm and 5° fixed pose errors: 20/20 successes on the same seeds.
- Both tests passed the clamp, decoy and contact-depth filters.
- Seed 10000 succeeded inside the read-only v13 judged image with Docker
  networking disabled, with both pose sources. The public engine was a
  read-only mount for this simulator test.
- Use the real dataset's pinned LeRobot revision with its CPU PyTorch wheel.
  Its NumPy upper bound requires 2.2.6. The public engine project specifies
  2.4.6. Both environments use MuJoCo 4.0.1.
- The M1 recorder streams policy frames to bounded H.264 encoder queues.
  Each completed seed has an atomic checkpoint outside the repository.

## M1 · video review gate

- Recorded 20/20 accepted episodes on consecutive seeds 10000–10019.
  Total: 3,500 frames. Code revision in each sidecar: `aa30ce9`.
- All 20 contain all eight phases. All 20 ended on simulator success.
  Maximum joint increment was 0.04312 rad. Zero steps triggered a clamp.
  Zero control-step samples had a checked part penetration above 1 mm.
- Episode lengths were 6.75–13.55 s. Median was 7.875 s. Ten ended
  before the suggested 8 s lower target. The recorder stops on success.
- Shards took 38.79 s total, or 90.23 frames/s, on one simulator.
  This excludes process startup, final dataset assembly and verification.
- The public draw selected workshop 10 times, real_cell 5, office 3
  and industrial_bay 2. M1 used the base public profile throughout.
- The full feature dictionary matches the real dataset. Stock LeRobot
  decoded 60 samples across all 20 episodes. All 60 streams have the
  expected format and frame count. Every saved action passed its check.
- Independent resets reproduced all 60 goal JPEGs. The worst first-frame
  RGB mean absolute error after H.264 was 2.40 on the 0–255 scale.
- Three 1920 × 360 previews show seeds 10000, 10001 and 10005.
  Dataset, previews and machine-readable proof are under
  `~/hackathon/synth_out/`. Next decision: Rucha's M1 video review.
