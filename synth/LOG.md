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
