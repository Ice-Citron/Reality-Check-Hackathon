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

## M2 · Group A

- Tested eight fresh seeds per skill and start state from seed 14000.
  All seven parts reached the tray. The simulator accepted 125/128 trials.
  All 125 passed the data filters. Leaning M16 bolts passed 5/8.
  Each of the other 15 combinations passed 8/8.
- Full-force closure on small parts initially exceeded the pad-depth
  limit. Measured the free jaw aperture against the gripper command.
  Set a part-specific grip width and raised the upright M16 grasp.
- Per-seed records and per-state rates are in
  `~/hackathon/synth_out/m2/A-14000-n8-0mm-0deg.{jsonl,csv}`.

## M2 · Group B

- Initial head-up transport hit the elbow limit above the M16 and M30
  bores. Independent kinematics checks found reachable lateral approaches.
- The expert grasps a lying bolt by the head with an inclined wrist.
  For upright starts it lowers the bolt onto its head edge, lets it
  settle onto its side, then regrasps. It corrects the live bolt axis
  and centre before insertion.
- A gradual close around the M16 head reduced excessive pad penetration.
  Final benchmark from seed 16000: 68/72 simulator successes, 66 usable.
  M16 lying/leaning/standing passed 6/8, 6/8, 8/8. Each M24 and M30
  cell passed 8/8. One leaning success for each larger bolt failed QC.
- Short episodes start with a lying part. The additional physical regrasp
  can extend upright placements beyond the 15-second target.
  Full results: `~/hackathon/synth_out/m2/B-16000-n8-0mm-0deg.csv`.

## M2 · Group C

- Flat nuts use a top-down pinch. Edge nuts use an inclined pinch across
  the hex rim. The expert levels either face, aligns the nearest flat,
  then corrects the centre before release.
- All six combinations passed 8/8 on the seed panel from 14000.
  The contact filter rejected one on-edge M24 success. Kept 47/48.
  Full results: `~/hackathon/synth_out/m2/C-14000-n8-0mm-0deg.csv`.

## M2 · Group D development

- Chose six distinct size pairings. Each target size appears twice.
  Both orders use an explicit ordered goal list and a different-size decoy.
- The first full panel passed 252/360 trials; 225 passed all data filters.
  On-edge nuts accounted for 88 failures. In one trace the wrist camera
  contacted the fixture during the pick. Another trace placed the palm
  below the nut during descent. The compound skill now accounts for
  fixture clearance and the shared pocket skill selects the face that
  keeps the palm above the part.
- Seed 16000 ran both pose sources in the read-only v13 judged image,
  with networking disabled. Both runs completed the two placements.
  The contact filter rejected the zero-noise run and accepted the
  3 mm / 3 degree run.

## M2 · release check

- Group D passed 279/360 after the pocket correction. Group C repeated
  at 48/48. A nut-first paired demonstration at seed 16015 contains
  431 frames. Stock LeRobot, all actions, both target labels, policy
  images and the three-view video passed the integration check.
- Group E uses byte-identical copies of the two public tasks.
  On the first panel the tray task passed 32/32. The fixture task
  passed 24/32. Four inspected failed traces reached wrist 3's limit.
- The controller now checks an equivalent wrist angle when high approach,
  transport or retreat hits that limit. It raises the tool before a
  bounded wrist turn. The episode time limit still applies.
- Final panels: A 125/128 (125 usable), B 68/72 (66), C 48/48 (47),
  D 299/360 (265), E 63/64 (53). Total: 603/672 simulator successes.
  The contact filter rejected 47. No trial triggered a clamp.
  All 248 single-part trials reproduced their steps, scores and filters.
- Final public tray: 32/32. Final public fixture: 31/32, 21 usable.
  Replaying the earlier fixture panel with the final controller produced
  25/32, 17 usable. Leaning bolt plus on-edge nut passed 4/8 there.
- On the primary panels, 12/72 paired order/start combinations fell
  below 60%. All involved an on-edge M24 or M36 nut. IK reach remains
  the most common failure in those combinations. Median single-bolt
  insertion took 25.52 s, above the 8–15 s target.
- Trial data and the per-skill, per-order and per-start CSV live under
  `~/hackathon/synth_out/m2/`. See `REPORT.md` there for all results.
  The M2 benchmarks use the public base variation. Only the paired
  recorder check wrote a new LeRobot dataset during this milestone.

## Recording inventory and Hugging Face check

- The public `RA-1-618/reality-check-m1-bolt-to-tray` dataset matches
  all 184 local files under `data/`, `meta/`, `videos/` and `sidecars/`
  at Hugging Face revision `6875d8a301bb`. It contains 20 episodes,
  3,500 aligned frames and 60 training-camera videos.
- The 556 qualifying M2 benchmark trials ran with recording disabled.
  Their logs cover 268,454 steps. The separate recorded M2 pair at
  seed 16015 passed an offline stock LeRobot recheck of the reference
  feature schema, 431 actions and labels, and three camera streams.
- Together the saved datasets contain 21 episodes and 3,931 aligned
  frames. The four stitched review clips show existing episodes.

## Revised M2 qualification and Task 1 collection

- Each of the 21 M2 skills has at least one logged true-pose success.
  Future M2 controller development uses 5 mm translation and 10 degrees
  rotation error. The raw source draws fresh directions on every request.
  The previous fixed-bias tests do not qualify a skill under this rule.
- The four report conditions use true poses, 2 mm, 5 mm and 10 mm.
  The three noisy conditions use 10 degrees. The threshold is 80%
  simulator success at 5 mm. M5 demonstration collection uses true poses.
- The separate public Task 1 collection used revision `5108c92` and
  true poses. All 200 fresh trials passed the simulator and data filters.
  The accepted set contains 100 flat washers, 50 lying bolts, 25
  leaning bolts and 25 standing bolts. The four previews use these
  same episodes. The original M1 slice has separate seeds.
- The Task 1 verifier decoded all 113,232 camera frames and checked
  all 37,744 actions. The public dataset
  `RA-1-618/reality-check-public-task1-tray` at tag `v3.0`,
  revision `8cc2fd6b0c441eca8bd4361a0b7a48ccbffdde3b`, matched
  all 1,812 local files. Stock LeRobot loaded episodes 0, 1 and 199
  from the Hub without credentials.
- M2 tuning used only fresh 5 mm / 10 degree trials after the initial
  true-pose check. The updated skills average measurements over 12
  distinct control frames at rest. They use hex symmetry for elbow
  clearance and bounded acceleration on long arm moves.
- The independent report at `m2/noisy/panel-47000/REPORT.md` covers
  3,600 trials. Each level contains 900 attempts. Simulator successes
  were 874 with true poses, 844 at 2 mm, 842 at 5 mm, and 843 at
  10 mm. All 21 skills reached the 80% gate at 5 mm. Of 842 simulator
  successes at that level, 794 also passed the data filters.
- The public tray task scored 40/40 at all four levels. The public
  fixture task scored 35/40, 38/40, 37/40 and 39/40. Eight of 111
  start-state and order groups fell below 60% at 5 mm. These include
  the leaning M16 bolt (6/14 each for its tray and bore) and all six
  paired skills with an on-edge nut first and a leaning bolt second
  (1/4 or 2/4). The report lists each group.
- The M24 bolt and M36 nut pair passed seed 40000 at 5 mm / 10 degrees
  inside the read-only v13 judged image with Docker networking disabled.
  A separate true-pose recorder check saved the M24 nut at seed 55000.
  Stock LeRobot and the verifier checked its 207 actions and three cameras.

## M4 · seeded demonstration randomisation

- The production recorder defaults to M4. Benchmark calls keep their
  public-only settings. Each mode has separate data and checkpoint paths.
- The room draw stays uniform. The nominal-fixture group selects 60% of
  the existing real-cell draws, about 15% of all seeds.
- Wider physics applies after reset in memory. The rollout restores the
  original masses, inertias and friction coefficients even on exceptions.
- The controller perturbs only the high approach. A recovery seed adds
  one lateral excursion and correction before the first grasp. Each
  executed frame carries its recovery phase and actual commanded target.
- Of 10,000 seed draws (20000–29999), 2,993 selected the wide tier,
  1,471 selected the nominal real cell and 992 selected recovery.
- Regression tests passed for seeded proportions, physics rollback after
  interruption and identical recovery rollouts across task-variant swaps.
- A panel across all 21 skills recorded 81/84 simulator successes and
  76/84 usable trials. No action clamped. The wide tier passed 26/26.
  Five successful trials failed the penetration filter. Three bolts
  failed to lift clear.
- Both public tasks produced 16 accepted LeRobot episodes in 16 attempts.
  They contain 5,423 verified action steps and 16,269 decoded camera frames.
  All 48 saved goal JPEGs matched the replay. The seven recorded recovery
  moves returned the measured palm to within 1.14 mm of the planned hover
  in XY. One fixture episode used 59.25 s of its 60 s budget.
- The read-only v13 judged image with networking disabled passed a wide
  nominal-real-cell recovery at seed 29894. An archived public-only M2
  trial reproduced its score and 167 steps. See
  `~/hackathon/synth_out/m4/REPORT.md` for the traces and both dataset proofs.
