# Final report: simulated pick and place, one-step cloning against ACT

26 December 2026. Everything here was measured in simulation on one laptop. Reproduction commands are in the [README](../README.md);
units, frames and the success rule are in [CONVENTIONS](../docs/CONVENTIONS.md).

## Answer

**Can a policy trained on scripted demonstrations, seeing one RGB camera and its own joints, place the cube when its position or colour changes?**

- **Inside the trained area, yes.** ACT succeeded in 30 of 30 held-out scenes with both training seeds. One-step behavior cloning (BC) got 19 and 27.
- **With a new cube colour, mostly, for ACT only.** ACT got 27 and 22 of 30; BC got 0 with both seeds.
- **At positions beyond the trained area, mostly no.** ACT got 10 and 11 of 30, BC 0 and 3. ACT's successes were nearly all close to the edge of the trained area.

## What was compared

Both policies learned from the same 200 demonstrations (9,941 frames), with the same inputs, commands, normalisation and ImageNet starting weights.
Each was trained twice, for 10,000 updates of 32 examples.

BC predicts one command every 0.1 s. ACT predicts 20 commands and, as chosen here, executes all 20 before looking again.
The scripted expert reads the true cube position and serves only as a reference.

## Held-out results

Code, configuration, scene lists, dependencies and checkpoints were hashed in [freeze.json](freeze.json) first. Each policy then ran once on the same 90
start states. All 450 episodes are counted; none ended in an error.

| Scenes | Policy | Success | 95% Wilson interval | Failures by earliest missed stage | Median time to success (simulated) |
|---|---|---|---|---|---|
| In distribution | Expert | 30/30 | 0.89–1.00 | none | 4.6 s |
| | BC, seed 0 | 19/30 | 0.46–0.78 | 10 no reach, 1 no lift | 4.2 s |
| | BC, seed 1 | 27/30 | 0.74–0.96 | 3 no lift | 4.2 s |
| | ACT, seed 0 | 30/30 | 0.89–1.00 | none | 4.6 s |
| | ACT, seed 1 | 30/30 | 0.89–1.00 | none | 4.6 s |
| Unseen position | Expert | 30/30 | 0.89–1.00 | none | 5.2 s |
| | BC, seed 0 | 0/30 | 0.00–0.11 | 30 no reach | – |
| | BC, seed 1 | 3/30 | 0.04–0.26 | 27 no reach | 4.7 s |
| | ACT, seed 0 | 10/30 | 0.19–0.51 | 16 no reach, 3 grasp miss, 1 no lift | 5.3 s |
| | ACT, seed 1 | 11/30 | 0.22–0.55 | 18 no reach, 1 no lift | 5.1 s |
| Blue cube | Expert | 30/30 | 0.89–1.00 | none | 4.5 s |
| | BC, seed 0 | 0/30 | 0.00–0.11 | 30 no reach | – |
| | BC, seed 1 | 0/30 | 0.00–0.11 | 30 no reach | – |
| | ACT, seed 0 | 27/30 | 0.74–0.96 | 2 no reach, 1 no lift | 4.5 s |
| | ACT, seed 1 | 22/30 | 0.56–0.86 | 6 no reach, 2 no lift | 4.6 s |

Every failure ran to the 12 s deadline. "No reach" means the tool never came within 25 mm of the cube centre and never held it with both fingers.
Nothing was dropped in transit or released outside the bin.

**Matched scenes.** Within each seed, BC never succeeded where ACT failed. ACT alone succeeded in this many of 30 scenes:

| Scenes | Seed 0 | Exact McNemar p | Seed 1 | Exact McNemar p |
|---|---|---|---|---|
| In distribution | 11 | 0.001 | 3 | 0.25 |
| Unseen position | 10 | 0.002 | 8 | 0.008 |
| Blue cube | 27 | < 0.001 | 22 | < 0.001 |

**Forbidden contact** occurred in 4 of 450 episodes, all failures. BC seed 1 touched the table with its fingers in three in-distribution scenes, and ACT seed 1
touched the bin wall in one unseen-position scene.

## Why episodes fail

**Observed.** On development scenes in the unseen strip, failed reaches ended on average 33 mm (ACT) and 39 mm (BC) from the cube in y, always on the side of the
trained area. The trained area ends at y = 0.22 m. Held-out ACT success by distance beyond it:

| Cube y | ACT seed 0 | ACT seed 1 |
|---|---|---|
| 0.235–0.250 m | 5/5 | 5/5 |
| 0.250–0.265 m | 5/8 | 5/8 |
| 0.265–0.290 m | 0/17 | 1/17 |

In [ACT's first held-out failure](demo_act_failure/trace.png), the gripper starts closing about 38 mm short in y, closes fully on nothing, and continues to the bin
empty. In the [BC failure](demo_first_unseen/trace.png), the gripper half-closes in the air and the arm hovers until the deadline.

**Hypotheses, not tested.** The networks interpolate between arm poses seen in training. They cannot recover from a missed grasp because no demonstration shows one. BC may
stall because it averages two valid actions that look alike in a single frame.

## Checks on development scenes

| Question | Evidence (successes of 20, in-distribution scenes) |
|---|---|
| Does ACT use the camera? | 20 with normal images, 0 with blank images, 0 with another scene's image |
| Can joint readings alone solve the task? | 0 for a network trained without the camera |

**Offline error did not predict success.** On demonstrations kept out of training, the final seed 0 networks predict the next joint command with a mean error of 4.8 mrad (BC),
6.3 mrad (ACT) and 7.2 mrad (no camera).

**Executing fewer commands per prediction trades one shift for another.** ACT seed 0, successes of 20:

| Commands executed | In distribution | Unseen position | Blue cube | Total of 60 |
|---|---|---|---|---|
| 5 | 20 | 18 | 2 | 40 |
| 10 | 20 | 14 | 5 | 39 |
| 20 (chosen) | 20 | 11 | 16 | 47 |

The setting and checkpoints were chosen by total development success. For BC, 5,000 updates (18/60) beat 10,000 (17/60) by one episode. For ACT, 10,000 updates (47/60) beat
5,000 (40/60). Seed 1 reused these choices.

## Data and cost

- **Demonstrations:** 200 attempted, 200 accepted, 0 excluded. Twenty more were recorded for offline error only. All dataset audit checks passed,
  and five replayed episodes per dataset matched the stored trajectories exactly.
- **Training:** 657–701 s per ACT network and 412–471 s per BC network, with peak GPU memory of 2.3 and 2.1 GB.
- **Evaluation:** 3,432 s of simulated time in 5.3 minutes of wall time, using up to three processes.
- **Network call, one environment:** median 4.1 ms (BC) and 8.6 ms (ACT); p95 12.3 and 20.7 ms. Rendering adds a median of 7.8 ms per step.
- **Late control steps:** no learned policy exceeded 100 ms of wall time on any held-out step. Simulated time waits for the policy, so this is not a real-time test.

## ROS 2 integration

ACT ran through ROS 2 Jazzy, with the simulator and network in separate processes. Five development scenes matched in-process outcomes and step counts, with cube
paths within 0.07 mm. The round trip took 15.4 ms at the median and 22.3 ms at p95 over 36 requests.

Old, expired, wrong-episode and out-of-range chunks were rejected, and a stale image was refused. Killing the network process made the arm hold and the run abort;
the next episode succeeded after a restart. Data: [ros.json](ros.json), [ros_idle.json](ros_idle.json).

## What went wrong along the way

- BC failed its first two-episode overfit check (0/2). It was undertrained: with dropout off and 2,500 updates it fitted the data and got 1/2 in closed loop. BC then
  trained without dropout. ACT passed (2/2).
- An early speed test overstated training time because data collection was sharing the GPU.
- The swapped-image test crashed once on a bug, and "reach" was first defined so that it could be lower than "grasp". Both were fixed before the freeze.

## Limits of these results

- They compare two complete methods. ACT also differs in architecture, size (17.1 M against 11.8 M parameters), dropout and amount of tuning, so the gap cannot be credited to
  chunking alone.
- Two seeds show that retraining changes results, but not how much in general. The intervals above cover scene sampling only.
- Rollouts are not bit-exact. Repeating ten scenes changed no outcomes, but BC paths often differed by tens of millimetres, and by 384 mm in one case. The same BC checkpoint
  scored 18/20 and 17/20 on two runs of the same scenes. The cause was not found.
- Only one new colour, one adjacent strip of positions, one bin, one camera and one cube size were tested. Nothing was tested on hardware.
- The held-out scenes are now used. Any change prompted by this report needs a new held-out set.

## Handoff

| Item | Where | Status |
|---|---|---|
| Per-episode results, tables, figures | [heldout/](heldout/) | in Git |
| Demos and failure traces | [demo_first_unseen/](demo_first_unseen/), [demo_act_failure/](demo_act_failure/) | in Git, except the MP4 files |
| Setup, latency, repeatability, offsets | [this folder](.) | in Git |
| Datasets, checkpoints, logs, ROS recordings | `data/`, `runs/`, `bags/` | on this laptop only |

**Verified locally:** setup check, preview, expert, data collection and audit, replay, training and resume, evaluation, report, demo and ROS run. All 48 tests pass, with
the GPU and with it hidden.

**Fresh install:** a clean clone with a new virtual environment installed from the lock file with identical versions. The 48 tests, setup check and a short collect, train,
evaluate and replay pass ran there. This was on the same laptop, with pip and the ResNet18 weights already cached, so it does not cover another machine.

**GitHub CI:** the test suite passed on a hosted Linux machine without a GPU, for commits `f5ffc1d` and `fef585d`. It installs the main packages at fixed versions but does not use
the lock file, and it does not cover training, the reported results or ROS 2.

**Open:** the source of the rollout variation.
