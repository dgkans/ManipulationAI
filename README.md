# Pick and place from camera demonstrations: one-step cloning and ACT

A simulated Panda arm learns to put a cube in a bin from 200 scripted demonstrations. The learned policies see one fixed RGB
camera and the robot's own joint and gripper readings. They are scored by driving the arm in closed loop.

[Final report](results/REPORT.md)

**Result.** On cube positions like those in training, ACT placed the cube in 30 of 30 held-out scenes with each of two
training seeds; one-step behavior cloning (BC) managed 19 and 27. ACT mostly survived a change of cube colour (27 and 22 of 30),
where BC scored 0. Neither handles new positions well: ACT succeeded in 10 and 11 of 30 scenes, all but one of them within
4.5 cm of the training region.

![Simulation: expert, one-step BC and ACT from the same start state](results/demo_first_unseen/preview.gif)

*Simulation. First scene of the held-out unseen-position split, chosen by index. The clip plays at original speed, showing every
second frame. `manipai demo` also writes `original_speed.mp4` with every frame; videos are not kept in Git.*

## Held-out results

Each policy ran once on the same 90 start states, after [hashes were frozen](results/freeze.json). Brackets are 95% Wilson
intervals for that one trained network; they do not cover retraining, which is why both seeds are shown.

| Condition (30 scenes each) | Expert, privileged | BC seed 0 | BC seed 1 | ACT seed 0 | ACT seed 1 |
|---|---|---|---|---|---|
| In distribution | 30 | 19 [0.46–0.78] | 27 [0.74–0.96] | 30 [0.89–1.00] | 30 [0.89–1.00] |
| Unseen position strip | 30 | 0 [0.00–0.11] | 3 [0.04–0.26] | 10 [0.19–0.51] | 11 [0.22–0.55] |
| Blue cube, trained on red | 30 | 0 [0.00–0.11] | 0 [0.00–0.11] | 27 [0.74–0.96] | 22 [0.56–0.86] |

In matched pairs, BC never succeeded where the ACT network with the same seed failed. The in-distribution gap is clear for
seed 0 (11 to 0, exact McNemar p = 0.001) but not for seed 1 (3 to 0, p = 0.25).
[Full tables](results/heldout/tables.md) cover reach, grasp, lift, drops, timeouts, forbidden contact and completion time;
[per-episode rows](results/heldout/episodes.jsonl) are included.

![Results by cube start position](results/heldout/positions.png)
![Episodes by final outcome](results/heldout/outcomes.png)

The expert reads the true cube pose, so it is a reference and not a competitor.

## Why it fails

**The arm stops short, on the side it was trained on.** On development scenes in the unseen strip, failed reaches ended on average
33 mm (ACT) and 39 mm (BC) from the cube in y, always towards the training region
([ACT](results/offsets_act.json), [BC](results/offsets_bc.json)). On held-out scenes, both ACT seeds went 5 for 5 at y < 0.25 m. Beyond
y = 0.265 m they scored 0 and 1 of 17. The training region ends at y = 0.22 m.

![ACT failure trace](results/demo_act_failure/trace.png)

*Simulation. ACT's first held-out failure.* The gripper starts closing at 1.6 s with the tool about 38 mm short of the cube in y. It closes fully
on nothing, carries out the lift and transfer empty, and opens over the bin. It then wanders until the deadline.

- Observed: the offset, the empty closure (measured opening reaches 0) and the continued transfer.
- Hypothesis: the networks interpolate between trained arm poses, and no demonstration shows recovery from a missed grasp.

**BC tends to stall.** In the [BC trace](results/demo_first_unseen/trace.png) the gripper half-closes in the air and the arm hovers there
for the remaining time. A likely reason is that it averages "keep reaching" and "close and lift", which look alike in a single
frame. That was not tested separately.

## Does it use the camera?

Development scenes, in distribution, 20 episodes each:

| Test | Success |
|---|---|
| ACT, normal images | 20 |
| ACT, blank images | 0 |
| ACT, start image from another scene | 0 |
| Network trained with no camera | 0 |

**Offline error would have picked the wrong policy.** On demonstrations kept out of training, the final BC network predicts the
next joint command better than ACT (4.8 against 6.3 mrad), and the network with no camera is close behind (7.2 mrad). In closed loop the order is reversed.

![Offline error](results/training.png)

## Ablation: how much of each chunk to execute

ACT predicts 20 commands (2 s). Same network, seed 0, development scenes, 20 episodes per cell:

| Commands executed before looking again | In distribution | Unseen position | Blue cube | Total |
|---|---|---|---|---|
| 5 | 20 | 18 | 2 | 40/60 |
| 10 | 20 | 14 | 5 | 39/60 |
| **20 (chosen)** | 20 | 11 | 16 | 47/60 |

Looking more often helped with new positions and hurt badly with the new colour. The chosen setting has the best total, which favours
colour over position. With 5, unseen-position results would probably have been better. This was not run on held-out scenes, which stay single use.

## How it works

```
 manifest (seeds, layouts) ──► scripted expert ──► LeRobotDataset v3 (video, state, command)
        │                     (true cube pose)             │  + separate ground-truth channel
        │                                                  ▼
        │                               LeRobot normalisation ──► one-step BC / ACT training
        ▼                                                  │
 MuJoCo scene ──► RGB 240x180 + 8 joint values ──► policy ─┴─► 8 commands ──► clip and rate limit ──► servos
        └──────► contact-based scoring (never shown to the policy)
```

Control runs at 10 Hz simulated time over 2 ms physics. [docs/CONVENTIONS.md](docs/CONVENTIONS.md) defines frames, units, limits
and the success rule. Success needs a two-finger lift, release fully inside the bin and half a second at rest without contact,
within 12 s.

| Part | Source |
|---|---|
| Panda model, joint servos | MuJoCo Menagerie, commit `0b8773a`. Changed here: gravity compensation on, gripper gain x10 |
| ACT network, normalisation, dataset format | LeRobot 0.7.1, configured (256 wide, 20-step chunk) |
| ResNet18 starting weights | torchvision, ImageNet, used by both policies |
| Scene, expert, contact scoring, splits, dataset audit | written here |
| One-step BC, trainer, rollout, evaluation, ROS 2 adapter | written here |

The expert's inverse kinematics is a short damped least-squares step on MuJoCo's Jacobians.

**What the comparison does not isolate.** ACT differs from BC in more than chunking: a transformer, a variational encoder, 17.1 M against
11.8 M parameters, dropout of 0.1 against 0, and an extra development-tuned setting. The results compare two complete methods.

## Reproduce

Tested on Windows 11 with WSL2, Ubuntu 24.04, Python 3.12, i5-13420H, RTX 5050 Laptop (8 GB), 7.6 GB of RAM given to Linux.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.lock.txt && pip install -e . --no-deps
manipai setup                                   # hardware, CUDA step, rendering, episode round trip
pytest -q                                       # 48 tests; no GPU or weights needed
manipai preview                                 # example scenes
manipai expert                                  # teacher on 60 development scenes, with videos
manipai data train 200 train200 && manipai data dev_id 20 val20     # collect and audit
manipai replay                                  # stored commands against the stored trajectory
manipai train bc runs/smoke --data data/val20 --val none --steps 50 --max-minutes 2
manipai train act runs/act_s0 --steps 10000 --max-minutes 25 --save-every 2500
manipai train bc runs/bc_s0 --steps 10000 --max-minutes 25 --save-every 2500
manipai eval act runs/act_s0/last.pt runs/dev.jsonl --splits dev_id --prefix 20
```

Repeat the two training commands with `--seed 1` for `runs/act_s1` and `runs/bc_s1`. Then:

```bash
scripts/heldout.sh                              # freezes hashes, runs all policies once; needs results/freeze.json absent
manipai report results/heldout runs/heldout/{expert,bc,act,bc_s1,act_s1}.jsonl
manipai demo test_position_0000 runs/demo --act runs/act_s0/last.pt --bc runs/bc_s0/step005000.pt --prefix 20 --trace bc
ros/run.sh runs/act_s0/last.pt 20 runs/ros.json bags/run1 dev_id_0000    # needs ROS 2 Jazzy
```

Commands refuse to overwrite earlier output. Checkpoints and the full dataset are not in the repository.

| Cost on this laptop | Measured |
|---|---|
| 200 demonstrations (9,941 frames; 200 attempted, 200 accepted) | 5.6 min, 53 MB |
| ACT, 10,000 updates of 32 | 11–12 min per seed, 2.3 GB GPU memory |
| BC, 10,000 updates of 32 | 7–8 min per seed, 2.1 GB |
| Held-out run, 450 episodes | 5.3 min |

| Latency, single environment | p50 | p95 |
|---|---|---|
| BC network call | 4.1 ms | 12.3 ms |
| ACT network call (once per 20 steps) | 8.6 ms | 20.7 ms |
| Camera render | 7.8 ms | 8.7 ms |
| Physics for one 100 ms control step | 1.1 ms | 1.2 ms |

No control step passed 100 ms of wall time in this test. Simulated time waits for the policy, so this is not a real-time demonstration.

## ROS 2 adapter

The ACT policy also runs through ROS 2 Jazzy, with the simulator, network and two ROS nodes in separate processes. The policy node publishes
[`ActionChunk`](ros/manipai_msgs/msg/ActionChunk.msg) messages with an episode number, sequence number and expiry time.

- **Same behaviour:** five development scenes gave the same outcome and step count as in-process runs, with cube paths within 0.07 mm.
- **Delay:** image out to accepted chunk took 15.4 ms at the median and 22.3 ms at p95 (36 requests), against 8.6 ms for the network call alone.
- **Bad messages:** an old sequence number, a chunk from an earlier episode, an expired chunk and out-of-range commands were all rejected, and the
  episode still succeeded.
- **Stale image:** refused; the arm held for one step and the episode succeeded.
- **Network process killed:** the arm held its last command and the run aborted after the hold limit. The next episode succeeded after a restart.
- **Clock reset:** every episode restarts the clock at zero, and later episodes ran normally.

The simulator waits up to 1 s for a chunk. This shows integration and fault handling, not hard real-time control.

## Limitations

- Simulation only: one cube size, one bin position, one camera, fixed lighting. Nothing here says how a real robot would behave.
- Two training seeds show that results vary with retraining, but are too few to measure how much.
- Each shift is one narrow case: one adjacent strip of positions and one new colour.
- Rollouts are not bit-exact. Repeating ten scenes changed no outcomes, but one pair of BC runs moved the cube along clearly different paths
  ([data](results/repeatability.json)), so BC counts could shift slightly on a rerun. The source of the variation was not found.
- BC checkpoints were compared at two points (18/60 at 5,000 updates, 17/60 at 10,000). It received less tuning than ACT.
- Contacts are soft. In the ACT failure above, a finger pressed the cube about 10 mm into the table.
- Development and test scenes come from the same generator. Test scenes were used once.
- The [CI workflow](.github/workflows/ci.yml) passes on GitHub, without a GPU. It covers the tests only, not training or the reported results, and it does not install from the lock file.
- By default Mesa rendered on the CPU here (133 ms per frame). The package selects its D3D12 driver under WSL, which uses the GPU.

## Licences

The code written here is Copyright 2026 Gaurav Desai and licensed under [Apache-2.0](LICENSE). Third-party parts keep their own licences:

Panda model: Apache-2.0 ([text](assets/franka_emika_panda/LICENSE)). LeRobot: Apache-2.0. MuJoCo: Apache-2.0. PyTorch and torchvision: BSD-3-Clause.
The ResNet18 weights were trained on ImageNet, which has its own terms. Exact versions are in [requirements.lock.txt](requirements.lock.txt).
