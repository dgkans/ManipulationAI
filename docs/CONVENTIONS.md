# Conventions

Units are metres, seconds and radians. All of this is simulation.

```
 top view (table plane z = 0)                     side view
        +x (forward)                               camera (1.12, -0.01, 0.72), fovy 36 deg
   0.60 ┌───────────────┬──────┐                      \  looks at (0.49, -0.01, 0.05)
        │ training cube │unseen│                       \
        │ region        │strip │      Panda             \
   0.42 └───────────────┴──────┘      base ┃  hand ▼     ▽
      y=0.22 ...... y=0  (robot left is +y)     ┃  cube □   ⊔ bin (5 cm walls)
        bin centre (0.50, -0.22), inner 15 x 15 cm   ━━━━━━━━━━━━━━━ table
            robot base at (0, 0, 0)
```

The training region is x 0.42–0.60, y 0.00–0.22. The unseen strip is y 0.235–0.29. The camera faces the robot, so robot
+y appears on the right of the image.

| Item | Convention |
|---|---|
| World frame | origin at robot base, +x forward, +y robot left, +z up, table top at z = 0 |
| Tool frame (`tcp`) | hand frame moved 0.1034 m along hand z, between the finger pads; z points down when grasping |
| Fingers | slide along hand y; opening 0 to 80 mm |
| Image | RGB, uint8, height 180 x width 240, row 0 at the top; models receive channels first in [0, 1], then normalised |
| State (8) | 7 measured joint positions (rad), measured gripper opening / 80 mm |
| Action (8) | 7 absolute joint position targets (rad), gripper opening command in [0, 1] (0 = close, 1 = open) |
| Bounds | Menagerie joint limits; at most 0.2 rad change per control step; gripper in [0, 1]. The clipped command is what is applied and stored |
| Timing | control 10 Hz; physics 2 ms, 50 substeps; joint command ramped linearly across the substeps |
| Low-level control | Menagerie position servos, with gravity compensation enabled; the same for expert and policies |
| Gripper servo | ten times the Menagerie gain, about 10 N on the cube |
| Cube | 4 cm, 60 g, sliding friction 1.0 |

## Success

All of the following, before a 12 s simulated deadline:

1. the lowest cube corner was more than 4 cm above the table while both fingers touched the cube;
2. every cube corner is inside the bin walls and below their top edge;
3. no robot part touches the cube, and the tool centre is more than 4 cm away from it;
4. conditions 2 and 3 hold with cube speed below 2 cm/s for 0.5 s without interruption.

Contacts are sampled every 10 ms. Robot contact with the table or bin is logged as forbidden contact. It does not change the
success label. A failed episode is labelled by the earliest stage it did not complete.

## What the policies may see

The current RGB frame and the 8 state values. Cube pose, bin pose, stage labels, contact events, seeds, episode names and time
are kept in `eval_channel/` files or in the evaluation rows and never enter a policy batch.
