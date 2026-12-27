### In distribution

| Policy | Success | 95% Wilson | Reach | Grasp | Lift | Drop | Wrong place | Timeout | Forbidden contact | Median success time (sim s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Expert (privileged) | 30/30 | 0.89–1.00 | 30 | 30 | 30 | 0 | 0 | 0 | 0 | 4.6 |
| One-step BC | 19/30 | 0.46–0.78 | 20 | 20 | 19 | 0 | 0 | 11 | 0 | 4.2 |
| ACT | 30/30 | 0.89–1.00 | 30 | 30 | 30 | 0 | 0 | 0 | 0 | 4.61 |
| One-step BC, seed 1 | 27/30 | 0.74–0.96 | 30 | 30 | 27 | 0 | 0 | 3 | 3 | 4.2 |
| ACT, seed 1 | 30/30 | 0.89–1.00 | 30 | 30 | 30 | 0 | 0 | 0 | 0 | 4.6 |

### Unseen position

| Policy | Success | 95% Wilson | Reach | Grasp | Lift | Drop | Wrong place | Timeout | Forbidden contact | Median success time (sim s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Expert (privileged) | 30/30 | 0.89–1.00 | 30 | 30 | 30 | 0 | 0 | 0 | 0 | 5.2 |
| One-step BC | 0/30 | 0.00–0.11 | 0 | 0 | 0 | 0 | 0 | 30 | 0 | – |
| ACT | 10/30 | 0.19–0.51 | 14 | 11 | 10 | 0 | 0 | 20 | 0 | 5.3 |
| One-step BC, seed 1 | 3/30 | 0.04–0.26 | 3 | 3 | 3 | 0 | 0 | 27 | 0 | 4.69 |
| ACT, seed 1 | 11/30 | 0.22–0.55 | 12 | 12 | 11 | 0 | 0 | 19 | 1 | 5.1 |

### Blue cube

| Policy | Success | 95% Wilson | Reach | Grasp | Lift | Drop | Wrong place | Timeout | Forbidden contact | Median success time (sim s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Expert (privileged) | 30/30 | 0.89–1.00 | 30 | 30 | 30 | 0 | 0 | 0 | 0 | 4.5 |
| One-step BC | 0/30 | 0.00–0.11 | 0 | 0 | 0 | 0 | 0 | 30 | 0 | – |
| ACT | 27/30 | 0.74–0.96 | 28 | 28 | 27 | 0 | 0 | 3 | 0 | 4.51 |
| One-step BC, seed 1 | 0/30 | 0.00–0.11 | 0 | 0 | 0 | 0 | 0 | 30 | 0 | – |
| ACT, seed 1 | 22/30 | 0.56–0.86 | 24 | 24 | 22 | 0 | 0 | 8 | 0 | 4.56 |

### Matched pairs, ACT against one-step BC

| Condition | Training seed | Both | ACT only | BC only | Neither | Exact McNemar p |
|---|---|---|---|---|---|---|
| In distribution | 0 | 19 | 11 | 0 | 0 | 0.000977 |
| In distribution | 1 | 27 | 3 | 0 | 0 | 0.25 |
| Unseen position | 0 | 0 | 10 | 0 | 20 | 0.00195 |
| Unseen position | 1 | 3 | 8 | 0 | 19 | 0.00781 |
| Blue cube | 0 | 0 | 27 | 0 | 3 | 1.49e-08 |
| Blue cube | 1 | 0 | 22 | 0 | 8 | 4.77e-07 |
