## Twin accuracy vs humanoid effort

| axis error | feasible tasks | succeed | grasp missed | median extra grasp force | worst extra grasp force | median extra hand deviation |
|---|---|---|---|---|---|---|
| measured twin | 10 | 100% | 0 | +0 N | +5 N | +0 mm |
| twin + 1° | 10 | 100% | 0 | +0 N | +5 N | +0 mm |
| twin + 2° | 10 | 100% | 0 | -0 N | +2 N | -0 mm |
| twin + 5° | 10 | 100% | 0 | -0 N | +6 N | +4 mm |
| twin + 10° | 10 | 80% | 2 | -0 N | +9 N | +22 mm |
| twin + 15° | 10 | 60% | 2 | +1 N | +25 N | +42 mm |

| axis error | drawers and slides: extra force | doors and lids: extra force |
|---|---|---|
| measured twin | +0 N (max -0) | +2 N (max +5) |
| twin + 1° | +0 N (max -0) | +3 N (max +5) |
| twin + 2° | -0 N (max -0) | +1 N (max +2) |
| twin + 5° | -0 N (max -0) | +0 N (max +6) |
| twin + 10° | -0 N (max -0) | +3 N (max +9) |
| twin + 15° | -1 N (max +1) | +18 N (max +25) |

Apollo with robot–object contacts on (`objectmodel task-bench --robot apollo --contacts`): the same as with contacts off (`task_bench_apollo.md`).
