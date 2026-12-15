## Twin accuracy vs humanoid effort

| axis error | feasible tasks | succeed | grasp missed | median extra grasp force | worst extra grasp force | median extra hand deviation |
|---|---|---|---|---|---|---|
| measured twin | 7 | 100% | 0 | +0 N | +2 N | +0 mm |
| twin + 0.5° | 7 | 86% | 0 | +4 N | +11 N | -0 mm |
| twin + 1° | 7 | 57% | 0 | +9 N | +16 N | -1 mm |
| twin + 1.5° | 7 | 14% | 0 | +14 N | +22 N | -1 mm |
| twin + 2° | 7 | 0% | 0 | +19 N | +28 N | -0 mm |
| twin + 5° | 7 | 0% | 0 | +50 N | +62 N | +7 mm |
| twin + 10° | 7 | 0% | 5 | +82 N | +125 N | +7 mm |
| twin + 15° | 7 | 0% | 5 | +127 N | +185 N | +18 mm |

Infeasible for this robot even with the true joint (excluded): dresser/door, fridge/left_door, fridge/right_door.

| axis error | drawers and slides: extra force | doors and lids: extra force |
|---|---|---|
| measured twin | +0 N (max +2) | +2 N (max +2) |
| twin + 0.5° | +4 N (max +6) | +5 N (max +11) |
| twin + 1° | +9 N (max +11) | +14 N (max +16) |
| twin + 1.5° | +14 N (max +15) | +16 N (max +22) |
| twin + 2° | +19 N (max +20) | +19 N (max +28) |
| twin + 5° | +50 N (max +50) | +36 N (max +62) |
| twin + 10° | n/a | +82 N (max +125) |
| twin + 15° | n/a | +127 N (max +185) |

Generic arm, measured twin plus 0.5° steps near the threshold. Raw rows: `task_bench.json` (the 0–1.5° rows are also in `task_bench_fine.json`).
