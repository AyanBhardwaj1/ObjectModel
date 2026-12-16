## Twin accuracy vs humanoid effort

| axis error | feasible tasks | succeed | grasp missed | median extra grasp force | worst extra grasp force | median extra hand deviation |
|---|---|---|---|---|---|---|
| measured twin | 7 | 100% | 0 | +0 N | +1 N | +0 mm |
| twin + 0.5° | 7 | 100% | 0 | +3 N | +4 N | +0 mm |
| twin + 1° | 7 | 86% | 0 | +8 N | +10 N | +1 mm |
| twin + 1.5° | 7 | 14% | 0 | +14 N | +17 N | +3 mm |
| twin + 2° | 7 | 0% | 0 | +19 N | +24 N | +5 mm |
| twin + 5° | 7 | 0% | 0 | +51 N | +66 N | +15 mm |
| twin + 10° | 7 | 0% | 0 | +106 N | +143 N | +30 mm |
| twin + 15° | 7 | 0% | 5 | +197 N | +220 N | +62 mm |

Infeasible for this robot even with the true joint (excluded): fridge/left_door, fridge/right_door, laptop/lid.

| axis error | drawers and slides: extra force | doors and lids: extra force |
|---|---|---|
| measured twin | +0 N (max +1) | +0 N (max +0) |
| twin + 0.5° | +2 N (max +4) | +4 N (max +4) |
| twin + 1° | +8 N (max +10) | +9 N (max +10) |
| twin + 1.5° | +13 N (max +15) | +15 N (max +17) |
| twin + 2° | +18 N (max +21) | +22 N (max +24) |
| twin + 5° | +51 N (max +54) | +59 N (max +66) |
| twin + 10° | +105 N (max +108) | +129 N (max +143) |
| twin + 15° | n/a | +197 N (max +220) |

Generic arm with robot–object contacts on (`objectmodel task-bench --contacts`). Raw rows: `task_bench_contacts.json`.
