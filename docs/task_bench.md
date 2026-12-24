## Twin accuracy vs humanoid effort

| axis error | feasible tasks | succeed | grasp missed | median extra grasp force | worst extra grasp force | median extra hand deviation |
|---|---|---|---|---|---|---|
| measured twin | 10 | 100% | 0 | -0 N | +1 N | +0 mm |
| twin + 0.5° | 10 | 100% | 0 | +2 N | +6 N | -0 mm |
| twin + 1° | 10 | 80% | 0 | +8 N | +14 N | +1 mm |
| twin + 1.5° | 10 | 30% | 0 | +14 N | +22 N | +3 mm |
| twin + 2° | 10 | 10% | 0 | +20 N | +30 N | +5 mm |
| twin + 5° | 10 | 0% | 0 | +53 N | +80 N | +15 mm |
| twin + 10° | 10 | 0% | 2 | +106 N | +139 N | +30 mm |
| twin + 15° | 10 | 0% | 7 | +173 N | +215 N | +52 mm |

| axis error | drawers and slides: extra force | doors and lids: extra force |
|---|---|---|
| measured twin | +0 N (max +1) | -1 N (max -0) |
| twin + 0.5° | +2 N (max +4) | -0 N (max +6) |
| twin + 1° | +8 N (max +10) | +8 N (max +14) |
| twin + 1.5° | +13 N (max +15) | +17 N (max +22) |
| twin + 2° | +18 N (max +21) | +24 N (max +30) |
| twin + 5° | +51 N (max +54) | +64 N (max +80) |
| twin + 10° | +105 N (max +108) | +118 N (max +139) |
| twin + 15° | n/a | +173 N (max +215) |

Generic arm, measured twin plus 0.5° steps near the threshold. Raw rows: `task_bench.json` (the 0–1.5° rows are also in `task_bench_fine.json`). With robot–object contacts on: `task_bench_contacts.md`. The IK keeps the arm 5 cm clear of the object (`--no-avoid` turns that off).
