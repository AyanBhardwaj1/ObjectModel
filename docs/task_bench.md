## Twin accuracy vs humanoid effort

| axis error | feasible tasks | succeed | grasp missed | median extra grasp force | worst extra grasp force | median extra hand deviation |
|---|---|---|---|---|---|---|
| measured twin | 10 | 100% | 0 | +0 N | +1 N | +0 mm |
| twin + 0.5° | 10 | 100% | 0 | +2 N | +4 N | +0 mm |
| twin + 1° | 10 | 90% | 0 | +8 N | +10 N | +1 mm |
| twin + 1.5° | 10 | 20% | 0 | +14 N | +17 N | +3 mm |
| twin + 2° | 10 | 0% | 0 | +20 N | +25 N | +5 mm |
| twin + 5° | 10 | 0% | 0 | +52 N | +82 N | +15 mm |
| twin + 10° | 10 | 0% | 2 | +106 N | +143 N | +30 mm |
| twin + 15° | 10 | 0% | 7 | +174 N | +220 N | +53 mm |

| axis error | drawers and slides: extra force | doors and lids: extra force |
|---|---|---|
| measured twin | +0 N (max +1) | +0 N (max +0) |
| twin + 0.5° | +2 N (max +4) | +2 N (max +4) |
| twin + 1° | +8 N (max +10) | +8 N (max +10) |
| twin + 1.5° | +13 N (max +15) | +15 N (max +17) |
| twin + 2° | +18 N (max +21) | +22 N (max +25) |
| twin + 5° | +51 N (max +54) | +66 N (max +82) |
| twin + 10° | +105 N (max +108) | +114 N (max +143) |
| twin + 15° | n/a | +174 N (max +220) |

Generic arm, measured twin plus 0.5° steps near the threshold. Raw rows: `task_bench.json` (the 0–1.5° rows are also in `task_bench_fine.json`). With robot–object contacts on: `task_bench_contacts.md`.
