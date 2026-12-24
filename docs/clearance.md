# Robot–object clearance

By default the task world turns robot–object contacts off, so nothing physically stops an arm from passing through
the object. To make that visible, every run samples (at 20 Hz) the signed distance between the robot's
collision geometry and the object's, with MuJoCo's `mj_geomDistance`. The hand that holds the handle is
excluded, since it touches the part by design (generic: the hand body; Apollo: the palm and the wrist yaw
link. Apollo's wrist roll link carries the forearm's collision capsule, so it counts as forearm). Negative
means overlap. Measured twin, no added error, MuJoCo 4.1. Reproduce with `TaskResult.min_clearance_mm`
(also printed by `objectmodel task`); the demonstration log (`log=True`) has the distance at every control
step under `clearance`, so you can see *when* it happens.

| object / part | generic, old start | generic, ready start (before the self-collision fix) | Apollo, old start | Apollo, ready start |
|---|---|---|---|---|
| kitchen_cabinet / door | -60 mm (l_forearm) | -4 mm (l_forearm) | -117 mm (l_wrist_roll_link) | **+28 mm** |
| kitchen_cabinet / drawer | +30 mm | +30 mm | -38 mm (r_wrist_roll_link) | **+47 mm** |
| fridge / right_door | -34 mm (r_forearm) | -20 mm (r_forearm) | -111 mm (r_wrist_roll_link) | **+9 mm** |
| fridge / left_door | -33 mm (l_forearm) | -22 mm (l_forearm) | -97 mm (l_wrist_roll_link) | **+13 mm** |
| dresser / door | -71 mm (l_forearm) | -11 mm (l_forearm) | -93 mm (l_wrist_roll_link) | **+17 mm** |
| dresser / drawer1 | +40 mm | +40 mm | -19 mm (r_wrist_roll_link) | **+47 mm** |
| dresser / drawer0 | +40 mm | +40 mm | -19 mm (r_wrist_roll_link) | **+47 mm** |
| dresser / drawer2 | +40 mm | +40 mm | +15 mm | **+46 mm** |
| drawer_cabinet / drawer | +79 mm | +79 mm | +5 mm | **+46 mm** |
| laptop / lid | -11 mm (r_forearm) | -9 mm (r_forearm) | +31 mm | **+32 mm** |

What this found and what changed:

- **Apollo's idle arm swung into the object** (up to 24 cm of overlap). Both arms started forward and bent;
  when the torso yawed toward the task, the idle forearm went into the cabinet or fridge. The idle arm now
  keeps the model's own stand pose at its side.
- **On Apollo, the working forearm's overlap came from the starting pose, not from the opening.** Logging
  clearance at every control step put every negative Apollo value above in the reach phase (and the
  generic cabinet door's). Standing this close to the part, the default arm pose has the forearm up to
  12 cm inside the object before the task begins. While the part actually opened, Apollo's arm stayed
  11–47 mm clear in all ten tasks.
- **Fix: a ready start.** Before the simulation starts, kinematic IK puts the hand at the pre-grasp point
  (12 cm in front of the handle), so the arm begins in front of the part and reaches straight in. On
  Apollo **nothing touches the object in any of the ten tasks** (closest +9 mm), all ten still succeed,
  and the axis-error sweep is unchanged (`docs/task_bench_apollo.md`). `execute(..., ready_start=False)`
  keeps the old start for comparison.
- **The generic robot collided with itself (fixed Dec 16).** Its base is welded to the world, so MuJoCo
  did not filter contacts between the torso and the arms: the shoulder spheres sat inside the torso and
  pushed on it throughout every task, and the left forearm hit it (up to 350 N). That was most of the
  generic arm's grasp force (107 N on the cabinet door, now 2 N) and why three doors looked infeasible.
  Robot geoms no longer collide with each other or the floor, as was already the case on Apollo, whose
  collision shapes ship with every collision bit off.
- **Contacts on (`--contacts`).** The object is made solid to the robot: everything but the holding hand
  collides with it (the hand passes through, since the grasp is a constraint, not fingers), and the run
  reports the peak robot–object contact force. **Apollo touches nothing in any of the ten tasks** (0 N)
  and its whole axis-error sweep is the same as with contacts off (`docs/task_bench_apollo_contacts.md`).
  Before Dec 23 the generic arm's forearm overlapped the fridge doors and the laptop lid by 10–12 mm, so
  with contacts on it pushed them (up to about 900 N on a fridge door) and those 3 tasks were infeasible.
- **Fix (Dec 23): collision avoidance in the IK nullspace.** The hand target is 3-D and the arm has 7
  joints, so 4 are free. Each IK pass now measures, on the reference pose, the distance from every link of
  the working arm (hand excluded) to every object geom with `mj_geomDistance`. Within 5 cm
  (`Robot.avoid_margin`) it pushes the link's nearest point straight out, harder the deeper it is, and maps
  that push to the joints through the point's Jacobian (Jᵀf). The push goes through the hand task's
  nullspace, alongside the existing pull toward the default posture, so it cannot move the hand. With it,
  the generic arm opens **all 10 tasks with contacts on, touching nothing**, and its sweep with contacts on
  is identical to the one with contacts off (`docs/task_bench_contacts.md`). The cost: the arm now holds a
  less relaxed posture on doors, so their true-joint grasp force rises from 2–6 N to 4–14 N. Gains of 2 and
  10 left the fridge doors touching (−6 mm at 10); 40 clears them (+7 mm). `--no-avoid` (or
  `execute(..., avoid=False)`) turns the term off for comparison.

  | generic arm, measured twin | avoidance off | avoidance on (default) |
  |---|---|---|
  | kitchen_cabinet / door | +7 mm | **+18 mm** |
  | kitchen_cabinet / drawer | +30 mm | +30 mm |
  | fridge / right_door | -11 mm (r_forearm) | **+8 mm** |
  | fridge / left_door | -12 mm (l_forearm) | **+7 mm** |
  | dresser / door | +0 mm | **+7 mm** |
  | dresser / drawers 0–2 | +40 to +41 mm | +40 to +41 mm |
  | drawer_cabinet / drawer | +73 mm | +73 mm |
  | laptop / lid | -10 mm (r_forearm) | **+30 mm** |

  **On Apollo the term is off** (`avoid_margin = 0`). Apollo's arm already clears every object (+9 to +47 mm),
  so the term only changed its posture. That lowered the true-joint force on the fridge doors (45 to 38 N)
  but raised the +5° twin's, putting both fridge doors at +5° past the 10 N margin (80% at +5° instead of
  100%). Apollo's benchmarks are unchanged.
- **Tried before the cause was found, and reverted:**
  - *A soft forearm-direction task in the IK.* Two extra DLS rows (weight 0.5) steered the forearm's
    horizontal direction into the part's face. The doors still overlapped by 47–58 mm, and the cabinet door
    became infeasible (277 N peak, 76% open).
  - *Keeping the shoulder in front of the swinging door face* (0, 5 or 12 cm at every planned angle). The
    stances that satisfy it sit beside the hinge, inside the door's sweep. The hand missed the handle
    (35–85 mm gap) on two of three doors with a 0 or 5 cm limit and three of four with 12 cm, and the
    cabinet door, when grasped, needed 359–390 N instead of 109 N.
  - *A regrasp: pull to half open, then push from inside the free edge.* Built and run, but it never
    reached the push: the hand ended 22 mm from the planned push point and the door kept turning 0.03 rad
    after the release, so the hand was more than the 30 mm grasp tolerance from the inner face.

  All three targeted the opening. As the per-step log later showed, Apollo's arm was already clear there.
- **Next:** an arm posture term for the generic arm's door and lid swings, and finger contact instead of the
  grasp constraint.
