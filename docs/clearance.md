# Robot–object clearance

The task world turns robot–object contacts off, so nothing physically stops an arm from passing through
the object. To make that visible, every run samples (at 20 Hz) the signed distance between the robot's
collision geometry and the object's, with MuJoCo's `mj_geomDistance`. The hand that holds the handle is
excluded, since it touches the part by design (generic: the hand body; Apollo: the palm and the wrist yaw
link. Apollo's wrist roll link carries the forearm's collision capsule, so it counts as forearm). Negative
means overlap. Measured twin, no added error, MuJoCo 4.1. Reproduce with `TaskResult.min_clearance_mm`
(also printed by `objectmodel task`); the demonstration log (`log=True`) has the distance at every control
step under `clearance`, so you can see *when* it happens.

| object / part | generic, old start | generic, ready start | Apollo, old start | Apollo, ready start |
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
- **Still open on the generic arm: its forearm grazes the four doors by 4–22 mm** while they swing
  (the worst overlap was 33–71 mm before). The ready start also costs it some tolerance on the cabinet door:
  planned from a twin with 0.5° of axis error it now needs 10.7 N more than the true-joint plan (was 3.4 N),
  just over the 10 N success margin (`docs/task_bench.md`).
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
- **Next: contacts on.** With Apollo clear of every object, robot–object contacts can be enabled so a
  wrong twin also shows up as the arm being pushed by the part.
