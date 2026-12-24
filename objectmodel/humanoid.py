"""Twin-to-Task: a humanoid upper body opens real objects using only the measured twin.

The twin (what ObjectModel estimated from a capture) plans the task: where the handle is, which way
the part moves, and the path the hand must follow. The task then runs in a *separate* MuJoCo world
built from the object's ground truth. If the twin's hinge axis or pivot is wrong, the hand drags the
part along a path the real joint cannot follow, and the grasp constraint force shows it.

Robot: a generic 7-DoF-per-arm humanoid upper body on a height-adjustable pedestal (procedural MJCF,
not any company's robot model). Position-controlled joints, damped least-squares IK on the hand site,
gravity compensation. The grasp is a MuJoCo `connect` constraint switched on at contact, which is
how most manipulation benchmarks model a closed gripper. Robot geometry does not collide.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import axis_angle_to_matrix, matrix_to_quat_wxyz
from .model import ArticulatedModel, Joint

CTRL_HZ = 100
SIM_DT = 0.002
STANDOFF = 0.52  # metres between handle and torso, horizontally
SHOULDER_ABOVE_HANDLE = 0.28
# position-servo stiffness per joint, N·m/rad: strong shoulder and elbow, compliant wrist (as on real arms)
ARM_KP = {"sh_pitch": 900, "sh_roll": 900, "sh_yaw": 700, "elbow": 800, "wr_yaw": 250, "wr_pitch": 250, "wr_roll": 200}
CLEARANCE_MAX = 5.0  # metres; mj_geomDistance reports this when two geoms are farther apart
GRASP_TOL = 0.03  # the hand must be this close to the real part's surface to close on it
REACH_I_MAX = 0.10  # metres; cap on the integral correction
GRASP_COMPLIANCE = 1.0  # post-grasp servo stiffness scale. Softer arms (0.3 was tried) hide twin errors:
# a 5° slide error then passes, so the study keeps the arm stiff and lets the force reveal the error
COMFORT_REACH = 0.45  # metres from shoulder to grip: elbow bent, well inside the 0.66 m arm
FEASIBLE_FORCE_N = 120.0  # a task is feasible for a robot if, planned with the TRUE joint, it opens the part
# with a peak grasp force at or below this (a moderate pull for a humanoid arm on furniture)
FORCE_MARGIN_N = 10.0  # a twin plan succeeds if it needs at most this much more peak force than the true joint
OPEN_FRACTION = 0.85  # of the observed range

READY_BACK = 0.0  # metres the ready point sits behind the pre-grasp point (more back-off made the lid grasp marginal)
AVOID_MARGIN = 0.05  # metres: default for Robot.avoid_margin, how far the IK nullspace keeps the working arm's links
# (hand excluded) from the object
AVOID_GAIN = 40.0  # joint push per metre of intrusion, through J^T (see _avoid_term); 2 and 10 left the fridge doors touching
READY_IK_ITERS = 60  # kinematic IK passes (3 steps each) to put the arm there before the simulation starts
PHASES = (("reach", 1.6), ("approach", 1.0), ("open", 4.0), ("hold", 0.6))

ARM_JOINTS = (  # name, axis, range (rad), default
    ("sh_pitch", "0 1 0", (-3.0, 1.2), -0.5),
    ("sh_roll", "1 0 0", (-1.6, 1.6), 0.0),
    ("sh_yaw", "0 0 1", (-1.8, 1.8), 0.0),
    ("elbow", "0 1 0", (-2.5, 0.0), -1.2),
    ("wr_yaw", "0 0 1", (-1.8, 1.8), 0.0),
    ("wr_pitch", "0 1 0", (-1.4, 1.4), 0.0),
    ("wr_roll", "1 0 0", (-1.6, 1.6), 0.0),
)


# --------------------------------------------------------------------------- the robot

def _arm_xml(side: str, sign: float) -> str:
    """One 7-DoF arm hanging from the shoulder (robot frame: x forward, y left, z up)."""
    j = {n: f"{side}_{n}" for n, *_ in ARM_JOINTS}
    rng = {n: r for n, _, r, _ in ARM_JOINTS}

    def joint(n: str, axis: str) -> str:
        lo, hi = rng[n]
        if n in ("sh_roll", "sh_yaw", "wr_yaw", "wr_roll") and sign < 0:
            lo, hi = -hi, -lo
        return f'<joint name="{j[n]}" axis="{axis}" range="{lo} {hi}" damping="9" armature="0.05"/>'

    mat = 'rgba="0.80 0.75 0.62 1"'
    dark = 'rgba="0.30 0.34 0.22 1"'
    return f"""
      <body name="{side}_shoulder" pos="0 {sign * 0.21:.3f} 0.42" gravcomp="1">
        {joint("sh_pitch", "0 1 0")}{joint("sh_roll", "1 0 0")}{joint("sh_yaw", "0 0 1")}
        <geom type="sphere" size="0.055" {dark} mass="0.8"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.29" size="0.045" {mat} mass="1.6"/>
        <body name="{side}_forearm" pos="0 0 -0.30" gravcomp="1">
          {joint("elbow", "0 1 0")}
          <geom type="sphere" size="0.045" {dark} mass="0.4"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.26" size="0.038" {mat} mass="1.1"/>
          <body name="{side}_hand" pos="0 0 -0.27" gravcomp="1">
            {joint("wr_yaw", "0 0 1")}{joint("wr_pitch", "0 1 0")}{joint("wr_roll", "1 0 0")}
            <geom type="box" size="0.03 0.045 0.05" pos="0 0 -0.04" {dark} mass="0.4"/>
            <site name="{side}_grip" pos="0 0 -0.09" size="0.012" rgba="0.76 0.57 0.27 1"/>
          </body>
        </body>
      </body>"""


def robot_xml(pos: np.ndarray, yaw: float, pedestal: float) -> str:
    q = matrix_to_quat_wxyz(axis_angle_to_matrix([0, 0, 1], yaw))
    return f"""
    <body name="humanoid" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" quat="{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}">
      <geom type="cylinder" fromto="0 0 {-pedestal:.4f} 0 0 0" size="0.06" rgba="0.30 0.34 0.22 1" mass="5"/>
      <geom type="box" pos="0 0 0.25" size="0.11 0.17 0.22" rgba="0.80 0.75 0.62 1" mass="8"/>
      <geom type="box" pos="0 0 0.02" size="0.12 0.15 0.05" rgba="0.30 0.34 0.22 1" mass="2"/>
      <geom type="sphere" pos="0 0 0.62" size="0.1" rgba="0.80 0.75 0.62 1" mass="1.5"/>
      <geom type="box" pos="0.085 0 0.63" size="0.025 0.07 0.03" rgba="0.17 0.20 0.10 1" mass="0.1"/>
      {_arm_xml("r", -1.0)}
      {_arm_xml("l", 1.0)}
    </body>"""


def actuators_xml() -> str:
    rows = []
    for side in ("r", "l"):
        for n, *_ in ARM_JOINTS:
            rows.append(f'<position name="a_{side}_{n}" joint="{side}_{n}" kp="{ARM_KP[n]}" forcerange="-160 160"/>')
    return "<actuator>" + "".join(rows) + "</actuator>"


# --------------------------------------------------------------------------- twin geometry

def _joint_motion(j: Joint, dq: float, pts: np.ndarray) -> np.ndarray:
    if j.type in ("revolute", "continuous"):
        R = axis_angle_to_matrix(j.axis, dq)
        return (pts - j.origin) @ R.T + j.origin
    if j.type == "prismatic":
        return pts + dq * j.axis
    return pts


def _child_box(model: ArticulatedModel, j: Joint, q: float):
    """Child box centre and axes at joint value q (twin kinematics, parent assumed static)."""
    g = model.link(j.child).geometry
    c = _joint_motion(j, q, g.center[None])[0]
    R = g.rotation
    if j.type in ("revolute", "continuous"):
        R = axis_angle_to_matrix(j.axis, q) @ R
    return c, R, g.size


def closed_and_open(model: ArticulatedModel, j: Joint) -> tuple[float, float]:
    """Closed = the observed extreme where the child sits nearest the parent."""
    pc = model.link(j.parent).geometry.center
    d = lambda q: np.linalg.norm(_child_box(model, j, q)[0] - pc)
    qc, qf = (j.lower, j.upper) if d(j.lower) <= d(j.upper) else (j.upper, j.lower)
    return qc, qc + OPEN_FRACTION * (qf - qc)


@dataclass
class Affordance:
    joint: str
    child: str
    kind: str  # pull (prismatic) | swing (revolute)
    handle: np.ndarray  # world point at the closed pose
    normal: np.ndarray  # horizontal unit vector pointing out of the face, toward the robot
    q_closed: float
    q_open: float
    edge: np.ndarray = field(default_factory=lambda: np.zeros(3))  # hinge -> free edge (doors), horizontal


def affordance(model: ArticulatedModel, j: Joint) -> Affordance:
    qc, qo = closed_and_open(model, j)
    c, R, size = _child_box(model, j, qc)
    half = lambda d: float(np.sum(np.abs(R.T @ d) * size / 2))
    pc = model.link(j.parent).geometry.center
    if j.type == "prismatic":
        pull = np.sign(qo - qc) * j.axis
        handle = c + pull * (half(pull) + 0.012)
        normal = pull
        kind = "pull"
        edge = np.zeros(3)
    else:
        u = j.axis / np.linalg.norm(j.axis)
        r = c - j.origin
        r = r - np.dot(r, u) * u
        e = r / max(np.linalg.norm(r), 1e-9)  # from hinge toward the free edge
        thin = R[:, int(np.argmin(size))]
        normal = thin if np.dot(thin, c - pc) >= 0 else -thin
        handle = c + e * 0.72 * half(e) + normal * (half(normal) + 0.012)
        kind = "swing"
        edge = e.copy()
    n = normal.copy()
    n[2] = 0.0
    if np.linalg.norm(n) < 0.3 and kind == "swing":  # a lid lying flat: approach from its free edge
        n = edge.copy()
        n[2] = 0.0
    if np.linalg.norm(n) < 1e-6:
        raise ValueError(f"joint {j.name}: cannot find a horizontal approach direction for this face")
    n = n / np.linalg.norm(n)
    aff = Affordance(j.name, j.child, kind, handle, n, qc, qo)
    if kind == "swing":
        eh = edge - np.dot(edge, [0, 0, 1]) * np.array([0, 0, 1.0])
        aff.edge = eh / max(np.linalg.norm(eh), 1e-9)
    return aff


def plan_stance(aff: Affordance, path: np.ndarray, robot=None) -> tuple[str, np.ndarray]:
    """Pick the working arm and where its shoulder should be.

    Straight pulls: stand square to the face with the shoulder in line with the handle. Swings:
    grid-search horizontal shoulder positions and keep the one that stays nearest a comfortable
    reach along the whole predicted handle path, without the path running through the torso.
    Robots whose height is fixed (a standing humanoid) search horizontally at their shoulder height.
    """
    left = np.cross([0, 0, 1], -aff.normal)
    travel = float(np.dot(path[-1] - path[0], left))
    side = "l" if travel > 0.05 else "r"
    fixed_z = robot is not None and not robot.adjustable_height
    z = robot.shoulder_z if fixed_z else float(np.mean(path[:, 2])) + SHOULDER_ABOVE_HANDLE
    if aff.kind == "pull" and not fixed_z:
        return "r", path[0] + aff.normal * STANDOFF + np.array([0, 0, SHOULDER_ABOVE_HANDLE])
    if aff.kind == "pull":
        side = "r"
    reach = getattr(robot, "comfort_reach", COMFORT_REACH)
    best, best_cost = None, np.inf
    clearance = getattr(robot, "body_clearance", 0.15)
    for fwd in np.linspace(clearance, 0.85, 27):
        for lat in np.linspace(-0.45, 0.45, 37):
            if aff.kind == "pull" and abs(lat + 0.0) > 0.06:  # pulls stay square to the face
                continue
            sh = aff.handle + aff.normal * fwd + left * lat
            sh = np.array([sh[0], sh[1], z])
            horiz = np.linalg.norm((path - sh)[:, :2], axis=1)
            if horiz.min() < 0.22:  # the path would run through the torso
                continue
            dist = np.linalg.norm(path - sh, axis=1)
            cost = float(np.max(np.abs(dist - reach)))
            # the working arm should reach to its own side, not across the torso
            sgn = 1.0 if side == "r" else -1.0
            torso = sh + left * getattr(robot, "shoulder_lateral", 0.21) * sgn
            across = float(np.dot(np.mean(path, axis=0) - torso, left)) * sgn
            cost += 0.5 * max(0.0, across) + 1e-3 * abs(lat)  # small tie-break toward standing centred
            if cost < best_cost:
                best, best_cost = sh, cost
    if best is None:
        raise ValueError("no feasible stance: every candidate puts the handle path through the torso")
    return side, best


def handle_path(model: ArticulatedModel, j: Joint, aff: Affordance, q: float, point: np.ndarray | None = None) -> np.ndarray:
    """Where the twin says a point on the part (the handle by default) is when the joint is at q."""
    p = aff.handle if point is None else point
    return _joint_motion(j, q - aff.q_closed, p[None])[0]


STANCE_SAMPLES = 9  # handle-path samples the stance search scores; fixed so every caller gets the same stance


def _plan_body(model: ArticulatedModel, j: Joint, aff: Affordance, robot, up: np.ndarray, n: int = STANCE_SAMPLES):
    """Handle path (n waypoints, closed to open), working arm, shoulder, base position and base yaw.

    The stance is always searched over STANCE_SAMPLES path points, whatever n is, so an exported plan with
    more waypoints stands exactly where execute() stands.
    """
    sample = lambda k: np.array([handle_path(model, j, aff, aff.q_closed + f * (aff.q_open - aff.q_closed)) for f in np.linspace(0, 1, k)]) + up
    path = sample(n)
    side, shoulder = plan_stance(aff, path if n == STANCE_SAMPLES else sample(STANCE_SAMPLES), robot)
    left = np.cross([0, 0, 1], -aff.normal)
    base = shoulder + left * robot.shoulder_lateral * (1.0 if side == "r" else -1.0)
    base[2] = max(shoulder[2] - robot.shoulder_height, 0.12)
    yaw = float(np.arctan2(-aff.normal[1], -aff.normal[0]))
    return path, side, shoulder, base, yaw


PLAN_SCHEMA = "objectmodel.task_plan/1"


def task_plan(model: ArticulatedModel, j: Joint, robot=None, lift: float = 0.0, waypoints: int = 21) -> dict:
    """The plan a robot would execute for one part, as plain JSON-ready data.

    Everything comes from the twin alone, in the object's frame raised by `lift` (metres, z-up). The
    path is the handle position at evenly spaced joint values from closed to open; stance gives the
    robot base pose and working arm. The same numbers drive `execute`, so this is what the robot does.
    """
    from .robots import GenericHumanoid

    if waypoints < 2:
        raise ValueError("a plan needs at least 2 waypoints (closed and open)")
    robot = robot or GenericHumanoid()
    aff = affordance(model, j)
    up = np.array([0.0, 0.0, lift])
    path, side, shoulder, base, yaw = _plan_body(model, j, aff, robot, up, n=waypoints)
    qs = np.linspace(aff.q_closed, aff.q_open, waypoints)
    r = lambda v: [round(float(x), 5) + 0.0 for x in v]  # + 0.0 turns -0.0 into 0.0
    pg = model.link(j.parent).geometry

    def box(c, R, size):  # oriented box: centre, axes as columns, full extents
        return {"center": r(np.asarray(c) + up), "axes": [r(col) for col in np.asarray(R).T], "size": r(size)}

    return {
        "schema": PLAN_SCHEMA,
        "robot": robot.name,
        "part": j.child,
        "joint": {"name": j.name, "type": j.type, "axis": r(j.axis), "origin": r(np.asarray(j.origin) + up),
                  "q_closed": round(float(aff.q_closed), 5) + 0.0, "q_open": round(float(aff.q_open), 5) + 0.0},
        "action": aff.kind,
        "handle": r(aff.handle + up),
        "approach_normal": r(aff.normal),
        "stance": {"arm": "right" if side == "r" else "left", "base_xyz": r(base), "base_yaw": round(yaw, 5),
                   "shoulder_xyz": r(shoulder), "object_lift": round(float(lift), 5)},
        "path": [{"q": round(float(q), 5) + 0.0, "handle": r(p)} for q, p in zip(qs, path)],
        "geometry": {"parent": box(pg.center, pg.rotation, pg.size),
                     "part_closed": box(*_child_box(model, j, aff.q_closed)),
                     "part_open": box(*_child_box(model, j, aff.q_open))},
    }


# --------------------------------------------------------------------------- the scene

@dataclass
class TaskResult:
    joint: str
    kind: str
    opened_fraction: float  # of the planned opening, measured on the ground-truth joint
    peak_force_n: float
    mean_force_n: float
    max_track_mm: float
    success: bool  # see judge(): grasped, opened >= 90 %, peak force <= FEASIBLE_FORCE_N
    grasped: bool = True
    grasp_gap_mm: float = 0.0  # hand-to-part distance when the hand tried to close
    min_clearance_mm: float = float("inf")  # closest robot (hand excluded) came to the object; < 0 overlaps
    clearance_body: str = ""  # the robot body at that closest approach
    contacts: bool = False  # robot-object contacts were on (see execute)
    peak_contact_n: float = 0.0  # largest total normal force between robot and object outside the grasp
    contact_body: str = ""  # the robot body carrying most of that force
    frames: list = field(default_factory=list, repr=False)
    log: dict = field(default_factory=dict, repr=False)  # per-control-step demonstration data

    def summary(self) -> dict:
        def clean(v):
            if isinstance(v, float):
                return round(v, 3) if np.isfinite(v) else None  # JSON has no infinity
            return v
        return {k: clean(v) for k, v in self.__dict__.items() if k not in ("frames", "log")}

    def save_demo(self, path: str, **meta) -> None:
        """Write the run as a demonstration (one row per control step) for teleop/learning pipelines."""
        if not self.log:
            raise ValueError("no demonstration log recorded; run with log=True")
        np.savez_compressed(path, **{k: np.asarray(v) for k, v in self.log.items()},
                            meta=np.array(str({**meta, **self.summary()})))


def _avoid_term(mujoco, m, ik, avoid, arm_v, margin: float = None, gain: float = None) -> np.ndarray:
    """Joint motion that pushes the arm's links away from the object, for the IK nullspace.

    For every (robot geom, object geom) pair closer than `margin` on the reference pose, the robot's
    nearest point is pushed along the separating direction, harder the deeper it is inside the margin,
    and the push is mapped to the arm's joints through that point's Jacobian (J^T f, a virtual spring)."""
    margin = AVOID_MARGIN if margin is None else margin
    gain = AVOID_GAIN if gain is None else gain
    out = np.zeros(len(arm_v))
    fromto = np.zeros(6)
    jacp = np.zeros((3, m.nv))
    for gr, go in avoid:
        dist = mujoco.mj_geomDistance(m, ik, gr, go, margin, fromto)
        if dist >= margin:
            continue
        v = fromto[0:3] - fromto[3:6]  # object point -> robot point
        n = np.linalg.norm(v)
        if n < 1e-9:
            continue
        v = v / n if dist >= 0 else -v / n  # inside the object the closest points swap sides
        mujoco.mj_jac(m, ik, jacp, None, fromto[0:3], m.geom_bodyid[gr])
        out += jacp[:, arm_v].T @ (gain * (margin - dist) * v)
    return out


def _ik_step(mujoco, m, ik, d, q_ref, arm, arm_q, arm_v, site, target, default, iters: int = 3, lam: float = 0.03,
             avoid=None, margin: float | None = None):
    """Damped least-squares IK on the reference configuration (not the lagging measured one).

    The hand position is the primary task. In the nullspace (the arm has 7 joints for a 3-D target) it
    drifts toward the default posture and, given `avoid` pairs, keeps its links clear of the object."""
    jacp = np.zeros((3, m.nv))
    lo, hi = m.jnt_range[arm, 0], m.jnt_range[arm, 1]
    for _ in range(iters):
        ik.qpos[:] = d.qpos
        ik.qpos[arm_q] = q_ref
        mujoco.mj_kinematics(m, ik)
        mujoco.mj_comPos(m, ik)
        err = target - ik.site_xpos[site]
        if np.linalg.norm(err) < 1e-4:
            break
        mujoco.mj_jacSite(m, ik, jacp, None, site)
        J = jacp[:, arm_v]
        dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(3), err)
        secondary = 0.05 * (default - q_ref)
        if avoid:
            secondary = secondary + _avoid_term(mujoco, m, ik, avoid, arm_v, margin)
        dq += (np.eye(len(arm_v)) - np.linalg.pinv(J) @ J) @ secondary
        q_ref = np.clip(q_ref + np.clip(dq, -0.08, 0.08), lo, hi)
    return q_ref


def judge(r: "TaskResult", oracle: "TaskResult | None" = None) -> bool:
    """The one success rule.

    Without an oracle (is the task doable at all?): the hand really grasped the part, the part opened
    at least 90 %, and the peak grasp force stayed at or below FEASIBLE_FORCE_N.
    With an oracle (did the twin cost anything?): additionally the twin plan needed at most
    FORCE_MARGIN_N more peak force than the same task planned with the true joint.
    """
    ok = bool(r.grasped and r.opened_fraction >= 0.9 and r.peak_force_n <= FEASIBLE_FORCE_N)
    if oracle is not None:
        ok = ok and r.peak_force_n <= oracle.peak_force_n + FORCE_MARGIN_N
    return ok


def _distance_to_body(mujoco, m, d, body: int, p: np.ndarray) -> float:
    """Distance from point p to the nearest box geom of `body` (0 inside)."""
    best = np.inf
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != body or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
            continue
        R = d.geom_xmat[g].reshape(3, 3)
        local = R.T @ (p - d.geom_xpos[g])
        half = m.geom_size[g]
        outside = np.maximum(np.abs(local) - half, 0.0)
        best = min(best, float(np.linalg.norm(outside)))
    return best


def _clearance_pairs(mujoco, m, robot_root: int, site: int, part: int, robot) -> list[tuple[int, int]]:
    """(robot geom, object geom) pairs for the clearance check: robot collision geoms minus the hand, and
    every geom of the object (its whole body tree, found from the moving part) plus its stand."""
    def ancestors(b):
        out = []
        while b > 0:
            out.append(b)
            b = m.body_parentid[b]
        return out

    hand = ancestors(m.site_bodyid[site])[: robot.hand_links]
    obj_root = ancestors(part)[-1]  # the object's top body, directly under the world

    def robot_geom(g):
        b = m.geom_bodyid[g]
        chain = ancestors(b)
        if robot_root not in chain or any(h in chain for h in hand):
            return False
        return robot.collision_group is None or m.geom_group[g] == robot.collision_group

    stand = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "stand")
    obj = [g for g in range(m.ngeom) if obj_root in ancestors(m.geom_bodyid[g])] + ([stand] if stand >= 0 else [])
    return [(gr, go) for gr in range(m.ngeom) if robot_geom(gr) for go in obj]


# collision bits for contacts=True: (contype, conaffinity); two geoms touch when either one's contype
# shares a bit with the other's conaffinity
_PART, _OBJECT = (4, 0), (8, 0)  # the moving part; the rest of the object and its stand (never each other)
_HAND, _BODY = (2, 0), (2, 12)  # the holding hand meets nothing (the grasp is a constraint, not fingers); the rest of the robot meets the object


def _set_contacts(mujoco, m, robot_root: int, site: int, part: int, robot, solid_object: bool) -> tuple[set, set]:
    """Set collision bits: robot geoms never collide with each other or the floor, and with
    solid_object the object is solid to the robot (see the bits above).

    The robot's base is welded to the world, so MuJoCo does not filter contacts between it and its child
    bodies: the generic arm's shoulder spheres sat inside its torso and pushed on it (up to tens of kN)
    throughout every task, and its forearm hit the torso. The arm relies on joint limits instead.
    Returns (robot geoms, object geoms) for the contact-force report."""
    def ancestors(b):
        out = []
        while b > 0:
            out.append(b)
            b = m.body_parentid[b]
        return out

    hand = ancestors(m.site_bodyid[site])[: robot.hand_links]
    obj_root = ancestors(part)[-1]
    stand = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "stand")
    robot_geoms, object_geoms = set(), set()
    for g in range(m.ngeom):
        chain = ancestors(m.geom_bodyid[g])
        if robot_root in chain:
            solid = m.geom_group[g] == robot.collision_group if robot.collision_group is not None else \
                (m.geom_contype[g] or m.geom_conaffinity[g])
            if solid:
                m.geom_contype[g], m.geom_conaffinity[g] = _HAND if any(h in chain for h in hand) else _BODY
                robot_geoms.add(g)
        elif solid_object and (obj_root in chain or g == stand):
            m.geom_contype[g], m.geom_conaffinity[g] = _PART if part in chain else _OBJECT
            object_geoms.add(g)
    # MuJoCo filters by body first, with each body's bits (the OR of its geoms') fixed at compile time
    m.body_contype[:] = 0
    m.body_conaffinity[:] = 0
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        m.body_contype[b] |= m.geom_contype[g]
        m.body_conaffinity[b] |= m.geom_conaffinity[g]
    return robot_geoms, object_geoms


def _smooth(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * (3 - 2 * s)


def execute(world_mjcf: str, world_child: str, world_joint: str, world_q: tuple[float, float],
            twin: ArticulatedModel, twin_joint: Joint, robot=None, lift: float = 0.0,
            render: bool = False, fps: int = 30, size=(960, 540), log: bool = False,
            handle_shift: np.ndarray | None = None, ready_start: bool = True, contacts: bool = False,
            avoid: bool = True, native_ik: bool = False) -> TaskResult:
    """Plan with the twin, act in the world.

    world_q is (closed, open) for the world's own joint, which may use the opposite sign convention
    from the twin's; it is used only to set the starting state and to score the result.
    lift raises the whole object (on a stand) to a robot's working height.
    ready_start=False starts the arm in the robot's default pose (the behaviour before the ready pose,
    kept for comparison).
    contacts=True makes the object solid to the robot: any robot collision geom that meets it is pushed
    back, and the force is reported as peak_contact_n. The holding hand still passes through the object:
    the grasp is a constraint, not finger contact, and the palm model is wider than a real grip on a handle.
    avoid=True (default) keeps the working arm's links robot.avoid_margin clear of the object in the IK nullspace
    (off for robots whose margin is 0); avoid=False is the IK before that term, kept for comparison.
    native_ik=True runs the same IK step in C++ against MuJoCo's C API (cpp/ik_mujoco.cpp, built separately;
    it matches the Python step to ~1e-16 rad and is ~20x faster).
    """
    import re

    import mujoco

    from .robots import GenericHumanoid

    robot = robot or GenericHumanoid()
    up = np.array([0.0, 0.0, lift])
    aff = affordance(twin, twin_joint)
    if handle_shift is not None:  # study handle-localisation error: the twin believes the handle is elsewhere
        aff.handle = aff.handle + np.asarray(handle_shift, float)
    handle_w = aff.handle + up  # world-space handle (the object may sit on a stand)
    path, side, shoulder, base, yaw = _plan_body(twin, twin_joint, aff, robot, up)
    left = np.cross([0, 0, 1], -aff.normal)
    sgn = 1.0 if side == "r" else -1.0
    world = world_mjcf if contacts else world_mjcf.replace('contype="1" conaffinity="1"', 'contype="0" conaffinity="0"')
    if lift:
        # put the object on a stand: shift its root body and draw the stand under it
        def shift(mm):
            moved = np.array(mm.group(2).split(), float) + up
            return mm.group(1) + " ".join(f"{v:.5f}" for v in moved) + mm.group(3)

        world = re.sub(r'(<worldbody>.*?<body name="[^"]+" pos=")([^"]+)(")', shift, world, count=1, flags=re.S)
        g = twin.root.geometry
        world = world.replace(
            "  </worldbody>",
            f'    <geom name="stand" type="box" pos="{g.center[0]:.4f} {g.center[1]:.4f} {lift / 2:.4f}" '
            f'size="{g.size[0] / 2:.4f} {g.size[1] / 2:.4f} {lift / 2:.4f}" rgba="0.36 0.40 0.25 1"/>\n  </worldbody>', 1)
    xml = robot.compose(world, base, yaw, world_child, side)
    m = mujoco.MjModel.from_xml_string(xml)
    m.opt.timestep = SIM_DT
    # gravity-compensation feedforward on the robot's own bodies, as a real arm controller provides
    # (without it, compliant position servos sag several centimetres off the IK reference)
    root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, robot.root_body)
    if root < 0:
        raise ValueError(f"robot root body {robot.root_body!r} not found in the scene")
    for b in range(m.nbody):
        a = b
        while a > 0 and a != root:
            a = m.body_parentid[a]
        if a == root:
            m.body_gravcomp[b] = 1.0
    d = mujoco.MjData(m)
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, world_joint)
    qadr = m.jnt_qposadr[jid]
    d.qpos[qadr] = world_q[0]
    pose = robot.default_pose(side)
    for name, v in pose.items():
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        if j >= 0:
            d.qpos[m.jnt_qposadr[j]] = v
    mujoco.mj_forward(m, d)
    for a in range(m.nu):  # every servo holds where it starts
        if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT:
            d.ctrl[a] = d.qpos[m.jnt_qposadr[m.actuator_trnid[a, 0]]]
    names = robot.ik_joints(side)
    arm = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
    arm_q = [m.jnt_qposadr[a] for a in arm]
    arm_v = [m.jnt_dofadr[a] for a in arm]
    arm_acts = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, robot.actuator_for(n)) for n in names]
    default = np.array([pose.get(n, 0.0) for n in names])
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, robot.grip_site(side))
    child = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, world_child)
    eq = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp")
    anchor = np.array(robot.anchor(side))
    missing = [n for n, i in [("world joint " + world_joint, jid), ("grip site", site), ("part " + world_child, child),
                              ("grasp constraint", eq)] + [(f"joint {n}", a) for n, a in zip(names, arm)]
               + [(f"actuator for {n}", a) for n, a in zip(names, arm_acts)] if i < 0]
    if missing:
        raise ValueError("scene is missing: " + ", ".join(missing))
    q_ref = d.qpos[arm_q].copy()
    pairs = _clearance_pairs(mujoco, m, root, site, child, robot)
    chain, b = set(), m.site_bodyid[site]
    while b > 0:
        chain.add(b)
        b = m.body_parentid[b]
    margin = getattr(robot, "avoid_margin", AVOID_MARGIN)
    avoid_pairs = [(gr, go) for gr, go in pairs if m.geom_bodyid[gr] in chain] if avoid and margin > 0 else None
    if native_ik:
        from .native import IKStep

        native_step = IKStep(m, arm, arm_q, arm_v, site, avoid_pairs, margin, AVOID_GAIN)
        ik_step = lambda q, goal: native_step(ik, d, q, goal, default)
    else:
        ik_step = lambda q, goal: _ik_step(mujoco, m, ik, d, q, arm, arm_q, arm_v, site, goal, default,
                                           avoid=avoid_pairs, margin=margin)
    robot_geoms, object_geoms = _set_contacts(mujoco, m, root, site, child, robot, contacts)
    contact_peak, contact_body, f6 = 0.0, -1, np.zeros(6)
    clearance, clear_body, clr_now = float("inf"), -1, CLEARANCE_MAX
    ik = mujoco.MjData(m)  # kinematic copy: IK runs on the reference pose, the servos track it

    pre = handle_w + aff.normal * 0.12
    if ready_start:
        # start with the hand at a ready point in front of the part, not wherever the default pose puts it:
        # standing this close, the default pose has the forearm inside the cabinet before the task begins
        ready = pre + aff.normal * READY_BACK
        for _ in range(READY_IK_ITERS):
            q_ref = ik_step(q_ref, ready)
        d.qpos[arm_q] = q_ref
        d.ctrl[arm_acts] = q_ref
        mujoco.mj_forward(m, d)
    ends = np.cumsum([dur for _, dur in PHASES])
    total = float(ends[-1])
    steps_per_ctrl = int(round(1.0 / (CTRL_HZ * SIM_DT)))
    forces, tracks, frames = [], [], []
    rec = {k: [] for k in ("t", "phase", "q_ref", "q", "hand", "target", "object_q", "grasp_force", "clearance")} if log else None
    phase_names = [p for p, _ in PHASES]
    renderer = None
    if render:
        renderer = mujoco.Renderer(m, size[1], size[0])
        cam = mujoco.MjvCamera()
        cam.lookat[:] = 0.5 * handle_w + 0.5 * np.array([base[0], base[1], handle_w[2]]) + np.array([0, 0, 0.1])
        cam.distance = 2.5 if robot.adjustable_height else 3.1
        # three-quarter side view from the working arm's side: arm, hand and moving part all visible
        # stand beside the working arm, a little toward the robot, and look across at the part's face
        # (MuJoCo's free camera sits opposite its azimuth direction)
        lateral = -left if side == "r" else left
        v = lateral * 1.0 + aff.normal * 0.45
        cam.azimuth = float(np.degrees(np.arctan2(-v[1], -v[0])))
        cam.elevation = -14.0
    start_site = d.site_xpos[site].copy()
    grasp_point = aff.handle.copy()
    grasped, grasp_gap = False, float("inf")
    i_corr = np.zeros(3)  # integral correction: joint friction leaves position servos short of the reference
    t, step, next_frame = 0.0, 0, 0.0
    while t < total:
        if step % steps_per_ctrl == 0:
            if t < ends[0]:
                target = start_site + (pre - start_site) * _smooth(t / ends[0])
            elif t < ends[1]:
                target = pre + (handle_w - pre) * _smooth((t - ends[0]) / (ends[1] - ends[0]))
            elif t < ends[2]:
                if not grasped and np.isinf(grasp_gap):
                    # close the hand only if it is actually touching the real part (not the twin's guess)
                    grasp_gap = _distance_to_body(mujoco, m, d, child, d.site_xpos[site])
                    if grasp_gap <= GRASP_TOL:
                        Rc = d.xmat[child].reshape(3, 3)
                        m.eq_data[eq][0:3] = anchor
                        m.eq_data[eq][3:6] = Rc.T @ (d.site_xpos[site] - d.xpos[child])
                        d.eq_active[eq] = 1
                        grasped = True
                        if GRASP_COMPLIANCE != 1.0:
                            for a in arm_acts:  # a position servo's kp and its bias term scale together
                                m.actuator_gainprm[a, 0] *= GRASP_COMPLIANCE
                                m.actuator_biasprm[a, 1] *= GRASP_COMPLIANCE
                        grasp_point = d.site_xpos[site].copy() - up  # plan where the hand actually holds
                s_ = _smooth((t - ends[1]) / (ends[2] - ends[1]))
                target = handle_path(twin, twin_joint, aff, aff.q_closed + s_ * (aff.q_open - aff.q_closed), grasp_point) + up
            else:
                target = handle_path(twin, twin_joint, aff, aff.q_open, grasp_point) + up
            # task-space integral action for robots with joint friction (it leaves position servos short of
            # the reference): adapt while reaching, then let it fade once the part guides the hand
            if not grasped:
                i_corr = np.clip(i_corr + robot.reach_ki * (target - d.site_xpos[site]), -REACH_I_MAX, REACH_I_MAX)
            else:
                i_corr *= 0.98
            q_ref = ik_step(q_ref, target + i_corr)
            err = target - d.site_xpos[site]
            d.ctrl[arm_acts] = q_ref
            if rec is not None:
                rows_ = np.flatnonzero(d.efc_type[: d.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY)
                rec["t"].append(t)
                rec["clearance"].append(clr_now)  # latest 20 Hz sample (it lags by up to 4 control steps)
                rec["phase"].append(int(np.searchsorted(ends, t, side="right")))
                rec["q_ref"].append(q_ref.copy())
                rec["q"].append(d.qpos[arm_q].copy())
                rec["hand"].append(d.site_xpos[site].copy())
                rec["target"].append(np.asarray(target, float).copy())
                rec["object_q"].append(float(d.qpos[qadr]))
                rec["grasp_force"].append(float(np.linalg.norm(d.efc_force[rows_])) if (len(rows_) and d.eq_active[eq]) else 0.0)
            if (step // steps_per_ctrl) % 5 == 0:  # 20 Hz is plenty to catch an arm sweeping into the object
                clr_now = CLEARANCE_MAX
                for gr, go in pairs:
                    dist = mujoco.mj_geomDistance(m, d, gr, go, CLEARANCE_MAX, None)  # capped at CLEARANCE_MAX
                    clr_now = min(clr_now, dist)
                    if dist < clearance and dist < CLEARANCE_MAX:
                        clearance, clear_body = dist, m.geom_bodyid[gr]
            if contacts:
                push, per = 0.0, {}
                for i in range(d.ncon):
                    g1, g2 = d.contact[i].geom1, d.contact[i].geom2
                    gr = g1 if g1 in robot_geoms and g2 in object_geoms else g2 if g2 in robot_geoms and g1 in object_geoms else -1
                    if gr < 0:
                        continue
                    mujoco.mj_contactForce(m, d, i, f6)
                    push += abs(f6[0])
                    per[m.geom_bodyid[gr]] = per.get(m.geom_bodyid[gr], 0.0) + abs(f6[0])
                if push > contact_peak:
                    contact_peak, contact_body = push, max(per, key=per.get)
                if rec is not None:
                    rec.setdefault("contact_force", []).append(push)
            if ends[1] <= t < ends[3] and d.eq_active[eq]:
                rows = np.flatnonzero(d.efc_type[: d.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY)
                forces.append(float(np.linalg.norm(d.efc_force[rows])) if len(rows) else 0.0)
                tracks.append(float(np.linalg.norm(err)))
        mujoco.mj_step(m, d)
        if renderer is not None and t >= next_frame:
            renderer.update_scene(d, cam)
            frames.append(renderer.render().copy())
            next_frame += 1.0 / fps
        t += SIM_DT
        step += 1
    if renderer is not None:
        renderer.close()
    span = world_q[1] - world_q[0]
    opened = (d.qpos[qadr] - world_q[0]) / span if span else 0.0
    peak = max(forces) if forces else 0.0
    res = TaskResult(twin_joint.name, aff.kind, float(opened), peak, float(np.mean(forces)) if forces else 0.0,
                     1000 * max(tracks) if tracks else 0.0, False, grasped, 1000 * grasp_gap,
                     min_clearance_mm=1000 * min(clearance, CLEARANCE_MAX) if pairs else float("inf"),
                     clearance_body=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, clear_body) or "" if clear_body >= 0 else "",
                     contacts=contacts, peak_contact_n=contact_peak,
                     contact_body=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, contact_body) or "" if contact_body >= 0 else "")
    res.success = judge(res)
    res.frames = frames
    if rec is not None:
        res.log = {**rec, "joint_names": np.array(names), "phase_names": np.array(phase_names)}
    return res
