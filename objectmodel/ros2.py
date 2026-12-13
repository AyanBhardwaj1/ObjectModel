"""Task plans as ROS 2 messages, so a plan drops into a ROS 2 stack without a custom parser.

Each task becomes plain JSON-ready dicts shaped exactly like these ROS 2 message types (field names and
nesting as in their .msg definitions):

* ``base_pose``         geometry_msgs/msg/PoseStamped  where the robot base stands, facing the part
* ``handle_path``       nav_msgs/msg/Path              the handle, closed to open, from the twin
* ``joint_trajectory``  trajectory_msgs/msg/JointTrajectory  the arm reference the controller tracks

The joint trajectory comes from a rehearsal: the same controller that ``objectmodel task`` runs, simulated
against the twin itself (never the ground truth). It is the kinematic reference (``q_ref``) sent to the
position servos, sampled at ``rate_hz``. Orientations in the path are identity: the controller steers the
hand's position only.

JSON is valid YAML, so a message can be passed straight to ``ros2 topic pub``; with rclpy,
``rosidl_runtime_py.set_message_fields(msg, d)`` fills a message from one of these dicts.
"""
from __future__ import annotations

import math

import numpy as np

from .humanoid import closed_and_open, execute, task_plan
from .model import ArticulatedModel, Joint

ROS2_SCHEMA = "objectmodel.ros2_plan/1"
DEFAULT_RATE_HZ = 20.0


def _duration(t: float) -> dict:
    """builtin_interfaces/msg/Duration; nanosec is always in [0, 1e9)."""
    ns = int(round(t * 1e9))
    return {"sec": ns // 1_000_000_000, "nanosec": ns % 1_000_000_000}


def _header(frame_id: str) -> dict:
    """std_msgs/msg/Header with a zero stamp: the receiver stamps it when it publishes."""
    return {"stamp": {"sec": 0, "nanosec": 0}, "frame_id": frame_id}


def _pose(xyz, yaw: float = 0.0) -> dict:
    """geometry_msgs/msg/Pose: a position and a rotation of `yaw` radians about z."""
    x, y, z = (round(float(v), 5) + 0.0 for v in xyz)
    return {"position": {"x": x, "y": y, "z": z},
            "orientation": {"x": 0.0, "y": 0.0, "z": round(math.sin(yaw / 2), 6) + 0.0, "w": round(math.cos(yaw / 2), 6)}}


def yaw_quaternion(yaw: float) -> tuple[float, float, float, float]:
    """(x, y, z, w) for a rotation of `yaw` about z, as ROS orders quaternion fields."""
    return 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)


def joint_trajectory(times, positions, joint_names, rate_hz: float = DEFAULT_RATE_HZ) -> dict:
    """trajectory_msgs/msg/JointTrajectory from a densely sampled reference.

    Resamples (times, positions) to `rate_hz` by linear interpolation, keeps the last sample, and fills
    velocities by finite differences. time_from_start starts at 0 and strictly increases.
    """
    t = np.asarray(times, float)
    q = np.asarray(positions, float)
    if t.ndim != 1 or q.shape != (len(t), len(joint_names)) or len(t) < 2:
        raise ValueError("need at least 2 samples, one row of positions per time, one column per joint")
    if rate_hz <= 0:
        raise ValueError("rate_hz must be positive")
    t = t - t[0]
    ts = np.arange(0.0, t[-1], 1.0 / rate_hz)
    if t[-1] - ts[-1] > 1e-9:
        ts = np.append(ts, t[-1])
    qs = np.stack([np.interp(ts, t, q[:, k]) for k in range(q.shape[1])], axis=1)
    vs = np.gradient(qs, ts, axis=0)
    r = lambda v: [round(float(x), 6) + 0.0 for x in v]
    return {
        "header": _header(""),
        "joint_names": list(joint_names),
        "points": [{"positions": r(p), "velocities": r(v), "accelerations": [], "effort": [],
                    "time_from_start": _duration(float(tt))} for tt, p, v in zip(ts, qs, vs)],
    }


REHEARSAL_FRICTION = 1.0  # N (slides) or N·m (hinges): holds a part still against the twin's small axis tilt


def rehearse(twin: ArticulatedModel, joint: Joint, robot=None, lift: float = 0.0):
    """Run the task controller against the twin's own simulation and return its TaskResult (with log).

    The twin's axes are measured, so a drawer's slide tilts by a fraction of a degree; with the twin's
    near-zero friction it would roll open under gravity before the hand arrives. Real furniture has
    static friction, so the rehearsal world gives every joint REHEARSAL_FRICTION.
    """
    import re

    from .export import to_mjcf

    world = re.sub(r'frictionloss="[^"]*"', f'frictionloss="{REHEARSAL_FRICTION}"', to_mjcf(twin))
    return execute(world, joint.child, joint.name, closed_and_open(twin, joint), twin, joint,
                   robot=robot, lift=lift, log=True)


def ros2_task(twin: ArticulatedModel, joint: Joint, robot=None, lift: float = 0.0,
              waypoints: int = 21, rate_hz: float = DEFAULT_RATE_HZ, frame_id: str = "object") -> dict:
    """One task as ROS 2 messages: base pose, handle path and the rehearsed arm trajectory.

    Everything is in `frame_id`, the object's root frame raised by `lift` (metres, z up), matching
    `task_plan`. The robot's own frame is the base pose.
    """
    from .robots import GenericHumanoid

    robot = robot or GenericHumanoid()
    plan = task_plan(twin, joint, robot, lift=lift, waypoints=waypoints)
    st = plan["stance"]
    res = rehearse(twin, joint, robot, lift)
    log = res.log
    return {
        "schema": ROS2_SCHEMA,
        "robot": robot.name,
        "part": plan["part"],
        "joint": plan["joint"]["name"],
        "action": plan["action"],
        "arm": st["arm"],
        "base_pose": {"header": _header(frame_id), "pose": _pose(st["base_xyz"], st["base_yaw"])},
        "handle_path": {"header": _header(frame_id),
                        "poses": [{"header": _header(frame_id), "pose": _pose(w["handle"])} for w in plan["path"]]},
        "joint_trajectory": joint_trajectory(log["t"], log["q_ref"], [str(n) for n in log["joint_names"]], rate_hz),
        "rehearsal": {"opened_fraction": round(res.opened_fraction, 4), "peak_force_n": round(res.peak_force_n, 2),
                      "grasped": res.grasped, "success": res.success,
                      "note": "the controller run against the twin's own simulation; scoring against the real object is `objectmodel task`"},
    }


def ros2_tasks(object_name: str, seed: int = 0, noise_mm: float = 1.0, robot: str = "generic",
               waypoints: int = 21, rate_hz: float = DEFAULT_RATE_HZ) -> dict:
    """Reconstruct an object's twin and export every first-level door, drawer and lid as ROS 2 messages."""
    from . import synthetic as s
    from .pipeline import run
    from .robots import get_robot
    from .tasks import work_height_lift

    bot = get_robot(robot)
    obj = s.CATALOGUE[object_name]()
    ts = s.generate_tracks(obj, seed=seed, noise=noise_mm / 1000)
    twin = run(ts, hint=object_name.replace("_", " "), use_llm=False).model
    tasks = [ros2_task(twin, tj, bot, lift=work_height_lift(twin, tj, bot), waypoints=waypoints, rate_hz=rate_hz)
             for tj in twin.joints if tj.parent == twin.root.name and tj.type in ("revolute", "prismatic")]
    return {"schema": ROS2_SCHEMA, "object": object_name, "robot": bot.name, "frame_id": "object",
            "frame": "object root, metres, z up", "tasks": tasks}


__all__ = ["ROS2_SCHEMA", "joint_trajectory", "rehearse", "ros2_task", "ros2_tasks", "yaw_quaternion"]
