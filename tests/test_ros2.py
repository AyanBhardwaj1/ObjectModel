"""ROS 2 message export: message shapes, trajectory timing, and the rehearsal against the twin."""
import json
import math

import numpy as np
import pytest

from objectmodel import synthetic as s
from objectmodel.cli import main
from objectmodel.humanoid import task_plan
from objectmodel.pipeline import run
from objectmodel.robots import GenericHumanoid
from objectmodel.ros2 import ROS2_SCHEMA, _duration, joint_trajectory, rehearse, ros2_task, ros2_tasks
from objectmodel.tasks import work_height_lift


def _seconds(d):
    return d["sec"] + d["nanosec"] / 1e9


@pytest.fixture(scope="module")
def laptop_twin():
    ts = s.generate_tracks(s.CATALOGUE["laptop"](), seed=0, noise=0.001)
    return run(ts, hint="laptop", use_llm=False).model


@pytest.fixture(scope="module")
def cabinet_twin():
    ts = s.generate_tracks(s.CATALOGUE["kitchen_cabinet"](), seed=0, noise=0.001)
    return run(ts, hint="kitchen cabinet", use_llm=False).model


def test_duration_fields_are_normalised():
    assert _duration(0.0) == {"sec": 0, "nanosec": 0}
    assert _duration(7.25) == {"sec": 7, "nanosec": 250_000_000}
    assert _duration(0.9999999999) == {"sec": 1, "nanosec": 0}  # rounding never yields nanosec == 1e9


def test_joint_trajectory_resamples_and_differentiates():
    t = np.linspace(0.0, 2.0, 401)
    q = np.stack([0.5 * t, -t, np.full_like(t, 0.3)], axis=1)  # constant velocities 0.5, -1, 0
    jt = joint_trajectory(t, q, ["a", "b", "c"], rate_hz=10)
    times = [_seconds(p["time_from_start"]) for p in jt["points"]]
    assert times[0] == 0.0 and times[-1] == pytest.approx(2.0)
    assert all(b > a for a, b in zip(times, times[1:]))
    assert len(jt["points"]) == 21
    for p, tt in zip(jt["points"], times):
        assert p["positions"] == pytest.approx([0.5 * tt, -tt, 0.3], abs=1e-6)
        assert p["velocities"] == pytest.approx([0.5, -1.0, 0.0], abs=1e-6)
        assert isinstance(p["time_from_start"]["sec"], int) and 0 <= p["time_from_start"]["nanosec"] < 10 ** 9
    assert jt["joint_names"] == ["a", "b", "c"] and jt["header"]["stamp"] == {"sec": 0, "nanosec": 0}


def test_joint_trajectory_keeps_an_off_grid_end():
    jt = joint_trajectory([0.0, 1.05], [[0.0], [1.0]], ["a"], rate_hz=10)
    assert _seconds(jt["points"][-1]["time_from_start"]) == pytest.approx(1.05)
    assert jt["points"][-1]["positions"] == [1.0]


@pytest.mark.parametrize("t, q, names, rate", [
    ([0.0], [[0.0]], ["a"], 10),  # one sample
    ([0.0, 1.0], [[0.0], [1.0]], ["a", "b"], 10),  # columns do not match joint names
    ([0.0, 1.0], [[0.0], [1.0]], ["a"], 0),  # rate
])
def test_joint_trajectory_rejects_bad_input(t, q, names, rate):
    with pytest.raises(ValueError):
        joint_trajectory(t, q, names, rate_hz=rate)


def test_ros2_task_messages_match_the_plan(laptop_twin):
    robot = GenericHumanoid()
    j = next(j for j in laptop_twin.joints if j.parent == laptop_twin.root.name and j.type == "revolute")
    lift = work_height_lift(laptop_twin, j, robot)
    out = ros2_task(laptop_twin, j, robot, lift=lift, waypoints=11)
    plan = task_plan(laptop_twin, j, robot, lift=lift, waypoints=11)
    json.dumps(out)  # JSON-ready (and so valid YAML for `ros2 topic pub`)
    assert out["schema"] == ROS2_SCHEMA and out["arm"] == plan["stance"]["arm"]

    bp = out["base_pose"]
    assert bp["header"]["frame_id"] == "object"
    pos = bp["pose"]["position"]
    assert [pos["x"], pos["y"], pos["z"]] == pytest.approx(plan["stance"]["base_xyz"], abs=1e-5)
    o = bp["pose"]["orientation"]
    assert math.hypot(o["x"], o["y"], o["z"], o["w"]) == pytest.approx(1.0, abs=1e-5)
    assert 2 * math.atan2(o["z"], o["w"]) == pytest.approx(plan["stance"]["base_yaw"], abs=1e-4)

    poses = out["handle_path"]["poses"]
    assert len(poses) == 11
    for ps, w in zip(poses, plan["path"]):
        p = ps["pose"]["position"]
        assert [p["x"], p["y"], p["z"]] == pytest.approx(w["handle"], abs=1e-5)
        assert ps["pose"]["orientation"] == {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}

    jt = out["joint_trajectory"]
    side = "r" if out["arm"] == "right" else "l"
    assert jt["joint_names"] == robot.ik_joints(side)
    assert all(len(p["positions"]) == len(jt["joint_names"]) == len(p["velocities"]) for p in jt["points"])
    assert _seconds(jt["points"][-1]["time_from_start"]) == pytest.approx(7.2, abs=0.02)
    assert out["rehearsal"]["success"] and out["rehearsal"]["grasped"]


def test_trajectory_stays_inside_joint_limits(laptop_twin):
    import mujoco

    from objectmodel.export import to_mjcf

    robot = GenericHumanoid()
    j = next(j for j in laptop_twin.joints if j.parent == laptop_twin.root.name and j.type == "revolute")
    out = ros2_task(laptop_twin, j, robot, lift=work_height_lift(laptop_twin, j, robot))
    side = "r" if out["arm"] == "right" else "l"
    m = mujoco.MjModel.from_xml_string(robot.compose(to_mjcf(laptop_twin), np.array([0.0, -1.0, 0.5]), 0.0, j.child, side))
    names = out["joint_trajectory"]["joint_names"]
    lo_hi = np.array([m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in names])
    q = np.array([p["positions"] for p in out["joint_trajectory"]["points"]])
    assert np.all(q >= lo_hi[:, 0] - 1e-6) and np.all(q <= lo_hi[:, 1] + 1e-6)


def test_rehearsal_drawer_waits_for_the_hand(cabinet_twin):
    """The twin's slide tilts slightly; without friction the drawer rolled open before the hand arrived."""
    j = next(j for j in cabinet_twin.joints if j.type == "prismatic")
    robot = GenericHumanoid()
    res = rehearse(cabinet_twin, j, robot, lift=work_height_lift(cabinet_twin, j, robot))
    phase = np.array(res.log["phase"])
    q = np.array(res.log["object_q"])
    assert abs(q[phase == 0][-1] - q[0]) < 1e-3  # still closed at the end of the reach
    assert res.grasped and res.success


def test_ros2_tasks_covers_every_first_level_joint():
    out = ros2_tasks("kitchen_cabinet")
    assert out["schema"] == ROS2_SCHEMA and out["frame_id"] == "object"
    assert sorted(t["action"] for t in out["tasks"]) == ["pull", "swing"]


def test_cli_plan_ros2(tmp_path, capsys):
    path = tmp_path / "laptop_ros2.json"
    assert main(["plan", "laptop", "--ros2", "--rate", "10", "--waypoints", "5", "--out", str(path)]) == 0
    data = json.loads(path.read_text())
    t = data["tasks"][0]
    assert len(t["handle_path"]["poses"]) == 5
    assert len(t["joint_trajectory"]["points"]) == 73  # 7.2 s at 10 Hz, both ends
    assert "rehearsal ok" in capsys.readouterr().out
    assert main(["plan", "laptop", "--ros2", "--rate", "0"]) == 2


@pytest.mark.skipif(__import__("objectmodel.robots", fromlist=["menagerie_path"]).menagerie_path() is None,
                    reason="MuJoCo Menagerie (Apollo model) not installed")
def test_apollo_trajectory_uses_the_menagerie_joint_names():
    from objectmodel.robots import APOLLO_ARM

    out = ros2_tasks("kitchen_cabinet", robot="apollo")
    for t in out["tasks"]:
        side = "r" if t["arm"] == "right" else "l"
        assert t["joint_trajectory"]["joint_names"] == ["torso_yaw", "torso_pitch"] + [f"{side}_{n}" for n in APOLLO_ARM]
        assert t["rehearsal"]["success"]
