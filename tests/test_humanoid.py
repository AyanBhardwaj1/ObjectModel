"""Twin-to-Task: humanoid manipulation planned from the measured twin, scored in the truth."""
import os

import numpy as np
import pytest

from objectmodel import synthetic as s
from objectmodel.humanoid import affordance, closed_and_open, handle_path, plan_stance
from objectmodel.media import write_mp4
from objectmodel.robots import get_robot, menagerie_path
from objectmodel.tasks import ground_truth_model, perturb, run_task


@pytest.fixture(scope="module")
def cabinet_truth():
    obj = s.kitchen_cabinet()
    ts = s.generate_tracks(obj, seed=0)
    return ground_truth_model(obj, ts)


def test_drawer_affordance_pulls_out_of_the_front(cabinet_truth):
    j = next(j for j in cabinet_truth.joints if j.child == "drawer")
    aff = affordance(cabinet_truth, j)
    assert aff.kind == "pull"
    assert np.allclose(aff.normal, [0, -1, 0], atol=1e-6)  # the drawer comes out of the -y face
    assert aff.handle[1] < -0.27  # handle sits on the drawer's front, outside the carcass


def test_door_closed_state_is_flush_and_path_swings_outward(cabinet_truth):
    j = next(j for j in cabinet_truth.joints if j.child == "door")
    qc, qo = closed_and_open(cabinet_truth, j)
    assert qc == pytest.approx(0.0, abs=1e-6)
    aff = affordance(cabinet_truth, j)
    end = handle_path(cabinet_truth, j, aff, qo)
    assert end[1] < aff.handle[1] - 0.1  # the handle comes toward the robot, never into the carcass


def test_stance_keeps_the_path_out_of_the_torso(cabinet_truth):
    j = next(j for j in cabinet_truth.joints if j.child == "door")
    aff = affordance(cabinet_truth, j)
    path = np.array([handle_path(cabinet_truth, j, aff, aff.q_closed + f * (aff.q_open - aff.q_closed)) for f in np.linspace(0, 1, 9)])
    side, shoulder = plan_stance(aff, path, get_robot("generic"))
    assert side in ("r", "l")
    assert np.min(np.linalg.norm((path - shoulder)[:, :2], axis=1)) >= 0.22


def test_measured_twin_opens_the_drawer_like_the_oracle():
    (case,) = run_task("kitchen_cabinet", joints=["drawer"])
    assert case.success
    assert case.result.opened_fraction > 0.9
    assert case.excess_peak_n < 5.0  # the twin costs no extra force over the true joint


def test_wrong_axis_makes_the_robot_fight_the_joint():
    (good,) = run_task("kitchen_cabinet", joints=["drawer"])
    (off5,) = run_task("kitchen_cabinet", joints=["drawer"], perturb_deg=5.0)
    (off10,) = run_task("kitchen_cabinet", joints=["drawer"], perturb_deg=10.0)
    assert good.success and abs(good.excess_peak_n) < 3.0
    assert off5.excess_peak_n > 10.0  # the arm pulls against the slide
    assert not off10.success  # 10° off: the planned handle point is no longer on the drawer front


def test_perturb_rotates_the_axis_by_the_requested_angle(cabinet_truth):
    from objectmodel.geometry import angle_between_axes
    j = cabinet_truth.joints[0]
    assert angle_between_axes(perturb(j, 7.0).axis, j.axis) == pytest.approx(7.0, abs=1e-6)


def test_unknown_robot_is_a_clear_error():
    with pytest.raises(ValueError, match="unknown robot"):
        get_robot("bender")


@pytest.mark.skipif(menagerie_path() is None, reason="MuJoCo Menagerie (Apollo model) not installed")
def test_apollo_opens_a_drawer():
    (case,) = run_task("kitchen_cabinet", joints=["drawer"], robot="apollo")
    assert case.success


def test_write_mp4(tmp_path):
    frames = [np.full((64, 96, 3), i * 20, np.uint8) for i in range(10)]
    out = tmp_path / "clip.mp4"
    write_mp4(frames, str(out), fps=10)
    assert out.stat().st_size > 0
    with pytest.raises(ValueError):
        write_mp4([], str(out))


def test_cli_task_runs(capsys):
    from objectmodel.cli import main
    assert main(["task", "drawer_cabinet"]) == 0
    assert "OK" in capsys.readouterr().out


def test_demonstration_log_is_complete(tmp_path):
    (case,) = run_task("drawer_cabinet", log=True, oracle=False)
    path = tmp_path / "demo.npz"
    case.result.save_demo(str(path), object="drawer_cabinet")
    with np.load(path, allow_pickle=False) as z:
        n = len(z["t"])
        assert n > 500  # 100 Hz over ~7 s
        assert z["q_ref"].shape == (n, 7) and z["hand"].shape == (n, 3) and z["object_q"].shape == (n,)
        assert z["grasp_force"].max() > 0 and z["phase"].max() == 3
        assert abs(z["object_q"][-1] - z["object_q"][0]) > 0.1  # the drawer really moved


def test_a_mislocated_handle_misses_the_grasp_and_fails():
    """The grasp only closes on the real part: a twin that puts the handle off the part cannot pass."""
    (good,) = run_task("drawer_cabinet", oracle=False)
    (near,) = run_task("drawer_cabinet", oracle=False, handle_shift=0.15)  # still on the 0.38 m drawer front
    (bad,) = run_task("drawer_cabinet", oracle=False, handle_shift=0.25)
    assert good.result.grasped and good.success and near.result.grasped
    assert not bad.result.grasped and not bad.result.success
    assert bad.result.grasp_gap_mm > 30


def test_infeasible_tasks_are_not_counted_as_success():
    from objectmodel.task_bench import summary_table, sweep
    rows = sweep(objects=("kitchen_cabinet",), errors=(0.0,))
    assert all(not r.success for r in rows if not r.feasible)
    assert "feasible tasks" in summary_table(rows)


def test_exported_plan_follows_the_twin_joint():
    import json

    from objectmodel.tasks import plan_tasks
    out = json.loads(json.dumps(plan_tasks("kitchen_cabinet")))  # must be plain JSON
    tasks = {t["part"]: t for t in out["tasks"]}
    assert set(tasks) == {"door", "drawer"}
    for t in tasks.values():
        assert t["schema"] == "objectmodel.task_plan/1"
        assert t["path"][0]["handle"] == pytest.approx(t["handle"], abs=1e-4)
        assert t["path"][0]["q"] == pytest.approx(t["joint"]["q_closed"]) and t["path"][-1]["q"] == pytest.approx(t["joint"]["q_open"])
        g = t["geometry"]
        assert {"parent", "part_closed", "part_open"} <= set(g) and len(g["parent"]["axes"]) == 3
    door = tasks["door"]
    axis, origin = np.array(door["joint"]["axis"]), np.array(door["joint"]["origin"])
    pts = np.array([w["handle"] for w in door["path"]])
    radial = np.linalg.norm(np.cross(pts - origin, axis), axis=1)
    assert np.ptp(radial) < 1e-3  # the handle stays on a circle about the hinge
    drawer = tasks["drawer"]
    d = np.array(drawer["path"][-1]["handle"]) - np.array(drawer["path"][0]["handle"])
    assert np.dot(d / np.linalg.norm(d), drawer["approach_normal"]) > 0.99  # pulled straight out of the face


def test_cli_plan_writes_json(tmp_path):
    import json

    from objectmodel.cli import main
    out = tmp_path / "plan.json"
    assert main(["plan", "drawer_cabinet", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["tasks"]


def test_clearance_is_measured_and_excludes_the_hand():
    (case,) = run_task("drawer_cabinet", oracle=False)
    r = case.result
    assert np.isfinite(r.min_clearance_mm) and r.clearance_body
    assert r.min_clearance_mm > 0  # a straight pull: nothing but the hand comes near the cabinet
    assert r.summary()["min_clearance_mm"] == pytest.approx(r.min_clearance_mm, abs=1e-3)


@pytest.mark.skipif(menagerie_path() is None, reason="MuJoCo Menagerie (Apollo model) not installed")
def test_apollo_idle_arm_stays_clear_of_the_object():
    (case,) = run_task("kitchen_cabinet", joints=["drawer"], robot="apollo", oracle=False)
    # the drawer is pulled with the right arm; held forward, the idle left arm swung 13 cm into the cabinet
    assert not case.result.clearance_body.startswith("l_")


def test_exported_plan_stands_where_the_robot_stands():
    from objectmodel.humanoid import task_plan
    from objectmodel.tasks import plan_tasks
    a = plan_tasks("kitchen_cabinet", waypoints=21)
    b = plan_tasks("kitchen_cabinet", waypoints=9)
    for ta, tb in zip(a["tasks"], b["tasks"]):
        assert ta["stance"] == tb["stance"]  # the stance does not depend on how many waypoints are exported
    with pytest.raises(ValueError):
        task_plan(*_door(), waypoints=1)


def _door():
    obj = s.kitchen_cabinet()
    truth = ground_truth_model(obj, s.generate_tracks(obj, seed=0))
    return truth, next(j for j in truth.joints if j.child == "door")


def _door_run(**kw):
    from objectmodel.export import to_mjcf
    from objectmodel.humanoid import execute
    from objectmodel.tasks import work_height_lift

    truth, j = _door()
    robot = kw.pop("robot", None) or get_robot("generic")
    return execute(to_mjcf(truth), j.child, j.name, closed_and_open(truth, j), truth, j, robot=robot,
                   lift=work_height_lift(truth, j, robot), log=True, **kw)


def test_the_arm_starts_outside_the_object():
    """Standing at a door, the default pose had the forearm 6 cm inside the cabinet before the task began."""
    ready, old = _door_run(), _door_run(ready_start=False)
    first = lambda r: next(c for c in r.log["clearance"] if c < 5.0)  # the first 20 Hz sample
    assert first(old) < -0.03  # the old start overlapped the cabinet
    assert first(ready) > 0.05  # the ready pose waits in front of it
    reach = np.array(ready.log["phase"]) <= 1
    assert np.min(np.array(ready.log["clearance"])[reach]) > 0.05  # and the reach stays clear
    assert ready.success and ready.min_clearance_mm > old.min_clearance_mm + 20
    assert ready.peak_force_n <= old.peak_force_n + 5  # no extra effort for the cleaner start


def test_log_records_clearance_every_control_step():
    r = _door_run()
    assert len(r.log["clearance"]) == len(r.log["t"])
    assert min(r.log["clearance"]) == pytest.approx(r.min_clearance_mm / 1000, abs=1e-9)


@pytest.mark.skipif(menagerie_path() is None, reason="MuJoCo Menagerie (Apollo model) not installed")
def test_apollo_door_keeps_the_whole_arm_clear():
    """With the ready start, Apollo opens the cabinet door without any robot geom (forearm included) touching it."""
    r = _door_run(robot=get_robot("apollo"))
    assert r.success and r.min_clearance_mm > 0


def _contact_pairs(**kw):
    """(robot body, other body) names of every contact the robot makes during a cabinet-door run."""
    import mujoco

    seen = set()
    real = mujoco.mj_step

    def step(m, d, *a):
        real(m, d, *a)
        for i in range(d.ncon):
            b1, b2 = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) for g in (d.contact[i].geom1, d.contact[i].geom2))
            seen.add((b1, b2))

    mujoco.mj_step = step
    try:
        r = _door_run(**kw)
    finally:
        mujoco.mj_step = real
    return r, seen


def test_the_generic_robot_does_not_collide_with_itself():
    """Its base is welded to the world, so MuJoCo did not filter shoulder-torso contacts: the shoulders sat
    inside the torso and pushed on it through every task."""
    r, seen = _contact_pairs()
    robot = {"humanoid"} | {f"{s}_{p}" for s in "lr" for p in ("shoulder", "forearm", "hand")}
    assert not [p for p in seen if p[0] in robot and p[1] in robot]
    assert r.success and r.peak_force_n < 20  # without the self-contact the arm follows the door easily


def test_contacts_make_the_object_solid_to_the_robot():
    import mujoco
    from objectmodel.export import to_mjcf
    from objectmodel.humanoid import _set_contacts

    truth, j = _door()
    robot = get_robot("generic")
    m = mujoco.MjModel.from_xml_string(robot.compose(to_mjcf(truth), np.array([0.0, -1.0, 0.5]), 0.0, j.child, "l"))
    root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, robot.root_body)
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, robot.grip_site("l"))
    part = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, j.child)
    robot_geoms, object_geoms = _set_contacts(mujoco, m, root, site, part, robot, True)
    meets = lambda a, b: bool(m.geom_contype[a] & m.geom_conaffinity[b] or m.geom_contype[b] & m.geom_conaffinity[a])
    hand = {g for g in robot_geoms if m.geom_bodyid[g] == m.site_bodyid[site]}
    body = robot_geoms - hand
    assert hand and body and object_geoms
    assert all(meets(r, o) for r in body for o in object_geoms)  # forearm, torso ... hit the object
    assert not any(meets(h, o) for h in hand for o in object_geoms)  # the holding hand passes through
    assert not any(meets(a, b) for a in robot_geoms for b in robot_geoms)  # no self-collision
    assert not any(meets(a, b) for a in object_geoms for b in object_geoms)  # the object's parts do not jam
    for g in list(body)[:1] + list(object_geoms)[:1]:  # body-level filter bits follow the geoms
        assert m.body_contype[m.geom_bodyid[g]] & m.geom_contype[g] == m.geom_contype[g]


def test_contact_force_is_reported_when_the_arm_pushes_the_object():
    (free,) = run_task("drawer_cabinet", oracle=False, contacts=True)
    assert free.result.contacts and free.result.success and free.result.peak_contact_n == 0.0
    # without the avoidance term in the IK, the forearm overlaps the lid by a few mm and pushes on it
    (lid,) = run_task("laptop", oracle=False, contacts=True, avoid=False)
    assert lid.result.peak_contact_n > 20 and lid.result.contact_body.endswith("forearm")


def test_avoidance_keeps_the_forearm_off_the_laptop_lid():
    (lid,) = run_task("laptop", oracle=False, contacts=True)
    assert lid.result.success and lid.result.peak_contact_n == 0.0 and lid.result.min_clearance_mm > 0


def test_generic_arm_opens_both_fridge_doors_with_contacts_on():
    # these two were infeasible with contacts on: the working forearm pushed the swinging door (~900 N)
    cases = run_task("fridge", contacts=True)
    assert len(cases) == 2
    for c in cases:
        assert c.oracle.success and c.result.success, c.joint
        assert c.oracle.peak_contact_n == 0.0 and c.result.peak_contact_n == 0.0
        assert c.result.min_clearance_mm > 0


def test_avoid_term_pushes_the_arm_away_from_a_close_geom():
    import mujoco
    from objectmodel.export import to_mjcf
    from objectmodel.humanoid import AVOID_MARGIN, _avoid_term

    truth, j = _door()
    robot = get_robot("generic")
    m = mujoco.MjModel.from_xml_string(robot.compose(to_mjcf(truth), np.array([0.0, -1.0, 0.5]), 0.0, j.child, "l"))
    d = mujoco.MjData(m)
    names = robot.ik_joints("l")
    arm_v = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in names]
    fore = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "l_forearm")
    gr = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == fore and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE)
    part = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, j.child)
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)  # the point Jacobian needs it, as in _ik_step
    far = [g for g in range(m.ngeom) if m.geom_bodyid[g] == part]
    assert far
    assert not _avoid_term(mujoco, m, d, [(gr, g) for g in far], arm_v, margin=1e-3).any()  # nothing in range
    # a part just inside the margin: a small step along the push moves the forearm away from it
    spec_d = mujoco.mj_geomDistance
    fromto = np.zeros(6)
    pairs = [(gr, g) for g in far]
    dist0 = min(spec_d(m, d, a, b, 10.0, fromto) for a, b in pairs)
    push = _avoid_term(mujoco, m, d, pairs, arm_v, margin=dist0 + 0.02)
    assert np.linalg.norm(push) > 0
    qadr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in names]
    d.qpos[qadr] += 0.02 * push / np.linalg.norm(push)
    mujoco.mj_kinematics(m, d)
    assert min(spec_d(m, d, a, b, 10.0, fromto) for a, b in pairs) > dist0
    assert AVOID_MARGIN > 0


@pytest.mark.skipif(menagerie_path() is None, reason="MuJoCo Menagerie (Apollo model) not installed")
def test_apollo_opens_with_contacts_on_and_touches_nothing():
    r = _door_run(robot=get_robot("apollo"), contacts=True)
    assert r.success and r.peak_contact_n == 0.0
