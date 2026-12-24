"""C++ core parity with the NumPy implementations (skipped when the library isn't built)."""
import numpy as np
import pytest

from objectmodel import native

pytestmark = pytest.mark.skipif(not native.available(), reason="build with: cmake -S cpp -B cpp/build && cmake --build cpp/build")


@pytest.fixture(scope="module")
def laptop_motions():
    from objectmodel import synthetic as s
    from objectmodel.joints import relative_motions
    from objectmodel.segmentation import segmentation_from_labels
    ts = s.generate_tracks(s.laptop(), seed=0)
    seg = segmentation_from_labels(ts, ts.labels)
    return relative_motions(seg.poses[0], seg.poses[1]), ts.points[0, ts.labels == 1].mean(axis=0)


def test_kabsch_matches_numpy():
    from objectmodel.geometry import axis_angle_to_matrix, kabsch
    rng = np.random.default_rng(1)
    P = rng.normal(size=(40, 3))
    Q = P @ axis_angle_to_matrix([0.3, -0.2, 0.9], 1.1).T + [0.4, 0.1, -0.2] + rng.normal(0, 1e-3, (40, 3))
    w = rng.random(40)
    ref = kabsch(P, Q, w)
    R, t = native.kabsch(P, Q, w)
    assert np.allclose(R, ref.R, atol=1e-12) and np.allclose(t, ref.t, atol=1e-12)


def test_revolute_fit_matches_numpy(laptop_motions):
    from objectmodel.joints import _fit_revolute
    motions, c = laptop_motions
    u, p, th = _fit_revolute(motions, c)
    u2, p2, th2 = native.fit_revolute(motions, c)
    assert np.allclose(u, u2, atol=1e-10) and np.allclose(p, p2, atol=1e-10) and np.allclose(th, th2, atol=1e-10)


def test_prismatic_fit_matches_numpy():
    from objectmodel import synthetic as s
    from objectmodel.joints import _fit_prismatic, relative_motions
    from objectmodel.segmentation import segmentation_from_labels
    ts = s.generate_tracks(s.drawer_cabinet(), seed=0)
    seg = segmentation_from_labels(ts, ts.labels)
    motions = relative_motions(seg.poses[0], seg.poses[1])
    u, d = _fit_prismatic(motions)
    u2, d2 = native.fit_prismatic(motions)
    assert np.allclose(u, u2, atol=1e-10) and np.allclose(d, d2, atol=1e-10)


def test_dls_step_matches_numpy():
    rng = np.random.default_rng(2)
    J = rng.normal(size=(3, 9))
    e = rng.normal(size=3)
    ref = J.T @ np.linalg.solve(J @ J.T + 0.03 ** 2 * np.eye(3), e)
    assert np.allclose(native.dls_step(J, e, 0.03), ref, atol=1e-12)


def test_bad_arguments_are_rejected():
    with pytest.raises(ValueError):
        native.kabsch(np.zeros((2, 3)), np.zeros((2, 3)))
    with pytest.raises(ValueError):
        native.dls_step(np.zeros((2, 4)), np.zeros(3), 0.1)


def test_wrong_buffer_lengths_are_rejected():
    P = np.random.default_rng(0).normal(size=(10, 3))
    with pytest.raises(ValueError):
        native.kabsch(P, P + 1, w=np.ones(3))
    with pytest.raises(ValueError):
        native.dls_step(np.zeros((3, 4)), np.zeros(2), 0.1)


# ------------------------------------------------------------------ the IK step against MuJoCo (cpp/ik_mujoco.cpp)

needs_ik = pytest.mark.skipif(not native.ik_available(), reason="native IK not built (needs the mujoco package at build time)")


def _arm_scene():
    import mujoco

    from objectmodel import humanoid as h
    from objectmodel.export import to_mjcf
    from objectmodel.robots import get_robot
    from objectmodel.synthetic import CATALOGUE, generate_tracks
    from objectmodel.tasks import ground_truth_model

    obj = CATALOGUE["fridge"]()
    truth = ground_truth_model(obj, generate_tracks(obj, seed=0))
    j = next(x for x in truth.joints if x.type == "revolute")
    robot = get_robot("generic")
    aff = h.affordance(truth, j)
    _, side, _, base, yaw = h._plan_body(truth, j, aff, robot, np.zeros(3))
    m = mujoco.MjModel.from_xml_string(robot.compose(to_mjcf(truth), base, yaw, j.child, side))
    d, ik = mujoco.MjData(m), mujoco.MjData(m)
    names = robot.ik_joints(side)
    arm = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
    arm_q, arm_v = [m.jnt_qposadr[a] for a in arm], [m.jnt_dofadr[a] for a in arm]
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, robot.grip_site(side))
    root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, robot.root_body)
    part = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, j.child)
    pairs = h._clearance_pairs(mujoco, m, root, site, part, robot)
    pose = robot.default_pose(side)
    default = np.array([pose.get(n, 0.0) for n in names])
    return mujoco, h, m, d, ik, arm, arm_q, arm_v, site, pairs, default, aff


@needs_ik
def test_native_ik_step_matches_python_including_avoidance():
    mujoco, h, m, d, ik, arm, arm_q, arm_v, site, pairs, default, aff = _arm_scene()
    rng = np.random.default_rng(1)
    step = native.IKStep(m, arm, arm_q, arm_v, site, pairs, 0.30, h.AVOID_GAIN)  # wide margin: the push is active
    active = 0
    for k in range(20):
        q = np.clip(default + rng.normal(scale=0.4, size=len(arm)), m.jnt_range[arm, 0], m.jnt_range[arm, 1])
        target = aff.handle + rng.normal(scale=0.15, size=3)
        ik.qpos[:] = d.qpos
        ik.qpos[arm_q] = q
        mujoco.mj_kinematics(m, ik)
        mujoco.mj_comPos(m, ik)
        active += bool(h._avoid_term(mujoco, m, ik, pairs, arm_v, margin=0.30).any())
        py = h._ik_step(mujoco, m, ik, d, q, arm, arm_q, arm_v, site, target, default, avoid=pairs, margin=0.30)
        cc = step(ik, d, q, target, default)
        assert np.abs(py - cc).max() < 1e-10, k
    assert active >= 10  # the comparison really exercised the avoidance term


@needs_ik
def test_native_ik_runs_a_whole_task_with_the_same_result():
    from objectmodel.tasks import run_task

    (a,) = run_task("fridge", oracle=False, contacts=True, joints=["right_door"])
    (b,) = run_task("fridge", oracle=False, contacts=True, joints=["right_door"], native_ik=True)
    for f in ("peak_force_n", "opened_fraction", "min_clearance_mm", "max_track_mm", "peak_contact_n"):
        assert getattr(a.result, f) == pytest.approx(getattr(b.result, f), abs=1e-6), f


@needs_ik
def test_native_ik_rejects_bad_shapes():
    mujoco, h, m, d, ik, arm, arm_q, arm_v, site, pairs, default, aff = _arm_scene()
    step = native.IKStep(m, arm, arm_q, arm_v, site)
    with pytest.raises(ValueError):
        step(ik, d, default[:3], aff.handle, default)
    with pytest.raises(ValueError):
        step(ik, d, default, aff.handle[:2], default)
