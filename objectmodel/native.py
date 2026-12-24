"""Optional C++ core (cpp/twin_core.cpp) loaded with ctypes.

    cmake -S cpp -B cpp/build && cmake --build cpp/build
    python -m objectmodel.native          # parity check and timing against the NumPy versions

The Python package never requires it; these functions mirror geometry.kabsch,
joints._fit_revolute / _fit_prismatic and the DLS step in humanoid._ik_step.
"""
from __future__ import annotations

import ctypes
import os
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_CANDIDATES = [
    os.environ.get("OBJECTMODEL_NATIVE", ""),
    os.path.join(_HERE, "..", "cpp", "build", "libobjectmodel_core.so"),
    os.path.join(_HERE, "..", "cpp", "build", "libobjectmodel_core.dylib"),
]
_P = ctypes.POINTER(ctypes.c_double)
_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    for path in _CANDIDATES:
        if path and os.path.exists(path):
            lib = ctypes.CDLL(os.path.abspath(path))
            lib.om_kabsch.argtypes = [_P, _P, _P, ctypes.c_int, _P, _P]
            lib.om_fit_revolute.argtypes = [_P, ctypes.c_int, _P, _P, _P, _P]
            lib.om_fit_prismatic.argtypes = [_P, ctypes.c_int, _P, _P]
            lib.om_dls_step.argtypes = [_P, ctypes.c_int, _P, ctypes.c_double, _P]
            for f in (lib.om_kabsch, lib.om_fit_revolute, lib.om_fit_prismatic, lib.om_dls_step):
                f.restype = ctypes.c_int
            lib.om_bench_dls.argtypes = [_P, ctypes.c_int, _P, ctypes.c_double, ctypes.c_int]
            lib.om_bench_dls.restype = ctypes.c_double
            _lib = lib
            return lib
    return None


def available() -> bool:
    return _load() is not None


def _ptr(a: np.ndarray):
    return a.ctypes.data_as(_P)


def _need():
    lib = _load()
    if lib is None:
        raise RuntimeError("native core not built: cmake -S cpp -B cpp/build && cmake --build cpp/build")
    return lib


def _check(code: int) -> None:
    if code != 0:
        raise ValueError(f"native core rejected the arguments (code {code})")


def _pack(motions) -> np.ndarray:
    """List of Pose -> contiguous (T, 12) array [R row-major, t]."""
    return np.ascontiguousarray(np.array([np.concatenate([m.R.ravel(), m.t]) for m in motions], float))


def kabsch(P: np.ndarray, Q: np.ndarray, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    lib = _need()
    P = np.ascontiguousarray(P, float)
    Q = np.ascontiguousarray(Q, float)
    if P.shape != Q.shape or P.ndim != 2 or P.shape[1] != 3:
        raise ValueError("kabsch expects matching (N,3) arrays")
    if w is not None and np.shape(w) != (len(P),):
        raise ValueError("w must have one weight per point")
    wp = None if w is None else _ptr(np.ascontiguousarray(w, float))
    R, t = np.zeros(9), np.zeros(3)
    _check(lib.om_kabsch(_ptr(P), _ptr(Q), wp, len(P), _ptr(R), _ptr(t)))
    return R.reshape(3, 3), t


def fit_revolute(motions, centroid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lib = _need()
    m = _pack(motions)
    axis, pivot, theta = np.zeros(3), np.zeros(3), np.zeros(len(m))
    c = np.ascontiguousarray(centroid, float)
    if c.shape != (3,):
        raise ValueError("centroid must be a 3-vector")
    _check(lib.om_fit_revolute(_ptr(m), len(m), _ptr(c), _ptr(axis), _ptr(pivot), _ptr(theta)))
    return axis, pivot, theta


def fit_prismatic(motions) -> tuple[np.ndarray, np.ndarray]:
    lib = _need()
    m = _pack(motions)
    axis, d = np.zeros(3), np.zeros(len(m))
    _check(lib.om_fit_prismatic(_ptr(m), len(m), _ptr(axis), _ptr(d)))
    return axis, d


def dls_step(J: np.ndarray, err: np.ndarray, lam: float) -> np.ndarray:
    lib = _need()
    J = np.ascontiguousarray(J, float)
    if J.ndim != 2 or J.shape[0] != 3:
        raise ValueError("J must be 3 x n")
    if np.shape(err) != (3,):
        raise ValueError("err must be a 3-vector")
    dq = np.zeros(J.shape[1])
    _check(lib.om_dls_step(_ptr(J), J.shape[1], _ptr(np.ascontiguousarray(err, float)), float(lam), _ptr(dq)))
    return dq


# --------------------------------------------------------------------------- IK against MuJoCo (cpp/ik_mujoco.cpp)

_MJ_CANDIDATES = [
    os.environ.get("OBJECTMODEL_NATIVE_MJ", ""),
    os.path.join(_HERE, "..", "cpp", "build", "libobjectmodel_mj.so"),
    os.path.join(_HERE, "..", "cpp", "build", "libobjectmodel_mj.dylib"),
]
_I = ctypes.POINTER(ctypes.c_int)
_mj = None
_IK_ARGS = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, _P, ctypes.c_int, _I, _I, _I, ctypes.c_int, _P, _P,
            ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, _I, ctypes.c_int, ctypes.c_double,
            ctypes.c_double]


def _load_mj():
    """The MuJoCo-linked IK library, only if it was built against the libmujoco this process uses."""
    global _mj
    if _mj is not None:
        return _mj or None
    _mj = False
    import mujoco

    for path in _MJ_CANDIDATES:
        if path and os.path.exists(path):
            lib = ctypes.CDLL(os.path.abspath(path))
            lib.om_mj_version.restype = ctypes.c_int
            if lib.om_mj_version() != mujoco.mj_version():
                return None  # built against another MuJoCo: its structs may not match
            lib.om_ik_step.argtypes = _IK_ARGS
            lib.om_ik_step.restype = ctypes.c_int
            lib.om_bench_ik_step.argtypes = _IK_ARGS + [ctypes.c_int]
            lib.om_bench_ik_step.restype = ctypes.c_double
            _mj = lib
            return lib
    return None


def ik_available() -> bool:
    return _load_mj() is not None


class IKStep:
    """humanoid._ik_step in C++, for one arm of one model: build it once, call it every control step.

    The index arrays are converted once here, so a call costs one ctypes crossing."""

    def __init__(self, m, arm, arm_q, arm_v, site: int, avoid=None, margin: float = 0.0, gain: float = 0.0,
                 lam: float = 0.03, posture_gain: float = 0.05, step_max: float = 0.08):
        self.lib = _load_mj()
        if self.lib is None:
            raise RuntimeError("native IK not built: cmake -S cpp -B cpp/build && cmake --build cpp/build "
                               "(needs the mujoco Python package)")
        ints = lambda v: np.ascontiguousarray(np.asarray(v, dtype=np.int32).ravel())
        self.m = m
        self.n = len(arm)
        self.jnt, self.qadr, self.dof = ints(arm), ints(arm_q), ints(arm_v)
        self.pairs = ints(avoid) if avoid else None
        self.npairs = len(avoid) if avoid else 0
        self.site, self.margin, self.gain = int(site), float(margin), float(gain)
        self.lam, self.posture_gain, self.step_max = float(lam), float(posture_gain), float(step_max)

    def _args(self, ik, d, q, target, default, iters):
        ip = lambda a: a.ctypes.data_as(_I)
        return (self.m._address, ik._address, d._address, _ptr(q), self.n, ip(self.qadr), ip(self.dof), ip(self.jnt),
                self.site, _ptr(target), _ptr(default), int(iters), self.lam, self.posture_gain, self.step_max,
                ip(self.pairs) if self.pairs is not None else None, self.npairs, self.margin, self.gain)

    def __call__(self, ik, d, q_ref, target, default, iters: int = 3) -> np.ndarray:
        q = np.array(q_ref, dtype=float)  # a copy, as the Python version returns a new array
        t = np.ascontiguousarray(target, dtype=float)
        dflt = np.ascontiguousarray(default, dtype=float)
        if q.shape != (self.n,) or t.shape != (3,) or dflt.shape != (self.n,):
            raise ValueError("q_ref and default need one value per arm joint, target 3")
        if self.lib.om_ik_step(*self._args(ik, d, q, t, dflt, iters)) < 0:
            raise ValueError("native IK rejected the arguments")
        return q

    def bench(self, ik, d, q_ref, target, default, iters: int = 3, reps: int = 2000) -> float:
        """Mean µs per IK step timed inside C++ (no Python in the loop)."""
        q = np.ascontiguousarray(q_ref, dtype=float)
        return self.lib.om_bench_ik_step(*self._args(ik, d, q, np.ascontiguousarray(target, float),
                                                     np.ascontiguousarray(default, float), iters), int(reps))


def _bench_ik() -> None:
    """The humanoid IK step: Python/NumPy against C++, on a real task state (the generic arm on a door)."""
    import mujoco

    from . import humanoid as h
    from .export import to_mjcf
    from .robots import get_robot
    from .synthetic import CATALOGUE, generate_tracks
    from .tasks import ground_truth_model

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
    pose = robot.default_pose(side)
    default = np.array([pose.get(n, 0.0) for n in names])
    d.qpos[arm_q] = default
    mujoco.mj_forward(m, d)
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, robot.grip_site(side))
    root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, robot.root_body)
    part = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, j.child)
    chain, b = set(), m.site_bodyid[site]
    while b > 0:
        chain.add(b)
        b = m.body_parentid[b]
    pairs = [(gr, go) for gr, go in h._clearance_pairs(mujoco, m, root, site, part, robot) if m.geom_bodyid[gr] in chain]
    target = aff.handle + aff.normal * 0.12
    q0 = default.copy()
    for avoid in (None, pairs):
        label = f"with avoidance ({len(pairs)} geom pairs)" if avoid else "posture only"
        py = lambda: h._ik_step(mujoco, m, ik, d, q0, arm, arm_q, arm_v, site, target, default, avoid=avoid, margin=h.AVOID_MARGIN)
        step = IKStep(m, arm, arm_q, arm_v, site, avoid, h.AVOID_MARGIN, h.AVOID_GAIN)
        diff = float(np.abs(py() - step(ik, d, q0, target, default)).max())
        t0 = time.perf_counter()
        for _ in range(200):
            py()
        t_py = (time.perf_counter() - t0) / 200 * 1e6
        t_cc = step.bench(ik, d, q0, target, default, reps=5000)
        print(f"IK step, 3 passes, {label}: max joint diff {diff:.1e} rad   Python {t_py:7.1f} µs   "
              f"C++ {t_cc:6.1f} µs   x{t_py / t_cc:.0f}")


def _bench() -> None:
    from . import synthetic as s
    from .joints import _fit_revolute, relative_motions
    from .segmentation import segmentation_from_labels

    obj = s.laptop()
    ts = s.generate_tracks(obj, n_frames=240, seed=0)
    seg = segmentation_from_labels(ts, ts.labels)
    motions = relative_motions(seg.poses[0], seg.poses[1])
    c = ts.points[0, ts.labels == 1].mean(axis=0)

    def timeit(fn, n):
        fn()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        return (time.perf_counter() - t0) / n * 1e6

    u_py, p_py, th_py = _fit_revolute(motions, c)
    u_cc, p_cc, th_cc = fit_revolute(motions, c)
    print(f"revolute fit, 240 frames: axis diff {np.abs(u_py - u_cc).max():.2e}, pivot diff {np.abs(p_py - p_cc).max():.2e}, "
          f"angle diff {np.abs(th_py - th_cc).max():.2e}")
    packed = _pack(motions)
    lib = _need()
    a, p, th = np.zeros(3), np.zeros(3), np.zeros(len(packed))
    cc = np.ascontiguousarray(c)
    t_py = timeit(lambda: _fit_revolute(motions, c), 50)
    t_cc = timeit(lambda: lib.om_fit_revolute(_ptr(packed), len(packed), _ptr(cc), _ptr(a), _ptr(p), _ptr(th)), 500)
    print(f"  NumPy {t_py:9.1f} µs   C++ {t_cc:9.1f} µs   x{t_py / t_cc:.0f}")
    J = np.random.default_rng(0).normal(size=(3, 9))
    e = np.array([0.01, -0.02, 0.005])
    dq = np.zeros(9)
    t_np = timeit(lambda: J.T @ np.linalg.solve(J @ J.T + 0.03 ** 2 * np.eye(3), e), 2000)
    t_c = timeit(lambda: lib.om_dls_step(_ptr(J), 9, _ptr(e), 0.03, _ptr(dq)), 20000)
    inner = lib.om_bench_dls(_ptr(J), 9, _ptr(e), 0.03, 200000) / 1000.0
    print(f"DLS IK step (3x9): NumPy {t_np:.2f} µs   C++ via ctypes {t_c:.2f} µs (call overhead)   "
          f"C++ in-loop {inner:.3f} µs   (a 1 kHz control loop has 1000 µs)")


if __name__ == "__main__":
    if not available():
        raise SystemExit("native core not built: cmake -S cpp -B cpp/build && cmake --build cpp/build")
    _bench()
    if ik_available():
        _bench_ik()
    else:
        print("native IK (cpp/ik_mujoco.cpp) not built: it needs the mujoco Python package at build time")
