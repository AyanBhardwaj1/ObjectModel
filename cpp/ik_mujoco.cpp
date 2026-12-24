// The humanoid IK step in C++, calling MuJoCo's C API on the same mjModel/mjData that the Python
// bindings hold. It mirrors humanoid._ik_step and humanoid._avoid_term line for line:
//
//   for each pass: copy the measured state, put the arm at the reference pose q, forward kinematics,
//   err = target - hand; stop if |err| < 1e-4
//   dq = J^T (J J^T + lambda^2 I)^-1 err                        (damped least squares, hand position)
//   s  = posture_gain (q_default - q) + sum over close pairs of J_p^T f   (posture and avoidance)
//   dq += (I - J^+ J) s                                           (secondary task in the nullspace)
//   q  = clip(q + clip(dq, -step_max, step_max), joint limits)
//
// Built only when the MuJoCo headers and library from the Python wheel are found (see CMakeLists.txt).
#include <mujoco/mujoco.h>

#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

using Eigen::MatrixXd;
using Eigen::VectorXd;

namespace {

// J^T f for every (robot geom, object geom) pair closer than margin, as in humanoid._avoid_term
void avoid_term(const mjModel* m, mjData* ik, const int* pairs, int npairs, const int* dofadr, int n,
                double margin, double gain, std::vector<double>& jacp, VectorXd& out) {
  out.setZero(n);
  mjtNum fromto[6];
  for (int k = 0; k < npairs; ++k) {
    const int gr = pairs[2 * k], go = pairs[2 * k + 1];
    const double dist = mj_geomDistance(m, ik, gr, go, margin, fromto);
    if (dist >= margin) continue;
    double v[3] = {fromto[0] - fromto[3], fromto[1] - fromto[4], fromto[2] - fromto[5]};
    const double len = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (len < 1e-9) continue;
    const double s = (dist >= 0 ? 1.0 : -1.0) / len * gain * (margin - dist);  // inside: the points swap sides
    mj_jac(m, ik, jacp.data(), nullptr, fromto, m->geom_bodyid[gr]);
    for (int j = 0; j < n; ++j) {
      const int c = dofadr[j];
      out[j] += jacp[c] * v[0] * s + jacp[m->nv + c] * v[1] * s + jacp[2 * m->nv + c] * v[2] * s;
    }
  }
}

}  // namespace

extern "C" {

int om_mj_version() { return mj_version(); }

// q_ref (n) is updated in place. qposadr/dofadr/jnt index the arm's joints. pairs is (npairs, 2) or null.
// Returns the number of passes run (0..iters), or -1 on bad arguments.
int om_ik_step(const mjModel* m, mjData* ik, const mjData* d, double* q_ref, int n, const int* qposadr,
               const int* dofadr, const int* jnt, int site, const double* target, const double* q_default,
               int iters, double lambda, double posture_gain, double step_max, const int* pairs, int npairs,
               double margin, double gain) {
  if (!m || !ik || !d || !q_ref || n <= 0 || site < 0 || site >= m->nsite) return -1;
  std::vector<double> jac(3 * m->nv), jacp(3 * m->nv);
  MatrixXd J(3, n);
  VectorXd s(n), push(n);
  int pass = 0;
  for (; pass < iters; ++pass) {
    mju_copy(ik->qpos, d->qpos, m->nq);
    for (int j = 0; j < n; ++j) ik->qpos[qposadr[j]] = q_ref[j];
    mj_kinematics(m, ik);
    mj_comPos(m, ik);
    const double* hand = ik->site_xpos + 3 * site;
    Eigen::Vector3d err(target[0] - hand[0], target[1] - hand[1], target[2] - hand[2]);
    if (err.norm() < 1e-4) break;
    mj_jacSite(m, ik, jac.data(), nullptr, site);
    for (int r = 0; r < 3; ++r)
      for (int j = 0; j < n; ++j) J(r, j) = jac[r * m->nv + dofadr[j]];
    const Eigen::Matrix3d JJt = J * J.transpose();
    VectorXd dq = J.transpose() * (JJt + lambda * lambda * Eigen::Matrix3d::Identity()).ldlt().solve(err);
    for (int j = 0; j < n; ++j) s[j] = posture_gain * (q_default[j] - q_ref[j]);
    if (pairs && npairs > 0) {
      avoid_term(m, ik, pairs, npairs, dofadr, n, margin, gain, jacp, push);
      s += push;
    }
    // nullspace projector I - J^+ J, with J^+ from the SVD (as numpy.linalg.pinv)
    Eigen::JacobiSVD<MatrixXd> svd(J, Eigen::ComputeFullV);
    const VectorXd& sv = svd.singularValues();
    const double cutoff = 1e-15 * sv.maxCoeff();
    MatrixXd V = svd.matrixV();
    VectorXd proj = s;
    for (int k = 0; k < sv.size(); ++k)
      if (sv[k] > cutoff) proj -= V.col(k) * V.col(k).dot(s);
    dq += proj;
    for (int j = 0; j < n; ++j) {
      const double step = std::clamp(dq[j], -step_max, step_max);
      const double* rng = m->jnt_range + 2 * jnt[j];
      q_ref[j] = std::clamp(q_ref[j] + step, rng[0], rng[1]);
    }
  }
  return pass;
}

// Mean microseconds per om_ik_step call over `reps` calls (q_ref is restored before each call)
double om_bench_ik_step(const mjModel* m, mjData* ik, const mjData* d, const double* q0, int n, const int* qposadr,
                        const int* dofadr, const int* jnt, int site, const double* target, const double* q_default,
                        int iters, double lambda, double posture_gain, double step_max, const int* pairs, int npairs,
                        double margin, double gain, int reps) {
  std::vector<double> q(n);
  const auto t0 = std::chrono::steady_clock::now();
  for (int r = 0; r < reps; ++r) {
    std::copy(q0, q0 + n, q.begin());
    om_ik_step(m, ik, d, q.data(), n, qposadr, dofadr, jnt, site, target, q_default, iters, lambda, posture_gain,
               step_max, pairs, npairs, margin, gain);
  }
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::micro>(t1 - t0).count() / std::max(reps, 1);
}

}  // extern "C"
