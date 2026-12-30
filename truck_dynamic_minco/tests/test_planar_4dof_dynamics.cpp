#include <Eigen/Eigenvalues>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "truck_dynamic_minco/common/math_utils.hpp"
#include "truck_dynamic_minco/common/parameter_loader.hpp"
#include "truck_dynamic_minco/vehicle_model/planar_4dof_dynamics.hpp"

using namespace truck_dynamic_minco;

namespace {

VehicleParameters loadRefParams() {
  const std::string path = std::string(TRUCK_DYNAMIC_MINCO_SOURCE_DIR) +
                           "/config/provisional_heavy_truck_ref.yaml";
  const auto res = loadVehicleParametersFromFile(path);
  REQUIRE(res.ok());
  return *res.value;
}

double cross2D(const Eigen::Vector2d& r, const Eigen::Vector2d& f) noexcept {
  return r.x() * f.y() - r.y() * f.x();
}

}  // namespace

TEST_CASE("Mass matrix M(q) is symmetric and strictly positive definite across random q",
          "[wp0.3][dynamics][mass_matrix]") {
  const VehicleParameters params = loadRefParams();
  const Planar4DofDynamics dyn(params);

  std::mt19937 rng(20261230);
  std::uniform_real_distribution<double> pos_dist(-500.0, 500.0);
  std::uniform_real_distribution<double> yaw_dist(-4.0 * kPi, 4.0 * kPi);

  for (int i = 0; i < 200; ++i) {
    GeneralizedCoordinates q(pos_dist(rng), pos_dist(rng), yaw_dist(rng),
                             yaw_dist(rng));
    const Eigen::Matrix4d M = dyn.massMatrix(q);

    // Exact symmetry
    REQUIRE((M - M.transpose()).lpNorm<Eigen::Infinity>() < 1e-14);

    // Strict positive definiteness (all eigenvalues > 0)
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d> eig(M);
    REQUIRE(eig.info() == Eigen::Success);
    REQUIRE(eig.eigenvalues().minCoeff() > 0.0);

    // Independent verification via explicit Jacobian kinetic-energy formula:
    // M(q) = m1*J1^T J1 + I1*e3*e3^T + m2*J2^T J2 + I2*e4*e4^T
    Eigen::Matrix<double, 2, 4> J1 = Eigen::Matrix<double, 2, 4>::Zero();
    J1(0, 0) = 1.0;
    J1(1, 1) = 1.0;
    const Jacobian2x4 J2 = dyn.hitch().trailerCgJacobian(q);
    Eigen::Matrix4d M_jac = params.mass_properties.tractor_mass_kg * (J1.transpose() * J1) +
                            params.mass_properties.trailer_mass_kg * (J2.transpose() * J2);
    M_jac(2, 2) += params.mass_properties.tractor_yaw_inertia_kgm2;
    M_jac(3, 3) += params.mass_properties.trailer_yaw_inertia_kgm2;
    REQUIRE((M - M_jac).lpNorm<Eigen::Infinity>() < 1e-9);
  }
}

TEST_CASE("Forward and inverse dynamics round-trip to machine precision",
          "[wp0.3][dynamics]") {
  const VehicleParameters params = loadRefParams();
  const Planar4DofDynamics dyn(params);

  std::mt19937 rng(77);
  std::uniform_real_distribution<double> val_dist(-5.0, 5.0);
  std::uniform_real_distribution<double> force_dist(-5e4, 5e4);

  for (int i = 0; i < 100; ++i) {
    GeneralizedCoordinates q(val_dist(rng), val_dist(rng), val_dist(rng),
                             val_dist(rng));
    GeneralizedVelocity qdot(val_dist(rng) * 5.0, val_dist(rng), val_dist(rng) * 0.3,
                             val_dist(rng) * 0.3);
    Eigen::Vector4d Q(force_dist(rng), force_dist(rng), force_dist(rng) * 2.0,
                      force_dist(rng) * 2.0);

    const auto fwd = dyn.forwardDynamics(q, qdot, Q);
    REQUIRE(fwd.ok());
    const Eigen::Vector4d Q_inv = dyn.inverseDynamics(q, qdot, *fwd.value);
    const double rel_err = (Q_inv - Q).norm() / std::max(1.0, Q.norm());
    REQUIRE(rel_err < 1e-13);
  }
}

TEST_CASE("Lagrangian 4-DOF solution satisfies all 6 Newton-Euler rigid-body balance equations",
          "[wp0.3][dynamics][newton_euler]") {
  const VehicleParameters params = loadRefParams();
  const Planar4DofDynamics dyn(params);
  const auto& g = params.geometry;
  const auto& m = params.mass_properties;

  std::mt19937 rng(12345);
  std::uniform_real_distribution<double> yaw_dist(-kPi, kPi);
  std::uniform_real_distribution<double> vel_dist(-22.0, 22.0);
  std::uniform_real_distribution<double> rate_dist(-0.6, 0.6);
  std::uniform_real_distribution<double> f_dist(-40000.0, 40000.0);
  std::uniform_real_distribution<double> tau_dist(-15000.0, 15000.0);

  for (int i = 0; i < 100; ++i) {
    const GeneralizedCoordinates q(10.0, -5.0, yaw_dist(rng), yaw_dist(rng));
    const GeneralizedVelocity qdot(vel_dist(rng), vel_dist(rng) * 0.2,
                                   rate_dist(rng), rate_dist(rng));

    const std::vector<ExternalPointForce> ext_forces = {
        {RigidBodyId::kTractor,
         Eigen::Vector2d(g.tractor_front_axle.x_in_body_m, 0.15),
         Eigen::Vector2d(f_dist(rng), f_dist(rng))},
        {RigidBodyId::kTractor,
         Eigen::Vector2d(g.tractor_drive_axle_group.x_in_body_m, -0.2),
         Eigen::Vector2d(f_dist(rng), f_dist(rng))},
        {RigidBodyId::kTrailer,
         Eigen::Vector2d(g.trailer_axle_group.x_in_body_m, 0.1),
         Eigen::Vector2d(f_dist(rng), f_dist(rng))},
        {RigidBodyId::kTrailer, Eigen::Vector2d(1.2, -0.5),
         Eigen::Vector2d(f_dist(rng) * 0.3, f_dist(rng) * 0.3)},
    };
    const double tau1_ext = tau_dist(rng);
    const double tau2_ext = tau_dist(rng);

    const auto eval_res =
        dyn.evaluateForwardDynamics(q, qdot, ext_forces, tau1_ext, tau2_ext);
    REQUIRE(eval_res.ok());
    const DynamicsEvaluation& ev = *eval_res.value;

    const double psi1 = q(kIdxTractorYaw);
    const double psi2 = q(kIdxTrailerYaw);
    const Eigen::Matrix2d R1 = rotationMatrix2D(psi1);
    const Eigen::Matrix2d R2 = rotationMatrix2D(psi2);

    Eigen::Vector2d sum_f1 = Eigen::Vector2d::Zero();
    Eigen::Vector2d sum_f2 = Eigen::Vector2d::Zero();
    double sum_m1 = tau1_ext;
    double sum_m2 = tau2_ext;
    for (const auto& f : ext_forces) {
      if (f.body == RigidBodyId::kTractor) {
        sum_f1 += f.force_world_n;
        sum_m1 += cross2D(R1 * f.point_in_body_m, f.force_world_n);
      } else {
        sum_f2 += f.force_world_n;
        sum_m2 += cross2D(R2 * f.point_in_body_m, f.force_world_n);
      }
    }

    const Eigen::Vector2d F_H = ev.hitch_force_on_trailer_world_n;

    // 1-2. Tractor translational Newton-Euler: m1 * a1 = sum_f1 - F_H
    const Eigen::Vector2d tractor_trans_res =
        m.tractor_mass_kg * ev.tractor_cg_accel_world_mps2 - (sum_f1 - F_H);
    REQUIRE(tractor_trans_res.norm() < 1e-8);

    // 3. Tractor rotational Newton-Euler:
    // I1 * psi1_dd = sum_m1 + (-l_h * e1) x (-F_H)
    const Eigen::Vector2d r_hitch_on_tractor_world =
        -g.tractor_cg_to_hitch_m * headingUnitVector(psi1);
    const double tractor_yaw_res =
        m.tractor_yaw_inertia_kgm2 * ev.qddot(kIdxTractorYaw) -
        (sum_m1 + cross2D(r_hitch_on_tractor_world, -F_H));
    REQUIRE(std::abs(tractor_yaw_res) < 1e-7);

    // 4-5. Trailer translational Newton-Euler: m2 * a2 = sum_f2 + F_H
    const Eigen::Vector2d trailer_trans_res =
        m.trailer_mass_kg * ev.trailer_cg_accel_world_mps2 - (sum_f2 + F_H);
    REQUIRE(trailer_trans_res.norm() < 1e-8);

    // 6. Trailer rotational Newton-Euler:
    // I2 * psi2_dd = sum_m2 + (+l_t * e2) x (+F_H)
    const Eigen::Vector2d r_hitch_on_trailer_world =
        g.trailer_cg_to_hitch_m * headingUnitVector(psi2);
    const double trailer_yaw_res =
        m.trailer_yaw_inertia_kgm2 * ev.qddot(kIdxTrailerYaw) -
        (sum_m2 + cross2D(r_hitch_on_trailer_world, F_H));
    REQUIRE(std::abs(trailer_yaw_res) < 1e-7);

    // Frame projections of fifth-wheel force preserve Euclidean norm.
    REQUIRE(ev.hitch_force_on_trailer_tractor_frame_n.norm() ==
            Catch::Approx(F_H.norm()).margin(1e-10));
    REQUIRE(ev.hitch_force_on_trailer_trailer_frame_n.norm() ==
            Catch::Approx(F_H.norm()).margin(1e-10));
  }
}

TEST_CASE("Zero-external-force RK4 integration conserves kinetic energy and converges at O(dt^4)",
          "[wp0.3][dynamics][energy]") {
  const VehicleParameters params = loadRefParams();
  const Planar4DofDynamics dyn(params);

  // Non-trivial initial articulated motion with strong nonlinear Coriolis/centrifugal coupling.
  const GeneralizedCoordinates q0(0.0, 0.0, 0.35, -0.20);
  const GeneralizedVelocity qdot0(18.0, -1.5, 0.45, -0.35);
  const double E0 = dyn.kineticEnergy(q0, qdot0);
  REQUIRE(E0 > 1e6);

  const double horizon_s = 3.0;
  auto runHorizon = [&](double dt) -> double {
    GeneralizedCoordinates q = q0;
    GeneralizedVelocity qdot = qdot0;
    const int steps = static_cast<int>(std::llround(horizon_s / dt));
    double max_rel_energy_err = 0.0;
    for (int k = 0; k < steps; ++k) {
      const auto next = dyn.stepRK4(k * dt, dt, q, qdot, nullptr);
      REQUIRE(next.ok());
      q = next.value->q;
      qdot = next.value->qdot;
      const double E = dyn.kineticEnergy(q, qdot);
      max_rel_energy_err =
          std::max(max_rel_energy_err, std::abs(E - E0) / E0);
    }
    return max_rel_energy_err;
  };

  const double err_coarse = runHorizon(0.02);
  const double err_med = runHorizon(0.01);
  const double err_fine = runHorizon(0.005);

  // Strictly tiny relative energy drift and fourth-order step refinement (~16x per halving).
  REQUIRE(err_fine < 1e-10);
  REQUIRE(err_coarse / err_med > 12.0);
  REQUIRE(err_med / err_fine > 12.0);
}

TEST_CASE("Axle wheel force sign conventions match vehicle physics",
          "[wp0.3][dynamics][signs]") {
  const VehicleParameters params = loadRefParams();
  const Planar4DofDynamics dyn(params);

  // Straight aligned configuration along world +X (psi1 = psi2 = 0), at rest.
  const GeneralizedCoordinates q = GeneralizedCoordinates::Zero();
  const GeneralizedVelocity qdot = GeneralizedVelocity::Zero();

  SECTION("Pure positive drive Fx accelerates straight forward with zero yaw") {
    AxleGroupWheelForces wf;
    wf.tractor_drive_wheel_n = Eigen::Vector2d(46000.0, 0.0);
    const auto res = dyn.evaluateAxleForwardDynamics(q, qdot, wf);
    REQUIRE(res.ok());
    const double expected_ax =
        46000.0 / (params.mass_properties.tractor_mass_kg +
                   params.mass_properties.trailer_mass_kg);
    REQUIRE(res.value->tractor_cg_accel_body_mps2.x() ==
            Catch::Approx(expected_ax).margin(1e-12));
    REQUIRE(std::abs(res.value->tractor_cg_accel_body_mps2.y()) < 1e-12);
    REQUIRE(std::abs(res.value->qddot(kIdxTractorYaw)) < 1e-12);
    REQUIRE(std::abs(res.value->qddot(kIdxTrailerYaw)) < 1e-12);
    // Fifth wheel pulls trailer forward with force m2 * ax.
    REQUIRE(res.value->hitch_force_on_trailer_world_n.x() ==
            Catch::Approx(params.mass_properties.trailer_mass_kg * expected_ax)
                .margin(1e-9));
  }

  SECTION("Positive front lateral force (+Fy left) induces positive (CCW) tractor yaw accel") {
    AxleGroupWheelForces wf;
    wf.tractor_front_wheel_n = Eigen::Vector2d(0.0, 10000.0);
    const auto res = dyn.evaluateAxleForwardDynamics(q, qdot, wf);
    REQUIRE(res.ok());
    REQUIRE(res.value->qddot(kIdxTractorYaw) > 0.0);
    REQUIRE(res.value->tractor_cg_accel_body_mps2.y() > 0.0);
  }

  SECTION("Positive trailer lateral force (+Fy left) induces negative (CW) trailer yaw accel") {
    AxleGroupWheelForces wf;
    wf.trailer_axle_wheel_n = Eigen::Vector2d(0.0, 10000.0);
    const auto res = dyn.evaluateAxleForwardDynamics(q, qdot, wf);
    REQUIRE(res.ok());
    // Trailer axle sits behind trailer CG (x_ta < 0), so +Fy pushes tail left => CW yaw (< 0).
    REQUIRE(res.value->qddot(kIdxTrailerYaw) < 0.0);
  }
}

TEST_CASE("Forward dynamics rejects non-finite states and invalid RK4 dt",
          "[wp0.3][dynamics][errors]") {
  const VehicleParameters params = loadRefParams();
  const Planar4DofDynamics dyn(params);

  GeneralizedCoordinates q_nan(0.0, std::numeric_limits<double>::quiet_NaN(),
                               0.0, 0.0);
  GeneralizedVelocity qdot = GeneralizedVelocity::Zero();
  const auto res = dyn.forwardDynamics(q_nan, qdot, Eigen::Vector4d::Zero());
  REQUIRE_FALSE(res.ok());
  REQUIRE(res.status.code == ErrorCode::kInvalidInputState);

  const auto rk_bad =
      dyn.stepRK4(0.0, 0.0, GeneralizedCoordinates::Zero(), qdot, nullptr);
  REQUIRE_FALSE(rk_bad.ok());
  REQUIRE(rk_bad.status.code == ErrorCode::kInvalidInputState);
}
