#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <functional>
#include <random>
#include <string>

#include "truck_dynamic_minco/common/math_utils.hpp"
#include "truck_dynamic_minco/common/parameter_loader.hpp"
#include "truck_dynamic_minco/hitch/hitch_kinematics.hpp"

using namespace truck_dynamic_minco;

namespace {

VehicleParameters loadRefParams() {
  const std::string path = std::string(TRUCK_DYNAMIC_MINCO_SOURCE_DIR) +
                           "/config/provisional_heavy_truck_ref.yaml";
  const auto res = loadVehicleParametersFromFile(path);
  REQUIRE(res.ok());
  return *res.value;
}

// Central difference step eps = 1e-5 balances float64 cancellation (~2e-14 / eps ~ 2e-9
// for O(100 m) coordinates) and O(eps^2) truncation error (~2e-10).
Jacobian2x4 finiteDiffJacobian(
    const std::function<Eigen::Vector2d(const GeneralizedCoordinates&)>& fn,
    const GeneralizedCoordinates& q, double eps = 1e-5) {
  Jacobian2x4 J = Jacobian2x4::Zero();
  for (int i = 0; i < kGeneralizedDof; ++i) {
    GeneralizedCoordinates q_plus = q;
    GeneralizedCoordinates q_minus = q;
    q_plus(i) += eps;
    q_minus(i) -= eps;
    J.col(i) = (fn(q_plus) - fn(q_minus)) / (2.0 * eps);
  }
  return J;
}

}  // namespace

TEST_CASE("Fifth-wheel position consistency and constraint residual across random q",
          "[wp0.2][hitch]") {
  const VehicleParameters params = loadRefParams();
  const HitchKinematics hitch(params.geometry);

  std::mt19937 rng(20261230);
  std::uniform_real_distribution<double> pos_dist(-500.0, 500.0);
  std::uniform_real_distribution<double> yaw_dist(-4.0 * kPi, 4.0 * kPi);

  for (int i = 0; i < 200; ++i) {
    GeneralizedCoordinates q(pos_dist(rng), pos_dist(rng), yaw_dist(rng),
                             yaw_dist(rng));
    const Eigen::Vector2d p_h1 = hitch.hitchPositionTractor(q);
    const Eigen::Vector2d p2 = hitch.trailerCgPosition(q);
    const Eigen::Vector2d p_h2 = hitch.hitchPositionTrailer(p2, q(kIdxTrailerYaw));
    const Eigen::Vector2d residual = hitch.hitchConstraintResidual(q, p2);

    REQUIRE((p_h1 - p_h2).norm() < 1e-12);
    REQUIRE(residual.norm() < 1e-12);

    // Perturbed p2 must yield exact non-zero residual.
    const Eigen::Vector2d delta_p(0.12, -0.07);
    const Eigen::Vector2d perturbed_res =
        hitch.hitchConstraintResidual(q, p2 + delta_p);
    REQUIRE((perturbed_res + delta_p).norm() < 1e-12);
  }
}

TEST_CASE("Analytical Jacobians match central finite differences",
          "[wp0.2][hitch][jacobian]") {
  const VehicleParameters params = loadRefParams();
  const HitchKinematics hitch(params.geometry);

  std::mt19937 rng(42);
  std::uniform_real_distribution<double> pos_dist(-100.0, 100.0);
  std::uniform_real_distribution<double> yaw_dist(-2.0 * kPi, 2.0 * kPi);

  const Eigen::Vector2d arbitrary_tractor_pt(2.3, -1.1);
  const Eigen::Vector2d arbitrary_trailer_pt(-4.7, 1.25);

  for (int i = 0; i < 100; ++i) {
    GeneralizedCoordinates q(pos_dist(rng), pos_dist(rng), yaw_dist(rng),
                             yaw_dist(rng));

    // 1. Fifth wheel Jacobian
    const Jacobian2x4 J_h_ana = hitch.hitchPositionJacobian(q);
    const Jacobian2x4 J_h_num = finiteDiffJacobian(
        [&](const GeneralizedCoordinates& x) {
          return hitch.hitchPositionTractor(x);
        },
        q);
    REQUIRE((J_h_ana - J_h_num).lpNorm<Eigen::Infinity>() < 1e-8);

    // 2. Trailer CG Jacobian
    const Jacobian2x4 J_p2_ana = hitch.trailerCgJacobian(q);
    const Jacobian2x4 J_p2_num = finiteDiffJacobian(
        [&](const GeneralizedCoordinates& x) {
          return hitch.trailerCgPosition(x);
        },
        q);
    REQUIRE((J_p2_ana - J_p2_num).lpNorm<Eigen::Infinity>() < 1e-8);

    // 3. Standard axle contact point Jacobians
    REQUIRE((hitch.tractorFrontAxleJacobian(q) -
             finiteDiffJacobian(
                 [&](const GeneralizedCoordinates& x) {
                   return hitch.tractorFrontAxlePosition(x);
                 },
                 q))
                .lpNorm<Eigen::Infinity>() < 1e-8);

    REQUIRE((hitch.tractorDriveAxleJacobian(q) -
             finiteDiffJacobian(
                 [&](const GeneralizedCoordinates& x) {
                   return hitch.tractorDriveAxlePosition(x);
                 },
                 q))
                .lpNorm<Eigen::Infinity>() < 1e-8);

    REQUIRE((hitch.trailerAxleGroupJacobian(q) -
             finiteDiffJacobian(
                 [&](const GeneralizedCoordinates& x) {
                   return hitch.trailerAxleGroupPosition(x);
                 },
                 q))
                .lpNorm<Eigen::Infinity>() < 1e-8);

    // 4. Arbitrary off-center body points (for full polygon / left-right wheel contact)
    REQUIRE((hitch.tractorPointJacobian(q, arbitrary_tractor_pt) -
             finiteDiffJacobian(
                 [&](const GeneralizedCoordinates& x) {
                   return hitch.tractorPointPosition(x, arbitrary_tractor_pt);
                 },
                 q))
                .lpNorm<Eigen::Infinity>() < 1e-8);

    REQUIRE((hitch.trailerPointJacobian(q, arbitrary_trailer_pt) -
             finiteDiffJacobian(
                 [&](const GeneralizedCoordinates& x) {
                   return hitch.trailerPointPosition(x, arbitrary_trailer_pt);
                 },
                 q))
                .lpNorm<Eigen::Infinity>() < 1e-8);

    // 5. Special case: trailer point at (+l_t, 0) IS the fifth wheel -> exact match with J_H.
    const Eigen::Vector2d hitch_on_trailer(params.geometry.trailer_cg_to_hitch_m,
                                           0.0);
    REQUIRE((hitch.trailerPointPosition(q, hitch_on_trailer) -
             hitch.hitchPositionTractor(q))
                .norm() < 1e-12);
    REQUIRE((hitch.trailerPointJacobian(q, hitch_on_trailer) - J_h_ana)
                .lpNorm<Eigen::Infinity>() < 1e-12);
  }
}

TEST_CASE("Second-order acceleration bias (dJ/dt)*qdot matches time-series finite differences",
          "[wp0.2][hitch][accel]") {
  const VehicleParameters params = loadRefParams();
  const HitchKinematics hitch(params.geometry);

  const GeneralizedCoordinates q0(12.5, -4.2, 0.73, 0.41);
  const GeneralizedVelocity qdot0(18.5, -1.2, 0.35, -0.22);
  const GeneralizedAcceleration qddot0(0.8, -1.4, -0.18, 0.27);
  const Eigen::Vector2d r_tr(1.8, -0.9);
  const Eigen::Vector2d r_tl(-3.1, 1.1);

  // Optimal step for 2nd central difference of O(15 m) position is ~ (eps_mach * |p|)^(1/4) ~ 2e-4 s,
  // giving rounding + truncation error ~ 1e-6 (well below 1e-5).
  // We also cross-check a_ana against central difference of analytical velocity J(q)*qdot at dt_v = 1e-5 s
  // (error < 1e-8).
  const double dt_pos = 2e-4;
  const double dt_vel = 1e-5;
  auto qAt = [&](double t) {
    return q0 + qdot0 * t + 0.5 * qddot0 * (t * t);
  };
  auto qdotAt = [&](double t) { return qdot0 + qddot0 * t; };

  auto checkPointAccel = [&](const std::function<Eigen::Vector2d(
                                 const GeneralizedCoordinates&)>& pos_fn,
                             const std::function<Jacobian2x4(
                                 const GeneralizedCoordinates&)>& jac_fn,
                             const Eigen::Vector2d& bias0) {
    const Jacobian2x4 J0 = jac_fn(q0);
    const Eigen::Vector2d p_minus = pos_fn(qAt(-dt_pos));
    const Eigen::Vector2d p_zero = pos_fn(q0);
    const Eigen::Vector2d p_plus = pos_fn(qAt(+dt_pos));
    const Eigen::Vector2d v_num = (p_plus - p_minus) / (2.0 * dt_pos);
    const Eigen::Vector2d a_num_pos =
        (p_plus - 2.0 * p_zero + p_minus) / (dt_pos * dt_pos);

    const Eigen::Vector2d v_minus = jac_fn(qAt(-dt_vel)) * qdotAt(-dt_vel);
    const Eigen::Vector2d v_plus = jac_fn(qAt(+dt_vel)) * qdotAt(+dt_vel);
    const Eigen::Vector2d a_num_vel = (v_plus - v_minus) / (2.0 * dt_vel);

    const Eigen::Vector2d v_ana = J0 * qdot0;
    const Eigen::Vector2d a_ana = J0 * qddot0 + bias0;

    REQUIRE((v_ana - v_num).norm() < 1e-7);
    REQUIRE((a_ana - a_num_pos).norm() < 1e-5);
    REQUIRE((a_ana - a_num_vel).norm() < 1e-8);
  };

  checkPointAccel(
      [&](const GeneralizedCoordinates& q) {
        return hitch.hitchPositionTractor(q);
      },
      [&](const GeneralizedCoordinates& q) {
        return hitch.hitchPositionJacobian(q);
      },
      hitch.hitchAccelerationBias(q0, qdot0));

  checkPointAccel(
      [&](const GeneralizedCoordinates& q) {
        return hitch.trailerCgPosition(q);
      },
      [&](const GeneralizedCoordinates& q) {
        return hitch.trailerCgJacobian(q);
      },
      hitch.trailerCgAccelerationBias(q0, qdot0));

  checkPointAccel(
      [&](const GeneralizedCoordinates& q) {
        return hitch.tractorPointPosition(q, r_tr);
      },
      [&](const GeneralizedCoordinates& q) {
        return hitch.tractorPointJacobian(q, r_tr);
      },
      hitch.tractorPointAccelerationBias(q0, qdot0, r_tr));

  checkPointAccel(
      [&](const GeneralizedCoordinates& q) {
        return hitch.trailerPointPosition(q, r_tl);
      },
      [&](const GeneralizedCoordinates& q) {
        return hitch.trailerPointJacobian(q, r_tl);
      },
      hitch.trailerPointAccelerationBias(q0, qdot0, r_tl));
}

TEST_CASE("Angle wrap/unwrap and articulation angle have no clipping at +/-pi boundaries",
          "[wp0.2][angles]") {
  REQUIRE(wrapAngle(0.0) == Catch::Approx(0.0));
  REQUIRE(wrapAngle(kPi) == Catch::Approx(kPi));
  REQUIRE(wrapAngle(-kPi) == Catch::Approx(kPi));
  REQUIRE(wrapAngle(3.0 * kPi) == Catch::Approx(kPi));
  REQUIRE(wrapAngle(-3.0 * kPi) == Catch::Approx(kPi));

  // Crossing +pi -> -pi smoothly unwraps monotonically.
  double prev = kPi - 0.1;
  double curr_wrapped = wrapAngle(kPi + 0.15);  // ~ -2.99
  double unwrapped = unwrapAngle(prev, curr_wrapped);
  REQUIRE(unwrapped == Catch::Approx(kPi + 0.15).margin(1e-12));

  // Large articulation angle is never silently clipped (ADR / migration rule).
  GeneralizedCoordinates q(0.0, 0.0, kPi - 0.05, -kPi + 0.10);
  REQUIRE(HitchKinematics::articulationAngleWrapped(q) ==
          Catch::Approx(-0.15).margin(1e-12));
  GeneralizedCoordinates q_jackknife(0.0, 0.0, 2.2, 0.0);
  REQUIRE(HitchKinematics::articulationAngleWrapped(q_jackknife) ==
          Catch::Approx(2.2).margin(1e-12));
}

TEST_CASE("Tracailer legacy Ltail/Lhead mapping and low-speed no-slip limit match exactly",
          "[wp0.2][legacy_mapping]") {
  const VehicleParameters base = loadRefParams();

  // Test negative Ltail_equiv (fifth wheel ahead of drive axle, typical heavy truck),
  // zero Ltail_equiv (on-axle fifth wheel), and positive Ltail_equiv (behind drive axle).
  for (double l_h_case : {2.00, 2.35, 2.80}) {
    VehicleGeometry geom = base.geometry;
    geom.tractor_cg_to_hitch_m = l_h_case;
    const HitchKinematics hitch(geom);

    const GeneralizedCoordinates q(15.0, -8.0, 0.85, 0.35);
    const TracailerLegacyMapping m = hitch.mapToTracailerLegacy(q);

    // 1. Fifth wheel computed via legacy rear-axle + Ltail matches CG model exactly.
    REQUIRE((m.hitch_from_legacy_world_m - hitch.hitchPositionTractor(q)).norm() <
            1e-12);
    // 2. Trailer axle computed via legacy Lhead matches CG model trailer axle exactly.
    REQUIRE((m.trailer_axle_world_m - hitch.trailerAxleGroupPosition(q)).norm() <
            1e-12);

    // 3. Verify low-speed zero lateral slip on BOTH tractor drive axle and trailer axle:
    // Construct qdot satisfying zero lateral velocity at drive axle and trailer axle.
    const double v_drive = 4.5;      // m/s
    const double psi1_dot = 0.25;    // rad/s
    const double psi1 = q(kIdxTractorYaw);
    const double psi2 = q(kIdxTrailerYaw);
    const double beta = psi1 - psi2;

    // Drive axle velocity in tractor frame is [v_drive, 0]^T => tractor CG body velocity is
    // [v_drive, -x_dr * psi1_dot]^T.
    const Eigen::Vector2d v_cg1_body(v_drive,
                                     -geom.tractor_drive_axle_x_m * psi1_dot);
    const Eigen::Vector2d v_cg1_world = rotationMatrix2D(psi1) * v_cg1_body;

    // Trailer yaw rate from exact fifth-wheel kinematic formula (matching trailer.hpp:478).
    const double psi2_dot =
        hitch.lowSpeedKinematicTrailerYawRate(v_drive, psi1_dot, beta);
    const GeneralizedVelocity qdot(v_cg1_world.x(), v_cg1_world.y(), psi1_dot,
                                   psi2_dot);

    // Check lateral velocity of tractor drive axle in tractor frame == 0.
    const Eigen::Vector2d v_dr_world = hitch.tractorDriveAxleJacobian(q) * qdot;
    const Eigen::Vector2d v_dr_body =
        rotationMatrix2D(psi1).transpose() * v_dr_world;
    REQUIRE(v_dr_body.x() == Catch::Approx(v_drive).margin(1e-12));
    REQUIRE(std::abs(v_dr_body.y()) < 1e-12);

    // Check lateral velocity of trailer axle in trailer frame == 0!
    const Eigen::Vector2d v_ta_world = hitch.trailerAxleGroupJacobian(q) * qdot;
    const Eigen::Vector2d v_ta_body =
        rotationMatrix2D(psi2).transpose() * v_ta_world;
    REQUIRE(std::abs(v_ta_body.y()) < 1e-12);
    // And longitudinal velocity of trailer axle equals legacy formula:
    // v_trailer = v_drive * cos(beta) + L_tail_equiv * psi1_dot * sin(beta) (trailer.hpp:479).
    const double expected_v_trailer =
        v_drive * std::cos(beta) + m.l_tail_equiv_m * psi1_dot * std::sin(beta);
    REQUIRE(v_ta_body.x() == Catch::Approx(expected_v_trailer).margin(1e-12));
  }
}

TEST_CASE("World-frame body polygons preserve rigid-body area and edge lengths",
          "[wp0.2][polygon]") {
  const VehicleParameters params = loadRefParams();
  const HitchKinematics hitch(params.geometry);

  const GeneralizedCoordinates q(25.0, -14.0, 1.15, 0.72);
  const auto tr_poly = hitch.tractorBodyPolygonWorld(q);
  const auto tl_poly = hitch.trailerBodyPolygonWorld(q);

  REQUIRE(tr_poly.size() == 4);
  REQUIRE(tl_poly.size() == 4);

  // Tractor box: 7.30 m x 2.55 m
  REQUIRE((tr_poly[1] - tr_poly[0]).norm() == Catch::Approx(7.30).margin(1e-12));
  REQUIRE((tr_poly[2] - tr_poly[1]).norm() == Catch::Approx(2.55).margin(1e-12));

  // Trailer box: 13.00 m x 2.55 m
  REQUIRE((tl_poly[1] - tl_poly[0]).norm() == Catch::Approx(13.00).margin(1e-12));
  REQUIRE((tl_poly[2] - tl_poly[1]).norm() == Catch::Approx(2.55).margin(1e-12));
}
