#pragma once

#include <Eigen/Core>
#include <vector>

#include "truck_dynamic_minco/common/types.hpp"

namespace truck_dynamic_minco {

using Jacobian2x4 = Eigen::Matrix<double, 2, 4>;

// Mapping between the new CG-referenced 4-DOF model and upstream Tracailer's
// axle-referenced (Ltail, Lhead) representation (src/planner/include/planner/trailer.hpp).
struct TracailerLegacyMapping {
  // Equivalent Ltail = l_h + tractor_drive_axle_x_m (= l_h - b_r).
  // Can be negative if fifth wheel sits ahead of tractor drive axle group center!
  double l_tail_equiv_m{0.0};
  // Equivalent Lhead = l_t - trailer_axle_group_x_m (= l_t + b_t > 0).
  double l_head_equiv_m{0.0};

  // Legacy tractor reference point (drive axle center) in world frame.
  Eigen::Vector2d tractor_rear_axle_world_m{Eigen::Vector2d::Zero()};
  // Legacy trailer reference point (trailer axle group center) in world frame.
  Eigen::Vector2d trailer_axle_world_m{Eigen::Vector2d::Zero()};
  // Fifth-wheel world position computed from legacy coordinates.
  Eigen::Vector2d hitch_from_legacy_world_m{Eigen::Vector2d::Zero()};
};

// Single-articulated fifth-wheel kinematics and analytical Jacobians (WP0.2).
// Strictly implements docs/truck_dynamic_minco/01_VEHICLE_MODEL_SPEC.md §2-§4.
class HitchKinematics {
 public:
  explicit HitchKinematics(const VehicleGeometry& geometry);

  const VehicleGeometry& geometry() const noexcept { return geometry_; }

  // --- Core fifth-wheel & CG positions ---

  // Tractor CG world position p1 = [X1, Y1]^T.
  static Eigen::Vector2d tractorCgPosition(const GeneralizedCoordinates& q) noexcept;

  // Fifth-wheel world position from tractor side: p_{H,1}(q) = p1 - l_h * e(psi1).
  Eigen::Vector2d hitchPositionTractor(const GeneralizedCoordinates& q) const noexcept;

  // Fifth-wheel world position from explicit trailer CG and yaw:
  // p_{H,2}(p2, psi2) = p2 + l_t * e(psi2).
  Eigen::Vector2d hitchPositionTrailer(const Eigen::Vector2d& trailer_cg_world_m,
                                       double yaw_trailer_rad) const noexcept;

  // Fifth-wheel position constraint residual:
  // r_H(q, p2) = p_{H,1}(q) - p_{H,2}(p2, psi2).
  Eigen::Vector2d hitchConstraintResidual(
      const GeneralizedCoordinates& q,
      const Eigen::Vector2d& trailer_cg_world_m) const noexcept;

  // Trailer CG world position eliminated via fifth-wheel constraint:
  // p2(q) = p1 - l_h * e(psi1) - l_t * e(psi2).
  Eigen::Vector2d trailerCgPosition(const GeneralizedCoordinates& q) const noexcept;

  // --- Articulation angle handling (no artificial clipping) ---

  // Raw (unwrapped) articulation angle beta = psi1 - psi2 [rad].
  static double articulationAngleRaw(const GeneralizedCoordinates& q) noexcept;

  // Wrapped articulation angle wrap(psi1 - psi2) in (-pi, pi] [rad].
  static double articulationAngleWrapped(const GeneralizedCoordinates& q) noexcept;

  // Articulation rate beta_dot = psi1_dot - psi2_dot [rad/s].
  static double articulationRate(const GeneralizedVelocity& qdot) noexcept;

  // --- Analytical Jacobians dp/dq (2x4) and acceleration bias terms (dJ/dt)*qdot ---

  // J_H(q) = d p_H / d q.
  Jacobian2x4 hitchPositionJacobian(const GeneralizedCoordinates& q) const noexcept;

  // (d J_H / dt) * qdot = l_h * e(psi1) * psi1_dot^2.
  Eigen::Vector2d hitchAccelerationBias(
      const GeneralizedCoordinates& q,
      const GeneralizedVelocity& qdot) const noexcept;

  // J_{p2}(q) = d p2 / d q.
  Jacobian2x4 trailerCgJacobian(const GeneralizedCoordinates& q) const noexcept;

  // Trailer CG world velocity: p2_dot = J_{p2}(q) * qdot.
  Eigen::Vector2d trailerCgVelocity(
      const GeneralizedCoordinates& q,
      const GeneralizedVelocity& qdot) const noexcept;

  // (d J_{p2} / dt) * qdot = l_h * e(psi1) * psi1_dot^2 + l_t * e(psi2) * psi2_dot^2.
  Eigen::Vector2d trailerCgAccelerationBias(
      const GeneralizedCoordinates& q,
      const GeneralizedVelocity& qdot) const noexcept;

  // --- Arbitrary body-fixed point positions, Jacobians & velocities ---

  // Point r_b in tractor CG body frame -> world position p_{1,b}(q) = p1 + R(psi1) r_b.
  Eigen::Vector2d tractorPointPosition(
      const GeneralizedCoordinates& q,
      const Eigen::Vector2d& point_in_tractor_body_m) const noexcept;

  // J_{1,b}(q) = d p_{1,b} / d q.
  Jacobian2x4 tractorPointJacobian(
      const GeneralizedCoordinates& q,
      const Eigen::Vector2d& point_in_tractor_body_m) const noexcept;

  // (d J_{1,b} / dt) * qdot = -R(psi1) * r_b * psi1_dot^2.
  Eigen::Vector2d tractorPointAccelerationBias(
      const GeneralizedCoordinates& q,
      const GeneralizedVelocity& qdot,
      const Eigen::Vector2d& point_in_tractor_body_m) const noexcept;

  // Point r_b in trailer CG body frame -> world position p_{2,b}(q) = p2(q) + R(psi2) r_b.
  Eigen::Vector2d trailerPointPosition(
      const GeneralizedCoordinates& q,
      const Eigen::Vector2d& point_in_trailer_body_m) const noexcept;

  // J_{2,b}(q) = d p_{2,b} / d q.
  Jacobian2x4 trailerPointJacobian(
      const GeneralizedCoordinates& q,
      const Eigen::Vector2d& point_in_trailer_body_m) const noexcept;

  // (d J_{2,b} / dt) * qdot.
  Eigen::Vector2d trailerPointAccelerationBias(
      const GeneralizedCoordinates& q,
      const GeneralizedVelocity& qdot,
      const Eigen::Vector2d& point_in_trailer_body_m) const noexcept;

  // --- Standard axle contact points ---

  Eigen::Vector2d tractorFrontAxlePosition(const GeneralizedCoordinates& q) const noexcept;
  Eigen::Vector2d tractorDriveAxlePosition(const GeneralizedCoordinates& q) const noexcept;
  Eigen::Vector2d trailerAxleGroupPosition(const GeneralizedCoordinates& q) const noexcept;

  Jacobian2x4 tractorFrontAxleJacobian(const GeneralizedCoordinates& q) const noexcept;
  Jacobian2x4 tractorDriveAxleJacobian(const GeneralizedCoordinates& q) const noexcept;
  Jacobian2x4 trailerAxleGroupJacobian(const GeneralizedCoordinates& q) const noexcept;

  // Body-frame velocities [vx, vy]^T of tractor CG and trailer CG.
  Eigen::Vector2d tractorBodyVelocity(
      const GeneralizedCoordinates& q,
      const GeneralizedVelocity& qdot) const noexcept;
  Eigen::Vector2d trailerBodyVelocity(
      const GeneralizedCoordinates& q,
      const GeneralizedVelocity& qdot) const noexcept;

  // World-frame body polygons for tractor and trailer.
  std::vector<Eigen::Vector2d> tractorBodyPolygonWorld(
      const GeneralizedCoordinates& q) const;
  std::vector<Eigen::Vector2d> trailerBodyPolygonWorld(
      const GeneralizedCoordinates& q) const;

  // --- Upstream Tracailer (Ltail/Lhead) semantic mapping & low-speed limit ---

  TracailerLegacyMapping mapToTracailerLegacy(
      const GeneralizedCoordinates& q) const noexcept;

  // Exact low-speed zero-lateral-slip trailer yaw rate derived from fifth-wheel constraint:
  // psi2_dot = (v_drive * sin(beta) - L_tail_equiv * psi1_dot * cos(beta)) / L_head_equiv.
  double lowSpeedKinematicTrailerYawRate(double v_drive_mps,
                                         double psi1_dot_radps,
                                         double beta_rad) const noexcept;

 private:
  VehicleGeometry geometry_;
};

}  // namespace truck_dynamic_minco
