#include "truck_dynamic_minco/hitch/hitch_kinematics.hpp"

#include <cmath>

#include "truck_dynamic_minco/common/math_utils.hpp"

namespace truck_dynamic_minco {

HitchKinematics::HitchKinematics(const VehicleGeometry& geometry)
    : geometry_(geometry) {}

Eigen::Vector2d HitchKinematics::tractorCgPosition(
    const GeneralizedCoordinates& q) noexcept {
  return q.head<2>();
}

Eigen::Vector2d HitchKinematics::hitchPositionTractor(
    const GeneralizedCoordinates& q) const noexcept {
  const Eigen::Vector2d p1 = q.head<2>();
  const double psi1 = q(kIdxTractorYaw);
  return p1 - geometry_.tractor_cg_to_hitch_m * headingUnitVector(psi1);
}

Eigen::Vector2d HitchKinematics::hitchPositionTrailer(
    const Eigen::Vector2d& trailer_cg_world_m,
    double yaw_trailer_rad) const noexcept {
  return trailer_cg_world_m +
         geometry_.trailer_cg_to_hitch_m * headingUnitVector(yaw_trailer_rad);
}

Eigen::Vector2d HitchKinematics::hitchConstraintResidual(
    const GeneralizedCoordinates& q,
    const Eigen::Vector2d& trailer_cg_world_m) const noexcept {
  const double psi2 = q(kIdxTrailerYaw);
  return hitchPositionTractor(q) - hitchPositionTrailer(trailer_cg_world_m, psi2);
}

Eigen::Vector2d HitchKinematics::trailerCgPosition(
    const GeneralizedCoordinates& q) const noexcept {
  const Eigen::Vector2d p1 = q.head<2>();
  const double psi1 = q(kIdxTractorYaw);
  const double psi2 = q(kIdxTrailerYaw);
  return p1 - geometry_.tractor_cg_to_hitch_m * headingUnitVector(psi1) -
         geometry_.trailer_cg_to_hitch_m * headingUnitVector(psi2);
}

double HitchKinematics::articulationAngleRaw(
    const GeneralizedCoordinates& q) noexcept {
  return q(kIdxTractorYaw) - q(kIdxTrailerYaw);
}

double HitchKinematics::articulationAngleWrapped(
    const GeneralizedCoordinates& q) noexcept {
  return angleDiff(q(kIdxTractorYaw), q(kIdxTrailerYaw));
}

double HitchKinematics::articulationRate(
    const GeneralizedVelocity& qdot) noexcept {
  return qdot(kIdxTractorYaw) - qdot(kIdxTrailerYaw);
}

Jacobian2x4 HitchKinematics::hitchPositionJacobian(
    const GeneralizedCoordinates& q) const noexcept {
  const double psi1 = q(kIdxTractorYaw);
  const double l_h = geometry_.tractor_cg_to_hitch_m;

  Jacobian2x4 J = Jacobian2x4::Zero();
  J(0, kIdxTractorX) = 1.0;
  J(1, kIdxTractorY) = 1.0;
  // d(-l_h * e(psi1))/dpsi1 = -l_h * [-sin(psi1), cos(psi1)]^T
  J(0, kIdxTractorYaw) = l_h * std::sin(psi1);
  J(1, kIdxTractorYaw) = -l_h * std::cos(psi1);
  return J;
}

Eigen::Vector2d HitchKinematics::hitchAccelerationBias(
    const GeneralizedCoordinates& q,
    const GeneralizedVelocity& qdot) const noexcept {
  const double psi1 = q(kIdxTractorYaw);
  const double psi1_dot = qdot(kIdxTractorYaw);
  return geometry_.tractor_cg_to_hitch_m * headingUnitVector(psi1) *
         (psi1_dot * psi1_dot);
}

Jacobian2x4 HitchKinematics::trailerCgJacobian(
    const GeneralizedCoordinates& q) const noexcept {
  const double psi1 = q(kIdxTractorYaw);
  const double psi2 = q(kIdxTrailerYaw);
  const double l_h = geometry_.tractor_cg_to_hitch_m;
  const double l_t = geometry_.trailer_cg_to_hitch_m;

  Jacobian2x4 J = Jacobian2x4::Zero();
  J(0, kIdxTractorX) = 1.0;
  J(1, kIdxTractorY) = 1.0;
  J(0, kIdxTractorYaw) = l_h * std::sin(psi1);
  J(1, kIdxTractorYaw) = -l_h * std::cos(psi1);
  J(0, kIdxTrailerYaw) = l_t * std::sin(psi2);
  J(1, kIdxTrailerYaw) = -l_t * std::cos(psi2);
  return J;
}

Eigen::Vector2d HitchKinematics::trailerCgVelocity(
    const GeneralizedCoordinates& q,
    const GeneralizedVelocity& qdot) const noexcept {
  return trailerCgJacobian(q) * qdot;
}

Eigen::Vector2d HitchKinematics::trailerCgAccelerationBias(
    const GeneralizedCoordinates& q,
    const GeneralizedVelocity& qdot) const noexcept {
  const double psi1 = q(kIdxTractorYaw);
  const double psi2 = q(kIdxTrailerYaw);
  const double psi1_dot = qdot(kIdxTractorYaw);
  const double psi2_dot = qdot(kIdxTrailerYaw);
  return geometry_.tractor_cg_to_hitch_m * headingUnitVector(psi1) *
             (psi1_dot * psi1_dot) +
         geometry_.trailer_cg_to_hitch_m * headingUnitVector(psi2) *
             (psi2_dot * psi2_dot);
}

Eigen::Vector2d HitchKinematics::tractorPointPosition(
    const GeneralizedCoordinates& q,
    const Eigen::Vector2d& point_in_tractor_body_m) const noexcept {
  const double psi1 = q(kIdxTractorYaw);
  return q.head<2>() + rotationMatrix2D(psi1) * point_in_tractor_body_m;
}

Jacobian2x4 HitchKinematics::tractorPointJacobian(
    const GeneralizedCoordinates& q,
    const Eigen::Vector2d& point_in_tractor_body_m) const noexcept {
  const double psi1 = q(kIdxTractorYaw);
  const Eigen::Vector2d dR_r =
      rotationMatrix2DDerivative(psi1) * point_in_tractor_body_m;

  Jacobian2x4 J = Jacobian2x4::Zero();
  J(0, kIdxTractorX) = 1.0;
  J(1, kIdxTractorY) = 1.0;
  J.col(kIdxTractorYaw) = dR_r;
  return J;
}

Eigen::Vector2d HitchKinematics::tractorPointAccelerationBias(
    const GeneralizedCoordinates& q, const GeneralizedVelocity& qdot,
    const Eigen::Vector2d& point_in_tractor_body_m) const noexcept {
  const double psi1 = q(kIdxTractorYaw);
  const double psi1_dot = qdot(kIdxTractorYaw);
  return -(rotationMatrix2D(psi1) * point_in_tractor_body_m) *
         (psi1_dot * psi1_dot);
}

Eigen::Vector2d HitchKinematics::trailerPointPosition(
    const GeneralizedCoordinates& q,
    const Eigen::Vector2d& point_in_trailer_body_m) const noexcept {
  const double psi2 = q(kIdxTrailerYaw);
  return trailerCgPosition(q) +
         rotationMatrix2D(psi2) * point_in_trailer_body_m;
}

Jacobian2x4 HitchKinematics::trailerPointJacobian(
    const GeneralizedCoordinates& q,
    const Eigen::Vector2d& point_in_trailer_body_m) const noexcept {
  const double psi2 = q(kIdxTrailerYaw);
  Jacobian2x4 J = trailerCgJacobian(q);
  J.col(kIdxTrailerYaw) +=
      rotationMatrix2DDerivative(psi2) * point_in_trailer_body_m;
  return J;
}

Eigen::Vector2d HitchKinematics::trailerPointAccelerationBias(
    const GeneralizedCoordinates& q, const GeneralizedVelocity& qdot,
    const Eigen::Vector2d& point_in_trailer_body_m) const noexcept {
  const double psi2 = q(kIdxTrailerYaw);
  const double psi2_dot = qdot(kIdxTrailerYaw);
  return trailerCgAccelerationBias(q, qdot) -
         (rotationMatrix2D(psi2) * point_in_trailer_body_m) *
             (psi2_dot * psi2_dot);
}

Eigen::Vector2d HitchKinematics::tractorFrontAxlePosition(
    const GeneralizedCoordinates& q) const noexcept {
  return tractorPointPosition(
      q, Eigen::Vector2d(geometry_.tractor_front_axle.x_in_body_m,
                         geometry_.tractor_front_axle.y_in_body_m));
}

Eigen::Vector2d HitchKinematics::tractorDriveAxlePosition(
    const GeneralizedCoordinates& q) const noexcept {
  return tractorPointPosition(
      q, Eigen::Vector2d(geometry_.tractor_drive_axle_group.x_in_body_m,
                         geometry_.tractor_drive_axle_group.y_in_body_m));
}

Eigen::Vector2d HitchKinematics::trailerAxleGroupPosition(
    const GeneralizedCoordinates& q) const noexcept {
  return trailerPointPosition(
      q, Eigen::Vector2d(geometry_.trailer_axle_group.x_in_body_m,
                         geometry_.trailer_axle_group.y_in_body_m));
}

Jacobian2x4 HitchKinematics::tractorFrontAxleJacobian(
    const GeneralizedCoordinates& q) const noexcept {
  return tractorPointJacobian(
      q, Eigen::Vector2d(geometry_.tractor_front_axle.x_in_body_m,
                         geometry_.tractor_front_axle.y_in_body_m));
}

Jacobian2x4 HitchKinematics::tractorDriveAxleJacobian(
    const GeneralizedCoordinates& q) const noexcept {
  return tractorPointJacobian(
      q, Eigen::Vector2d(geometry_.tractor_drive_axle_group.x_in_body_m,
                         geometry_.tractor_drive_axle_group.y_in_body_m));
}

Jacobian2x4 HitchKinematics::trailerAxleGroupJacobian(
    const GeneralizedCoordinates& q) const noexcept {
  return trailerPointJacobian(
      q, Eigen::Vector2d(geometry_.trailer_axle_group.x_in_body_m,
                         geometry_.trailer_axle_group.y_in_body_m));
}

Eigen::Vector2d HitchKinematics::tractorBodyVelocity(
    const GeneralizedCoordinates& q,
    const GeneralizedVelocity& qdot) const noexcept {
  return rotationMatrix2D(q(kIdxTractorYaw)).transpose() * qdot.head<2>();
}

Eigen::Vector2d HitchKinematics::trailerBodyVelocity(
    const GeneralizedCoordinates& q,
    const GeneralizedVelocity& qdot) const noexcept {
  return rotationMatrix2D(q(kIdxTrailerYaw)).transpose() *
         trailerCgVelocity(q, qdot);
}

std::vector<Eigen::Vector2d> HitchKinematics::tractorBodyPolygonWorld(
    const GeneralizedCoordinates& q) const {
  std::vector<Eigen::Vector2d> world_verts;
  world_verts.reserve(geometry_.tractor_body_polygon.vertices_m.size());
  const Eigen::Matrix2d R1 = rotationMatrix2D(q(kIdxTractorYaw));
  const Eigen::Vector2d p1 = q.head<2>();
  for (const auto& v : geometry_.tractor_body_polygon.vertices_m) {
    world_verts.push_back(p1 + R1 * v);
  }
  return world_verts;
}

std::vector<Eigen::Vector2d> HitchKinematics::trailerBodyPolygonWorld(
    const GeneralizedCoordinates& q) const {
  std::vector<Eigen::Vector2d> world_verts;
  world_verts.reserve(geometry_.trailer_body_polygon.vertices_m.size());
  const Eigen::Matrix2d R2 = rotationMatrix2D(q(kIdxTrailerYaw));
  const Eigen::Vector2d p2 = trailerCgPosition(q);
  for (const auto& v : geometry_.trailer_body_polygon.vertices_m) {
    world_verts.push_back(p2 + R2 * v);
  }
  return world_verts;
}

TracailerLegacyMapping HitchKinematics::mapToTracailerLegacy(
    const GeneralizedCoordinates& q) const noexcept {
  TracailerLegacyMapping m;
  // Tractor drive axle is at x_dr (< 0) in tractor CG frame; fifth wheel is at -l_h.
  // So in legacy drive-axle frame, fifth wheel is at x = -l_h - x_dr = -(l_h + x_dr) = -Ltail_equiv.
  m.l_tail_equiv_m =
      geometry_.tractor_cg_to_hitch_m + geometry_.tractor_drive_axle_x_m;
  // Trailer axle is at x_ta (< 0) in trailer CG frame; fifth wheel is at +l_t.
  // Distance from fifth wheel rearward to trailer axle is l_t - x_ta = l_t + b_t = Lhead_equiv > 0.
  m.l_head_equiv_m =
      geometry_.trailer_cg_to_hitch_m - geometry_.trailer_axle_group_x_m;

  const Eigen::Vector2d e1 = headingUnitVector(q(kIdxTractorYaw));
  const Eigen::Vector2d e2 = headingUnitVector(q(kIdxTrailerYaw));
  m.tractor_rear_axle_world_m = tractorDriveAxlePosition(q);
  m.hitch_from_legacy_world_m =
      m.tractor_rear_axle_world_m - m.l_tail_equiv_m * e1;
  m.trailer_axle_world_m = m.hitch_from_legacy_world_m - m.l_head_equiv_m * e2;
  return m;
}

double HitchKinematics::lowSpeedKinematicTrailerYawRate(
    double v_drive_mps, double psi1_dot_radps, double beta_rad) const noexcept {
  const double l_tail_equiv =
      geometry_.tractor_cg_to_hitch_m + geometry_.tractor_drive_axle_x_m;
  const double l_head_equiv =
      geometry_.trailer_cg_to_hitch_m - geometry_.trailer_axle_group_x_m;
  return (v_drive_mps * std::sin(beta_rad) -
          l_tail_equiv * psi1_dot_radps * std::cos(beta_rad)) /
         l_head_equiv;
}

}  // namespace truck_dynamic_minco
