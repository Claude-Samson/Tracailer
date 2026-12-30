#include "truck_dynamic_minco/vehicle_model/planar_4dof_dynamics.hpp"

#include <Eigen/Cholesky>
#include <cmath>

#include "truck_dynamic_minco/common/math_utils.hpp"

namespace truck_dynamic_minco {

Planar4DofDynamics::Planar4DofDynamics(
    const VehicleGeometry& geometry,
    const VehicleMassProperties& mass_properties)
    : hitch_(geometry), mass_(mass_properties) {}

Planar4DofDynamics::Planar4DofDynamics(const VehicleParameters& params)
    : hitch_(params.geometry), mass_(params.mass_properties) {}

Eigen::Matrix4d Planar4DofDynamics::massMatrix(
    const GeneralizedCoordinates& q) const noexcept {
  const double m1 = mass_.tractor_mass_kg;
  const double m2 = mass_.trailer_mass_kg;
  const double I1 = mass_.tractor_yaw_inertia_kgm2;
  const double I2 = mass_.trailer_yaw_inertia_kgm2;
  const double l_h = hitch_.geometry().tractor_cg_to_hitch_m;
  const double l_t = hitch_.geometry().trailer_cg_to_hitch_m;

  const double psi1 = q(kIdxTractorYaw);
  const double psi2 = q(kIdxTrailerYaw);
  const double s1 = std::sin(psi1);
  const double c1 = std::cos(psi1);
  const double s2 = std::sin(psi2);
  const double c2 = std::cos(psi2);
  const double cos_beta = std::cos(psi1 - psi2);

  const double m_tot = m1 + m2;
  const double m2_lh = m2 * l_h;
  const double m2_lt = m2 * l_t;
  const double m2_lh_lt_cb = m2 * l_h * l_t * cos_beta;

  Eigen::Matrix4d M;
  M(0, 0) = m_tot;
  M(0, 1) = 0.0;
  M(0, 2) = m2_lh * s1;
  M(0, 3) = m2_lt * s2;

  M(1, 0) = 0.0;
  M(1, 1) = m_tot;
  M(1, 2) = -m2_lh * c1;
  M(1, 3) = -m2_lt * c2;

  M(2, 0) = M(0, 2);
  M(2, 1) = M(1, 2);
  M(2, 2) = I1 + m2 * l_h * l_h;
  M(2, 3) = m2_lh_lt_cb;

  M(3, 0) = M(0, 3);
  M(3, 1) = M(1, 3);
  M(3, 2) = m2_lh_lt_cb;
  M(3, 3) = I2 + m2 * l_t * l_t;

  return M;
}

Eigen::Vector4d Planar4DofDynamics::coriolisVector(
    const GeneralizedCoordinates& q,
    const GeneralizedVelocity& qdot) const noexcept {
  const double m2 = mass_.trailer_mass_kg;
  const double l_h = hitch_.geometry().tractor_cg_to_hitch_m;
  const double l_t = hitch_.geometry().trailer_cg_to_hitch_m;

  const double psi1 = q(kIdxTractorYaw);
  const double psi2 = q(kIdxTrailerYaw);
  const double psi1_dot = qdot(kIdxTractorYaw);
  const double psi2_dot = qdot(kIdxTrailerYaw);
  const double psi1_dot_sq = psi1_dot * psi1_dot;
  const double psi2_dot_sq = psi2_dot * psi2_dot;
  const double sin_beta = std::sin(psi1 - psi2);

  // h(q, qdot) = m2 * J_{p2}(q)^T * (dJ_{p2}/dt * qdot)
  Eigen::Vector4d h;
  h(0) = m2 * (l_h * std::cos(psi1) * psi1_dot_sq +
               l_t * std::cos(psi2) * psi2_dot_sq);
  h(1) = m2 * (l_h * std::sin(psi1) * psi1_dot_sq +
               l_t * std::sin(psi2) * psi2_dot_sq);
  h(2) = m2 * l_h * l_t * sin_beta * psi2_dot_sq;
  h(3) = -m2 * l_h * l_t * sin_beta * psi1_dot_sq;
  return h;
}

double Planar4DofDynamics::kineticEnergy(
    const GeneralizedCoordinates& q,
    const GeneralizedVelocity& qdot) const noexcept {
  return 0.5 * qdot.dot(massMatrix(q) * qdot);
}

Eigen::Vector2d Planar4DofDynamics::wheelForceToWorld(
    double body_yaw_rad, double wheel_steer_rad,
    const Eigen::Vector2d& force_wheel_n) noexcept {
  return rotationMatrix2D(body_yaw_rad + wheel_steer_rad) * force_wheel_n;
}

Eigen::Vector4d Planar4DofDynamics::contactPointGeneralizedForce(
    const GeneralizedCoordinates& q,
    const ExternalPointForce& ext_force) const noexcept {
  const Jacobian2x4 J =
      (ext_force.body == RigidBodyId::kTractor)
          ? hitch_.tractorPointJacobian(q, ext_force.point_in_body_m)
          : hitch_.trailerPointJacobian(q, ext_force.point_in_body_m);
  return J.transpose() * ext_force.force_world_n;
}

Eigen::Vector4d Planar4DofDynamics::computeGeneralizedForce(
    const GeneralizedCoordinates& q,
    const std::vector<ExternalPointForce>& external_forces,
    double tractor_yaw_moment_nm,
    double trailer_yaw_moment_nm) const noexcept {
  Eigen::Vector4d Q = Eigen::Vector4d::Zero();
  for (const auto& f : external_forces) {
    Q += contactPointGeneralizedForce(q, f);
  }
  Q(kIdxTractorYaw) += tractor_yaw_moment_nm;
  Q(kIdxTrailerYaw) += trailer_yaw_moment_nm;
  return Q;
}

std::vector<ExternalPointForce>
Planar4DofDynamics::axleWheelForcesToExternalForces(
    const GeneralizedCoordinates& q,
    const AxleGroupWheelForces& axle_forces) const {
  const auto& g = hitch_.geometry();
  const double psi1 = q(kIdxTractorYaw);
  const double psi2 = q(kIdxTrailerYaw);

  std::vector<ExternalPointForce> forces;
  forces.reserve(5);

  forces.push_back(ExternalPointForce{
      RigidBodyId::kTractor,
      Eigen::Vector2d(g.tractor_front_axle.x_in_body_m,
                      g.tractor_front_axle.y_in_body_m),
      wheelForceToWorld(psi1, axle_forces.front_steer_rad,
                        axle_forces.tractor_front_wheel_n)});

  forces.push_back(ExternalPointForce{
      RigidBodyId::kTractor,
      Eigen::Vector2d(g.tractor_drive_axle_group.x_in_body_m,
                      g.tractor_drive_axle_group.y_in_body_m),
      wheelForceToWorld(psi1, 0.0, axle_forces.tractor_drive_wheel_n)});

  forces.push_back(ExternalPointForce{
      RigidBodyId::kTrailer,
      Eigen::Vector2d(g.trailer_axle_group.x_in_body_m,
                      g.trailer_axle_group.y_in_body_m),
      wheelForceToWorld(psi2, 0.0, axle_forces.trailer_axle_wheel_n)});

  if (!axle_forces.tractor_cg_ext_world_n.isZero(0.0)) {
    forces.push_back(ExternalPointForce{RigidBodyId::kTractor,
                                        Eigen::Vector2d::Zero(),
                                        axle_forces.tractor_cg_ext_world_n});
  }
  if (!axle_forces.trailer_cg_ext_world_n.isZero(0.0)) {
    forces.push_back(ExternalPointForce{RigidBodyId::kTrailer,
                                        Eigen::Vector2d::Zero(),
                                        axle_forces.trailer_cg_ext_world_n});
  }
  return forces;
}

Eigen::Vector4d Planar4DofDynamics::computeAxleGeneralizedForce(
    const GeneralizedCoordinates& q,
    const AxleGroupWheelForces& axle_forces) const {
  const auto ext_forces = axleWheelForcesToExternalForces(q, axle_forces);
  return computeGeneralizedForce(q, ext_forces,
                                 axle_forces.tractor_yaw_moment_nm,
                                 axle_forces.trailer_yaw_moment_nm);
}

Eigen::Vector4d Planar4DofDynamics::inverseDynamics(
    const GeneralizedCoordinates& q, const GeneralizedVelocity& qdot,
    const GeneralizedAcceleration& qddot) const noexcept {
  return massMatrix(q) * qddot + coriolisVector(q, qdot);
}

Result<GeneralizedAcceleration> Planar4DofDynamics::forwardDynamics(
    const GeneralizedCoordinates& q, const GeneralizedVelocity& qdot,
    const Eigen::Vector4d& generalized_force_Q) const noexcept {
  if (!isFiniteMatrix(q) || !isFiniteMatrix(qdot) ||
      !isFiniteMatrix(generalized_force_Q)) {
    return Result<GeneralizedAcceleration>::Error(
        ErrorCode::kInvalidInputState,
        "Non-finite q, qdot, or generalized force Q in forwardDynamics");
  }
  if (mass_.tractor_mass_kg <= 0.0 || mass_.trailer_mass_kg <= 0.0 ||
      mass_.tractor_yaw_inertia_kgm2 <= 0.0 ||
      mass_.trailer_yaw_inertia_kgm2 <= 0.0) {
    return Result<GeneralizedAcceleration>::Error(
        ErrorCode::kInvalidVehicleParameter,
        "Non-positive mass or inertia in Planar4DofDynamics");
  }

  const Eigen::Matrix4d M = massMatrix(q);
  const Eigen::Vector4d rhs = generalized_force_Q - coriolisVector(q, qdot);

  Eigen::LDLT<Eigen::Matrix4d> ldlt(M);
  if (ldlt.info() != Eigen::Success || !ldlt.isPositive()) {
    return Result<GeneralizedAcceleration>::Error(
        ErrorCode::kDynamicsResidualTooLarge,
        "Mass matrix M(q) is not symmetric positive definite");
  }

  const GeneralizedAcceleration qddot = ldlt.solve(rhs);
  if (!isFiniteMatrix(qddot)) {
    return Result<GeneralizedAcceleration>::Error(
        ErrorCode::kDynamicsResidualTooLarge,
        "Non-finite qddot produced by LDLT solve");
  }
  return Result<GeneralizedAcceleration>::Ok(qddot);
}

Result<DynamicsEvaluation> Planar4DofDynamics::evaluateForwardDynamics(
    const GeneralizedCoordinates& q, const GeneralizedVelocity& qdot,
    const std::vector<ExternalPointForce>& external_forces,
    double tractor_yaw_moment_nm,
    double trailer_yaw_moment_nm) const noexcept {
  if (!isFinite(tractor_yaw_moment_nm) || !isFinite(trailer_yaw_moment_nm)) {
    return Result<DynamicsEvaluation>::Error(
        ErrorCode::kInvalidInputState,
        "Non-finite external yaw moment in evaluateForwardDynamics");
  }
  Eigen::Vector2d sum_trailer_ext_world = Eigen::Vector2d::Zero();
  for (const auto& f : external_forces) {
    if (!isFiniteMatrix(f.point_in_body_m) || !isFiniteMatrix(f.force_world_n)) {
      return Result<DynamicsEvaluation>::Error(
          ErrorCode::kInvalidInputState,
          "Non-finite external point force in evaluateForwardDynamics");
    }
    if (f.body == RigidBodyId::kTrailer) {
      sum_trailer_ext_world += f.force_world_n;
    }
  }

  const Eigen::Vector4d Q = computeGeneralizedForce(
      q, external_forces, tractor_yaw_moment_nm, trailer_yaw_moment_nm);
  const auto qddot_res = forwardDynamics(q, qdot, Q);
  if (!qddot_res.ok()) {
    return Result<DynamicsEvaluation>::Error(qddot_res.status.code,
                                             qddot_res.status.message);
  }

  DynamicsEvaluation out;
  out.qddot = *qddot_res.value;
  out.generalized_force_Q = Q;
  out.kinetic_energy_j = kineticEnergy(q, qdot);

  const double psi1 = q(kIdxTractorYaw);
  const double psi2 = q(kIdxTrailerYaw);
  const Eigen::Matrix2d R1 = rotationMatrix2D(psi1);
  const Eigen::Matrix2d R2 = rotationMatrix2D(psi2);

  out.tractor_cg_accel_world_mps2 = out.qddot.head<2>();
  out.trailer_cg_accel_world_mps2 =
      hitch_.trailerCgJacobian(q) * out.qddot +
      hitch_.trailerCgAccelerationBias(q, qdot);

  out.tractor_cg_accel_body_mps2 =
      R1.transpose() * out.tractor_cg_accel_world_mps2;
  out.trailer_cg_accel_body_mps2 =
      R2.transpose() * out.trailer_cg_accel_world_mps2;

  // By Newton's 2nd law on trailer: m2 * a2 = F_{H, on trailer} + sum F_{2, ext}
  out.hitch_force_on_trailer_world_n =
      mass_.trailer_mass_kg * out.trailer_cg_accel_world_mps2 -
      sum_trailer_ext_world;
  out.hitch_force_on_trailer_tractor_frame_n =
      R1.transpose() * out.hitch_force_on_trailer_world_n;
  out.hitch_force_on_trailer_trailer_frame_n =
      R2.transpose() * out.hitch_force_on_trailer_world_n;

  return Result<DynamicsEvaluation>::Ok(out);
}

Result<DynamicsEvaluation> Planar4DofDynamics::evaluateAxleForwardDynamics(
    const GeneralizedCoordinates& q, const GeneralizedVelocity& qdot,
    const AxleGroupWheelForces& axle_forces) const {
  if (!isFinite(axle_forces.front_steer_rad) ||
      !isFiniteMatrix(axle_forces.tractor_front_wheel_n) ||
      !isFiniteMatrix(axle_forces.tractor_drive_wheel_n) ||
      !isFiniteMatrix(axle_forces.trailer_axle_wheel_n) ||
      !isFiniteMatrix(axle_forces.tractor_cg_ext_world_n) ||
      !isFiniteMatrix(axle_forces.trailer_cg_ext_world_n)) {
    return Result<DynamicsEvaluation>::Error(
        ErrorCode::kInvalidInputState,
        "Non-finite input in AxleGroupWheelForces");
  }
  const auto ext_forces = axleWheelForcesToExternalForces(q, axle_forces);
  return evaluateForwardDynamics(q, qdot, ext_forces,
                                 axle_forces.tractor_yaw_moment_nm,
                                 axle_forces.trailer_yaw_moment_nm);
}

Result<Planar4DofDynamics::StatePair> Planar4DofDynamics::stepRK4(
    double t_sec, double dt_sec, const GeneralizedCoordinates& q,
    const GeneralizedVelocity& qdot,
    const GeneralizedForceCallback& force_fn) const {
  if (!isFinite(t_sec) || !isFinite(dt_sec) || dt_sec <= 0.0 ||
      !isFiniteMatrix(q) || !isFiniteMatrix(qdot)) {
    return Result<StatePair>::Error(
        ErrorCode::kInvalidInputState,
        "Invalid time, non-positive dt, or non-finite state in stepRK4");
  }

  auto evalAccel = [&](double t, const GeneralizedCoordinates& qi,
                       const GeneralizedVelocity& qdi) {
    const Eigen::Vector4d Q = force_fn ? force_fn(t, qi, qdi)
                                       : Eigen::Vector4d::Zero();
    return forwardDynamics(qi, qdi, Q);
  };

  const auto a1 = evalAccel(t_sec, q, qdot);
  if (!a1.ok()) return Result<StatePair>::Error(a1.status.code, a1.status.message);
  const GeneralizedVelocity v1 = qdot;

  const GeneralizedCoordinates q2 = q + 0.5 * dt_sec * v1;
  const GeneralizedVelocity v2 = qdot + 0.5 * dt_sec * (*a1.value);
  const auto a2 = evalAccel(t_sec + 0.5 * dt_sec, q2, v2);
  if (!a2.ok()) return Result<StatePair>::Error(a2.status.code, a2.status.message);

  const GeneralizedCoordinates q3 = q + 0.5 * dt_sec * v2;
  const GeneralizedVelocity v3 = qdot + 0.5 * dt_sec * (*a2.value);
  const auto a3 = evalAccel(t_sec + 0.5 * dt_sec, q3, v3);
  if (!a3.ok()) return Result<StatePair>::Error(a3.status.code, a3.status.message);

  const GeneralizedCoordinates q4 = q + dt_sec * v3;
  const GeneralizedVelocity v4 = qdot + dt_sec * (*a3.value);
  const auto a4 = evalAccel(t_sec + dt_sec, q4, v4);
  if (!a4.ok()) return Result<StatePair>::Error(a4.status.code, a4.status.message);

  StatePair next;
  next.q = q + (dt_sec / 6.0) * (v1 + 2.0 * v2 + 2.0 * v3 + v4);
  next.qdot = qdot +
              (dt_sec / 6.0) *
                  ((*a1.value) + 2.0 * (*a2.value) + 2.0 * (*a3.value) + (*a4.value));
  return Result<StatePair>::Ok(next);
}

}  // namespace truck_dynamic_minco
