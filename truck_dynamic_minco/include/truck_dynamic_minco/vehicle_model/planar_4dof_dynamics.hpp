#pragma once

#include <Eigen/Core>
#include <functional>
#include <vector>

#include "truck_dynamic_minco/common/error_code.hpp"
#include "truck_dynamic_minco/common/types.hpp"
#include "truck_dynamic_minco/hitch/hitch_kinematics.hpp"

namespace truck_dynamic_minco {

enum class RigidBodyId {
  kTractor = 0,
  kTrailer = 1,
};

// External planar force applied at a body-fixed point on tractor or trailer.
struct ExternalPointForce {
  RigidBodyId body{RigidBodyId::kTractor};
  // Application point in the parent body's CG frame (+x forward, +y left) [m].
  Eigen::Vector2d point_in_body_m{Eigen::Vector2d::Zero()};
  // Force vector expressed in world frame [N].
  Eigen::Vector2d force_world_n{Eigen::Vector2d::Zero()};
};

// Structured tire forces for the three standard axle groups in their local wheel frames.
struct AxleGroupWheelForces {
  // Equivalent front-wheel steering angle delta [rad], left positive.
  double front_steer_rad{0.0};
  // Forces in each wheel frame: (+x along wheel heading, +y left of wheel heading) [N].
  Eigen::Vector2d tractor_front_wheel_n{Eigen::Vector2d::Zero()};
  Eigen::Vector2d tractor_drive_wheel_n{Eigen::Vector2d::Zero()};
  Eigen::Vector2d trailer_axle_wheel_n{Eigen::Vector2d::Zero()};
  // Optional external forces at CG (e.g., aerodynamic drag, road grade) in world frame [N].
  Eigen::Vector2d tractor_cg_ext_world_n{Eigen::Vector2d::Zero()};
  Eigen::Vector2d trailer_cg_ext_world_n{Eigen::Vector2d::Zero()};
  // Optional pure external yaw moments [N*m].
  double tractor_yaw_moment_nm{0.0};
  double trailer_yaw_moment_nm{0.0};
};

// Complete result of evaluating 4-DOF forward dynamics.
struct DynamicsEvaluation {
  GeneralizedAcceleration qddot{GeneralizedAcceleration::Zero()};
  Eigen::Vector4d generalized_force_Q{Eigen::Vector4d::Zero()};

  Eigen::Vector2d tractor_cg_accel_world_mps2{Eigen::Vector2d::Zero()};
  Eigen::Vector2d trailer_cg_accel_world_mps2{Eigen::Vector2d::Zero()};
  Eigen::Vector2d tractor_cg_accel_body_mps2{Eigen::Vector2d::Zero()};
  Eigen::Vector2d trailer_cg_accel_body_mps2{Eigen::Vector2d::Zero()};

  // Internal fifth-wheel constraint force exerted BY tractor ON trailer [N].
  Eigen::Vector2d hitch_force_on_trailer_world_n{Eigen::Vector2d::Zero()};
  Eigen::Vector2d hitch_force_on_trailer_tractor_frame_n{Eigen::Vector2d::Zero()};
  Eigen::Vector2d hitch_force_on_trailer_trailer_frame_n{Eigen::Vector2d::Zero()};

  double kinetic_energy_j{0.0};
};

// 4-DOF planar Lagrangian dynamics for a single-articulated tractor-semitrailer (WP0.3).
// Implements M(q) * qddot + h(q, qdot) = Q(q, qdot, u) with fifth-wheel constraint elimination
// per docs/truck_dynamic_minco/01_VEHICLE_MODEL_SPEC.md §5.
class Planar4DofDynamics {
 public:
  Planar4DofDynamics(const VehicleGeometry& geometry,
                     const VehicleMassProperties& mass_properties);
  explicit Planar4DofDynamics(const VehicleParameters& params);

  const VehicleGeometry& geometry() const noexcept { return hitch_.geometry(); }
  const VehicleMassProperties& massProperties() const noexcept { return mass_; }
  const HitchKinematics& hitch() const noexcept { return hitch_; }

  // Symmetric positive-definite 4x4 mass matrix M(q).
  Eigen::Matrix4d massMatrix(const GeneralizedCoordinates& q) const noexcept;

  // Coriolis and centrifugal vector h(q, qdot) = m2 * J_{p2}(q)^T * (dJ_{p2}/dt * qdot).
  Eigen::Vector4d coriolisVector(
      const GeneralizedCoordinates& q,
      const GeneralizedVelocity& qdot) const noexcept;

  // Total planar kinetic energy T = 0.5 * qdot^T * M(q) * qdot [J].
  double kineticEnergy(const GeneralizedCoordinates& q,
                       const GeneralizedVelocity& qdot) const noexcept;

  // Rotate a force from wheel frame (oriented at body_yaw + wheel_steer) into world frame.
  static Eigen::Vector2d wheelForceToWorld(
      double body_yaw_rad, double wheel_steer_rad,
      const Eigen::Vector2d& force_wheel_n) noexcept;

  // Generalized force contribution Q_i = J_i(q)^T * F_world for one contact point force.
  Eigen::Vector4d contactPointGeneralizedForce(
      const GeneralizedCoordinates& q,
      const ExternalPointForce& ext_force) const noexcept;

  // Sum generalized forces from arbitrary external point forces and pure yaw moments.
  Eigen::Vector4d computeGeneralizedForce(
      const GeneralizedCoordinates& q,
      const std::vector<ExternalPointForce>& external_forces,
      double tractor_yaw_moment_nm = 0.0,
      double trailer_yaw_moment_nm = 0.0) const noexcept;

  // Convert structured 3-axle-group wheel forces into external point forces.
  std::vector<ExternalPointForce> axleWheelForcesToExternalForces(
      const GeneralizedCoordinates& q,
      const AxleGroupWheelForces& axle_forces) const;

  // Sum generalized forces directly from structured 3-axle-group wheel forces.
  Eigen::Vector4d computeAxleGeneralizedForce(
      const GeneralizedCoordinates& q,
      const AxleGroupWheelForces& axle_forces) const;

  // Inverse dynamics: Q = M(q) * qddot + h(q, qdot).
  Eigen::Vector4d inverseDynamics(
      const GeneralizedCoordinates& q, const GeneralizedVelocity& qdot,
      const GeneralizedAcceleration& qddot) const noexcept;

  // Forward dynamics: solve M(q) * qddot = Q - h(q, qdot) via LDLT.
  Result<GeneralizedAcceleration> forwardDynamics(
      const GeneralizedCoordinates& q, const GeneralizedVelocity& qdot,
      const Eigen::Vector4d& generalized_force_Q) const noexcept;

  // Full forward dynamics evaluation including CG accelerations, kinetic energy,
  // and fifth-wheel internal constraint force F_H (exerted by tractor on trailer).
  Result<DynamicsEvaluation> evaluateForwardDynamics(
      const GeneralizedCoordinates& q, const GeneralizedVelocity& qdot,
      const std::vector<ExternalPointForce>& external_forces,
      double tractor_yaw_moment_nm = 0.0,
      double trailer_yaw_moment_nm = 0.0) const noexcept;

  // Convenience overload using structured 3-axle-group wheel forces.
  Result<DynamicsEvaluation> evaluateAxleForwardDynamics(
      const GeneralizedCoordinates& q, const GeneralizedVelocity& qdot,
      const AxleGroupWheelForces& axle_forces) const;

  // Single 4th-order Runge-Kutta integration step for (q, qdot) given a generalized-force callback.
  using GeneralizedForceCallback = std::function<Eigen::Vector4d(
      double /*t_sec*/, const GeneralizedCoordinates& /*q*/,
      const GeneralizedVelocity& /*qdot*/)>;

  struct StatePair {
    GeneralizedCoordinates q{GeneralizedCoordinates::Zero()};
    GeneralizedVelocity qdot{GeneralizedVelocity::Zero()};
  };

  Result<StatePair> stepRK4(
      double t_sec, double dt_sec, const GeneralizedCoordinates& q,
      const GeneralizedVelocity& qdot,
      const GeneralizedForceCallback& force_fn) const;

 private:
  HitchKinematics hitch_;
  VehicleMassProperties mass_;
};

}  // namespace truck_dynamic_minco
