#include "truck_dynamic_minco/vehicle_model/articulated_truck_model.hpp"

#include <algorithm>
#include <cmath>

#include "truck_dynamic_minco/common/math_utils.hpp"

namespace truck_dynamic_minco {
namespace {

constexpr double kLoadTransferConvTolN = 1e-6;

}  // namespace

ArticulatedTruckModel::ArticulatedTruckModel(const VehicleParameters& params,
                                             TruckModelOptions options)
    : params_(params),
      options_(options),
      dynamics_(params),
      load_transfer_(params),
      steering_actuator_(params.actuators.steering),
      longitudinal_actuator_(params.actuators.longitudinal, params.tires),
      tire_model_(createTireModel(options.tire_model_type)) {}

Result<TruckDynamicsSnapshot> ArticulatedTruckModel::evaluate(
    const ExtendedTruckState& state,
    const TruckControlCommand& cmd) const noexcept {
  if (!isFiniteMatrix(state.q) || !isFiniteMatrix(state.qdot) ||
      !isFinite(state.steering_actual_rad) ||
      !isFinite(state.longitudinal_force_actual_n) || !isFinite(state.time_sec) ||
      !isFinite(cmd.steering_command_rad) ||
      !isFinite(cmd.longitudinal_force_command_n)) {
    return Result<TruckDynamicsSnapshot>::Error(
        ErrorCode::kInvalidInputState,
        "Non-finite state or command in ArticulatedTruckModel::evaluate");
  }

  const double mu = cmd.road_friction_mu_override.value_or(
      params_.road.friction_estimate);
  if (!isFinite(mu) || mu <= 0.0) {
    return Result<TruckDynamicsSnapshot>::Error(
        ErrorCode::kInvalidVehicleParameter,
        "Road friction coefficient mu must be finite and > 0");
  }

  TruckDynamicsSnapshot snap;
  snap.state = state;
  snap.vehicle_parameter_id = params_.parameter_set_id;
  snap.tire_model_name = tire_model_->name();

  const double psi1 = state.q(kIdxTractorYaw);
  const double psi2 = state.q(kIdxTrailerYaw);
  const double delta = state.steering_actual_rad;
  const double v_eps = params_.tires.low_speed_vx_eps_mps;

  // Steering actuator instantaneous derivative.
  snap.steering_actuator =
      steering_actuator_.evaluateDerivative(delta, cmd.steering_command_rad);

  // Longitudinal axle-group allocation from actual applied total longitudinal force.
  snap.longitudinal_allocation =
      longitudinal_actuator_.allocateToAxles(state.longitudinal_force_actual_n);

  // Axle contact point velocities and slip angles (purely kinematic functions of q, qdot, delta).
  const auto& hitch = dynamics_.hitch();
  snap.tractor_front.contact_velocity_world_mps =
      hitch.tractorFrontAxleJacobian(state.q) * state.qdot;
  snap.tractor_front.contact_velocity_wheel_mps = computeWheelFrameVelocity(
      snap.tractor_front.contact_velocity_world_mps, psi1, delta);
  snap.tractor_front.slip_angle_rad = computeStabilizedSlipAngle(
      snap.tractor_front.contact_velocity_wheel_mps, v_eps);

  snap.tractor_drive.contact_velocity_world_mps =
      hitch.tractorDriveAxleJacobian(state.q) * state.qdot;
  snap.tractor_drive.contact_velocity_wheel_mps = computeWheelFrameVelocity(
      snap.tractor_drive.contact_velocity_world_mps, psi1, 0.0);
  snap.tractor_drive.slip_angle_rad = computeStabilizedSlipAngle(
      snap.tractor_drive.contact_velocity_wheel_mps, v_eps);

  snap.trailer_axle.contact_velocity_world_mps =
      hitch.trailerAxleGroupJacobian(state.q) * state.qdot;
  snap.trailer_axle.contact_velocity_wheel_mps = computeWheelFrameVelocity(
      snap.trailer_axle.contact_velocity_world_mps, psi2, 0.0);
  snap.trailer_axle.slip_angle_rad = computeStabilizedSlipAngle(
      snap.trailer_axle.contact_velocity_wheel_mps, v_eps);

  // Fixed-point loop to make quasi-static normal load transfer self-consistent with accelerations.
  double ax1 = 0.0;
  double ay1 = 0.0;
  double ax2 = 0.0;
  double ay2 = 0.0;
  const int max_iters =
      options_.enable_quasi_static_load_transfer
          ? std::max(1, options_.load_transfer_fixed_point_iters)
          : 1;

  VehicleNormalLoadReport load_rep = load_transfer_.compute(0.0, 0.0, 0.0, 0.0);
  DynamicsEvaluation rigid_eval;

  for (int iter = 0; iter < max_iters; ++iter) {
    const VehicleNormalLoadReport prev_load = load_rep;
    load_rep = options_.enable_quasi_static_load_transfer
                   ? load_transfer_.compute(ax1, ay1, ax2, ay2)
                   : load_transfer_.compute(0.0, 0.0, 0.0, 0.0);

    const double rr_front =
        options_.enable_rolling_resistance
            ? LongitudinalActuatorModel::rollingResistanceForce(
                  params_.tires.tractor_front.rolling_resistance_coeff,
                  load_rep.tractor_front.total_normal_load_n,
                  snap.tractor_front.contact_velocity_wheel_mps.x(), v_eps)
            : 0.0;
    const double rr_drive =
        options_.enable_rolling_resistance
            ? LongitudinalActuatorModel::rollingResistanceForce(
                  params_.tires.tractor_drive_group.rolling_resistance_coeff,
                  load_rep.tractor_drive.total_normal_load_n,
                  snap.tractor_drive.contact_velocity_wheel_mps.x(), v_eps)
            : 0.0;
    const double rr_trailer =
        options_.enable_rolling_resistance
            ? LongitudinalActuatorModel::rollingResistanceForce(
                  params_.tires.trailer_axle_group.rolling_resistance_coeff,
                  load_rep.trailer_axle.total_normal_load_n,
                  snap.trailer_axle.contact_velocity_wheel_mps.x(), v_eps)
            : 0.0;

    snap.tractor_front.tire = tire_model_->evaluate(TireEvalInput{
        snap.tractor_front.slip_angle_rad,
        snap.longitudinal_allocation.tractor_front_fx_n + rr_front,
        load_rep.tractor_front.total_normal_load_n, mu,
        params_.tires.tractor_front});

    snap.tractor_drive.tire = tire_model_->evaluate(TireEvalInput{
        snap.tractor_drive.slip_angle_rad,
        snap.longitudinal_allocation.tractor_drive_fx_n + rr_drive,
        load_rep.tractor_drive.total_normal_load_n, mu,
        params_.tires.tractor_drive_group});

    snap.trailer_axle.tire = tire_model_->evaluate(TireEvalInput{
        snap.trailer_axle.slip_angle_rad,
        snap.longitudinal_allocation.trailer_axle_fx_n + rr_trailer,
        load_rep.trailer_axle.total_normal_load_n, mu,
        params_.tires.trailer_axle_group});

    AxleGroupWheelForces wf;
    wf.front_steer_rad = delta;
    wf.tractor_front_wheel_n =
        Eigen::Vector2d(snap.tractor_front.tire.fx_n, snap.tractor_front.tire.fy_n);
    wf.tractor_drive_wheel_n =
        Eigen::Vector2d(snap.tractor_drive.tire.fx_n, snap.tractor_drive.tire.fy_n);
    wf.trailer_axle_wheel_n =
        Eigen::Vector2d(snap.trailer_axle.tire.fx_n, snap.trailer_axle.tire.fy_n);

    const auto dyn_res =
        dynamics_.evaluateAxleForwardDynamics(state.q, state.qdot, wf);
    if (!dyn_res.ok()) {
      return Result<TruckDynamicsSnapshot>::Error(dyn_res.status.code,
                                                  dyn_res.status.message);
    }
    rigid_eval = *dyn_res.value;

    ax1 = rigid_eval.tractor_cg_accel_body_mps2.x();
    ay1 = rigid_eval.tractor_cg_accel_body_mps2.y();
    ax2 = rigid_eval.trailer_cg_accel_body_mps2.x();
    ay2 = rigid_eval.trailer_cg_accel_body_mps2.y();

    if (iter > 0) {
      const double max_dfz = std::max({
          std::abs(load_rep.tractor_front.total_normal_load_n -
                   prev_load.tractor_front.total_normal_load_n),
          std::abs(load_rep.tractor_drive.total_normal_load_n -
                   prev_load.tractor_drive.total_normal_load_n),
          std::abs(load_rep.trailer_axle.total_normal_load_n -
                   prev_load.trailer_axle.total_normal_load_n),
      });
      if (max_dfz < kLoadTransferConvTolN) {
        break;
      }
    }
  }

  // Final load report synchronized with converged accelerations.
  if (options_.enable_quasi_static_load_transfer) {
    load_rep = load_transfer_.compute(ax1, ay1, ax2, ay2);
  }

  snap.rigid_body = rigid_eval;
  snap.load_report = load_rep;
  snap.tractor_front.normal_load = load_rep.tractor_front;
  snap.tractor_drive.normal_load = load_rep.tractor_drive;
  snap.trailer_axle.normal_load = load_rep.trailer_axle;

  // Body velocities and sideslip angles.
  snap.tractor_body_vel_mps = hitch.tractorBodyVelocity(state.q, state.qdot);
  snap.trailer_body_vel_mps = hitch.trailerBodyVelocity(state.q, state.qdot);
  snap.tractor_sideslip_rad = std::atan2(
      snap.tractor_body_vel_mps.y(),
      std::max(std::abs(snap.tractor_body_vel_mps.x()), v_eps));
  snap.trailer_sideslip_rad = std::atan2(
      snap.trailer_body_vel_mps.y(),
      std::max(std::abs(snap.trailer_body_vel_mps.x()), v_eps));

  // Articulation observables.
  snap.articulation_angle_raw_rad = HitchKinematics::articulationAngleRaw(state.q);
  snap.articulation_angle_wrapped_rad =
      HitchKinematics::articulationAngleWrapped(state.q);
  snap.articulation_rate_radps = HitchKinematics::articulationRate(state.qdot);

  // Aggregate constraint-screening metrics.
  snap.max_tire_friction_utilization =
      std::max({snap.tractor_front.tire.friction_utilization,
                snap.tractor_drive.tire.friction_utilization,
                snap.trailer_axle.tire.friction_utilization});
  snap.min_axle_normal_load_n = load_rep.min_axle_normal_load_n;
  snap.min_wheel_normal_load_n = load_rep.min_wheel_normal_load_n;
  snap.max_abs_load_transfer_ratio = load_rep.max_abs_load_transfer_ratio;
  snap.any_tire_saturated = snap.tractor_front.tire.friction_saturated ||
                            snap.tractor_drive.tire.friction_saturated ||
                            snap.trailer_axle.tire.friction_saturated;
  snap.any_tire_exceeds_linear_region =
      snap.tractor_front.tire.exceeds_linear_region ||
      snap.tractor_drive.tire.exceeds_linear_region ||
      snap.trailer_axle.tire.exceeds_linear_region;
  snap.any_wheel_unloaded = load_rep.any_wheel_unloaded;

  return Result<TruckDynamicsSnapshot>::Ok(snap);
}

Result<ExtendedTruckState> ArticulatedTruckModel::stepRK4(
    const ExtendedTruckState& state, const TruckControlCommand& cmd,
    double dt_s) const noexcept {
  if (!isFinite(dt_s) || dt_s <= 0.0) {
    return Result<ExtendedTruckState>::Error(
        ErrorCode::kInvalidInputState,
        "dt_s must be finite and > 0 in ArticulatedTruckModel::stepRK4");
  }

  // Advance rate-limited longitudinal actuator force across the sub-steps.
  const double fx_mid = longitudinal_actuator_.stepTotalForce(
      state.longitudinal_force_actual_n, cmd.longitudinal_force_command_n,
      0.5 * dt_s);
  const double fx_end = longitudinal_actuator_.stepTotalForce(
      state.longitudinal_force_actual_n, cmd.longitudinal_force_command_n, dt_s);

  const auto k1 = evaluate(state, cmd);
  if (!k1.ok()) {
    return Result<ExtendedTruckState>::Error(k1.status.code, k1.status.message);
  }

  ExtendedTruckState s2 = state;
  s2.time_sec = state.time_sec + 0.5 * dt_s;
  s2.q = state.q + 0.5 * dt_s * state.qdot;
  s2.qdot = state.qdot + 0.5 * dt_s * k1.value->rigid_body.qddot;
  s2.steering_actual_rad = std::clamp(
      state.steering_actual_rad +
          0.5 * dt_s * k1.value->steering_actuator.steer_rate_radps,
      -params_.actuators.steering.max_steer_angle_rad,
      params_.actuators.steering.max_steer_angle_rad);
  s2.longitudinal_force_actual_n = fx_mid;
  const auto k2 = evaluate(s2, cmd);
  if (!k2.ok()) {
    return Result<ExtendedTruckState>::Error(k2.status.code, k2.status.message);
  }

  ExtendedTruckState s3 = state;
  s3.time_sec = state.time_sec + 0.5 * dt_s;
  s3.q = state.q + 0.5 * dt_s * s2.qdot;
  s3.qdot = state.qdot + 0.5 * dt_s * k2.value->rigid_body.qddot;
  s3.steering_actual_rad = std::clamp(
      state.steering_actual_rad +
          0.5 * dt_s * k2.value->steering_actuator.steer_rate_radps,
      -params_.actuators.steering.max_steer_angle_rad,
      params_.actuators.steering.max_steer_angle_rad);
  s3.longitudinal_force_actual_n = fx_mid;
  const auto k3 = evaluate(s3, cmd);
  if (!k3.ok()) {
    return Result<ExtendedTruckState>::Error(k3.status.code, k3.status.message);
  }

  ExtendedTruckState s4 = state;
  s4.time_sec = state.time_sec + dt_s;
  s4.q = state.q + dt_s * s3.qdot;
  s4.qdot = state.qdot + dt_s * k3.value->rigid_body.qddot;
  s4.steering_actual_rad = std::clamp(
      state.steering_actual_rad +
          dt_s * k3.value->steering_actuator.steer_rate_radps,
      -params_.actuators.steering.max_steer_angle_rad,
      params_.actuators.steering.max_steer_angle_rad);
  s4.longitudinal_force_actual_n = fx_end;
  const auto k4 = evaluate(s4, cmd);
  if (!k4.ok()) {
    return Result<ExtendedTruckState>::Error(k4.status.code, k4.status.message);
  }

  ExtendedTruckState next;
  next.time_sec = state.time_sec + dt_s;
  next.q = state.q +
           (dt_s / 6.0) * (state.qdot + 2.0 * s2.qdot + 2.0 * s3.qdot + s4.qdot);
  next.qdot = state.qdot +
              (dt_s / 6.0) *
                  (k1.value->rigid_body.qddot + 2.0 * k2.value->rigid_body.qddot +
                   2.0 * k3.value->rigid_body.qddot + k4.value->rigid_body.qddot);
  const double next_delta =
      state.steering_actual_rad +
      (dt_s / 6.0) * (k1.value->steering_actuator.steer_rate_radps +
                      2.0 * k2.value->steering_actuator.steer_rate_radps +
                      2.0 * k3.value->steering_actuator.steer_rate_radps +
                      k4.value->steering_actuator.steer_rate_radps);
  next.steering_actual_rad =
      std::clamp(next_delta, -params_.actuators.steering.max_steer_angle_rad,
                 params_.actuators.steering.max_steer_angle_rad);
  next.longitudinal_force_actual_n = fx_end;
  return Result<ExtendedTruckState>::Ok(next);
}

}  // namespace truck_dynamic_minco
