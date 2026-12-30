#include "truck_dynamic_minco/actuator/actuator_model.hpp"

#include <algorithm>
#include <cmath>

namespace truck_dynamic_minco {

SteeringActuatorModel::SteeringActuatorModel(
    const SteeringActuatorParameters& params)
    : params_(params) {}

SteeringActuatorOutput SteeringActuatorModel::evaluateDerivative(
    double steering_actual_rad, double steering_command_rad) const noexcept {
  SteeringActuatorOutput out;
  const double cmd_lim =
      std::min(params_.max_steer_command_rad, params_.max_steer_angle_rad);
  out.command_saturated = std::abs(steering_command_rad) > cmd_lim;
  out.clamped_command_rad =
      std::clamp(steering_command_rad, -cmd_lim, cmd_lim);

  const double raw_rate =
      (out.clamped_command_rad - steering_actual_rad) / params_.time_constant_s;
  out.rate_saturated = std::abs(raw_rate) > params_.max_steer_rate_radps;
  double rate = std::clamp(raw_rate, -params_.max_steer_rate_radps,
                           params_.max_steer_rate_radps);

  // Enforce hard steering angle limits without pushing further out of bounds.
  if (steering_actual_rad >= params_.max_steer_angle_rad && rate > 0.0) {
    rate = 0.0;
    out.angle_saturated = true;
  } else if (steering_actual_rad <= -params_.max_steer_angle_rad &&
             rate < 0.0) {
    rate = 0.0;
    out.angle_saturated = true;
  } else {
    out.angle_saturated =
        std::abs(steering_actual_rad) >= params_.max_steer_angle_rad;
  }

  out.steer_rate_radps = rate;
  return out;
}

double SteeringActuatorModel::analyticalUnsaturatedStepResponse(
    double initial_steering_rad, double steering_command_rad,
    double elapsed_time_s) const noexcept {
  const double cmd_lim =
      std::min(params_.max_steer_command_rad, params_.max_steer_angle_rad);
  const double cmd = std::clamp(steering_command_rad, -cmd_lim, cmd_lim);
  const double t = std::max(0.0, elapsed_time_s);
  return cmd + (initial_steering_rad - cmd) * std::exp(-t / params_.time_constant_s);
}

double SteeringActuatorModel::stepDiscrete(double steering_actual_rad,
                                           double steering_command_rad,
                                           double dt_s) const noexcept {
  if (dt_s <= 0.0) {
    return std::clamp(steering_actual_rad, -params_.max_steer_angle_rad,
                      params_.max_steer_angle_rad);
  }
  const double cmd_lim =
      std::min(params_.max_steer_command_rad, params_.max_steer_angle_rad);
  const double cmd = std::clamp(steering_command_rad, -cmd_lim, cmd_lim);

  // If peak first-order rate at step start stays within rate limit, exact exponential holds across dt.
  const double initial_rate = (cmd - steering_actual_rad) / params_.time_constant_s;
  double next_delta = 0.0;
  if (std::abs(initial_rate) <= params_.max_steer_rate_radps) {
    next_delta = cmd + (steering_actual_rad - cmd) *
                           std::exp(-dt_s / params_.time_constant_s);
  } else {
    const double dir = (initial_rate > 0.0) ? 1.0 : -1.0;
    const double max_step = params_.max_steer_rate_radps * dt_s;
    const double linear_next = steering_actual_rad + dir * max_step;
    // Prevent overshoot past command within a large step.
    if ((dir > 0.0 && linear_next > cmd) || (dir < 0.0 && linear_next < cmd)) {
      next_delta = cmd;
    } else {
      next_delta = linear_next;
    }
  }
  return std::clamp(next_delta, -params_.max_steer_angle_rad,
                    params_.max_steer_angle_rad);
}

double SteeringActuatorModel::steeringWheelToFrontWheel(
    double steering_wheel_rad) const noexcept {
  return steering_wheel_rad / params_.steering_ratio;
}

double SteeringActuatorModel::frontWheelToSteeringWheel(
    double front_wheel_rad) const noexcept {
  return front_wheel_rad * params_.steering_ratio;
}

LongitudinalActuatorModel::LongitudinalActuatorModel(
    const LongitudinalActuatorParameters& lon_params,
    const TireParameters& tire_params)
    : lon_params_(lon_params), tire_params_(tire_params) {}

double LongitudinalActuatorModel::stepTotalForce(
    double current_force_n, double command_force_n, double dt_s,
    bool* force_saturated, bool* rate_saturated) const noexcept {
  const double clamped_cmd =
      std::clamp(command_force_n, -lon_params_.max_total_brake_force_n,
                 lon_params_.max_total_drive_force_n);
  const bool f_sat = (clamped_cmd != command_force_n);
  if (force_saturated) *force_saturated = f_sat;

  if (dt_s <= 0.0) {
    if (rate_saturated) *rate_saturated = false;
    return std::clamp(current_force_n, -lon_params_.max_total_brake_force_n,
                      lon_params_.max_total_drive_force_n);
  }

  const double max_df = lon_params_.max_force_rate_nps * dt_s;
  const double df = clamped_cmd - current_force_n;
  const bool r_sat = std::abs(df) > max_df;
  if (rate_saturated) *rate_saturated = r_sat;

  const double applied = current_force_n + std::clamp(df, -max_df, max_df);
  return std::clamp(applied, -lon_params_.max_total_brake_force_n,
                    lon_params_.max_total_drive_force_n);
}

AxleLongitudinalForceAllocation LongitudinalActuatorModel::allocateToAxles(
    double total_force_n) const noexcept {
  AxleLongitudinalForceAllocation alloc;
  const double clamped_total =
      std::clamp(total_force_n, -lon_params_.max_total_brake_force_n,
                 lon_params_.max_total_drive_force_n);
  alloc.force_saturated = (clamped_total != total_force_n);

  if (clamped_total >= 0.0) {
    // Propulsion routed to tractor drive axle group only.
    const double max_drive = tire_params_.tractor_drive_group.max_drive_force_n;
    alloc.tractor_front_fx_n = 0.0;
    alloc.tractor_drive_fx_n = std::min(clamped_total, max_drive);
    alloc.trailer_axle_fx_n = 0.0;
    if (alloc.tractor_drive_fx_n < clamped_total) {
      alloc.force_saturated = true;
    }
  } else {
    // Braking distributed across all three axle groups, respecting per-axle brake limits.
    const double brake_mag = -clamped_total;
    const double f_front =
        std::min(brake_mag * lon_params_.brake_dist_tractor_front,
                 tire_params_.tractor_front.max_brake_force_n);
    const double f_drive =
        std::min(brake_mag * lon_params_.brake_dist_tractor_drive,
                 tire_params_.tractor_drive_group.max_brake_force_n);
    const double f_trailer =
        std::min(brake_mag * lon_params_.brake_dist_trailer_axle,
                 tire_params_.trailer_axle_group.max_brake_force_n);
    alloc.tractor_front_fx_n = -f_front;
    alloc.tractor_drive_fx_n = -f_drive;
    alloc.trailer_axle_fx_n = -f_trailer;
    if (f_front + f_drive + f_trailer + 1e-6 < brake_mag) {
      alloc.force_saturated = true;
    }
  }

  alloc.total_applied_force_n =
      alloc.tractor_front_fx_n + alloc.tractor_drive_fx_n +
      alloc.trailer_axle_fx_n;
  return alloc;
}

double LongitudinalActuatorModel::rollingResistanceForce(
    double rolling_resistance_coeff, double normal_load_n, double vx_wheel_mps,
    double low_speed_vx_eps_mps) noexcept {
  if (normal_load_n <= 0.0 || rolling_resistance_coeff <= 0.0) {
    return 0.0;
  }
  const double scale = std::max(low_speed_vx_eps_mps, 1e-3);
  return -rolling_resistance_coeff * normal_load_n *
         std::tanh(vx_wheel_mps / scale);
}

}  // namespace truck_dynamic_minco
