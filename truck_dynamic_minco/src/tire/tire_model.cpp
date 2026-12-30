#include "truck_dynamic_minco/tire/tire_model.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "truck_dynamic_minco/common/math_utils.hpp"

namespace truck_dynamic_minco {
namespace {

constexpr double kMinNormalLoadN = 1e-6;
constexpr double kMaxSlipAngleClampRad = 0.5 * kPi - 1e-3;

}  // namespace

Eigen::Vector2d computeWheelFrameVelocity(
    const Eigen::Vector2d& contact_vel_world_mps, double body_yaw_rad,
    double wheel_steer_rad) noexcept {
  return rotationMatrix2D(body_yaw_rad + wheel_steer_rad).transpose() *
         contact_vel_world_mps;
}

double computeStabilizedSlipAngle(const Eigen::Vector2d& vel_wheel_mps,
                                  double low_speed_vx_eps_mps) noexcept {
  const double vx_eff =
      std::max(std::abs(vel_wheel_mps.x()), std::max(low_speed_vx_eps_mps, 1e-6));
  return -std::atan2(vel_wheel_mps.y(), vx_eff);
}

TireEvalOutput LinearTireModel::evaluate(
    const TireEvalInput& input) const noexcept {
  TireEvalOutput out;
  const double fz = std::max(0.0, input.normal_load_n);
  const double mu = std::max(0.0, input.friction_mu);
  out.max_friction_force_n = mu * fz;
  out.exceeds_linear_region =
      std::abs(input.slip_angle_rad) > input.params.linear_slip_angle_limit_rad;

  if (fz <= kMinNormalLoadN || out.max_friction_force_n <= kMinNormalLoadN) {
    out.tire_unloaded = true;
    out.fx_n = 0.0;
    out.fy_n = 0.0;
    out.dfy_dalpha_n_per_rad = 0.0;
    out.friction_utilization =
        (std::abs(input.fx_command_n) > 0.0 ||
         std::abs(input.slip_angle_rad) > 0.0)
            ? std::numeric_limits<double>::infinity()
            : 0.0;
    out.friction_saturated = out.friction_utilization > 1.0;
    return out;
  }

  out.fx_n = input.fx_command_n;
  out.fy_n = input.params.cornering_stiffness_n_per_rad * input.slip_angle_rad;
  out.dfy_dalpha_n_per_rad = input.params.cornering_stiffness_n_per_rad;
  out.friction_utilization =
      std::hypot(out.fx_n, out.fy_n) / out.max_friction_force_n;
  out.friction_saturated = out.friction_utilization > 1.0;
  return out;
}

TireEvalOutput FialaTireModel::evaluate(
    const TireEvalInput& input) const noexcept {
  TireEvalOutput out;
  const double fz = std::max(0.0, input.normal_load_n);
  const double mu = std::max(0.0, input.friction_mu);
  const double f_max = mu * fz;
  out.max_friction_force_n = f_max;
  out.exceeds_linear_region =
      std::abs(input.slip_angle_rad) > input.params.linear_slip_angle_limit_rad;

  if (fz <= kMinNormalLoadN || f_max <= kMinNormalLoadN) {
    out.tire_unloaded = true;
    out.fx_n = 0.0;
    out.fy_n = 0.0;
    out.dfy_dalpha_n_per_rad = 0.0;
    out.friction_utilization =
        (std::abs(input.fx_command_n) > 0.0 ||
         std::abs(input.slip_angle_rad) > 0.0)
            ? std::numeric_limits<double>::infinity()
            : 0.0;
    out.friction_saturated = out.friction_utilization > 1.0;
    return out;
  }

  // Clamp longitudinal force to the friction circle radius mu * Fz.
  const bool fx_clipped = std::abs(input.fx_command_n) > f_max;
  out.fx_n = std::clamp(input.fx_command_n, -f_max, f_max);

  // Remaining lateral friction capacity from combined friction circle.
  const double fy_max_sq = std::max(0.0, f_max * f_max - out.fx_n * out.fx_n);
  const double fy_max = std::sqrt(fy_max_sq);

  if (fy_max <= kMinNormalLoadN) {
    out.fy_n = 0.0;
    out.dfy_dalpha_n_per_rad = 0.0;
    out.friction_utilization = std::abs(out.fx_n) / f_max;
    out.friction_saturated = true;
    return out;
  }

  const double c_alpha = input.params.cornering_stiffness_n_per_rad;
  const double alpha_clamped =
      std::clamp(input.slip_angle_rad, -kMaxSlipAngleClampRad,
                 kMaxSlipAngleClampRad);
  const double z = std::tan(alpha_clamped);
  const double abs_z = std::abs(z);
  const double z_sl = (3.0 * fy_max) / c_alpha;

  if (abs_z < z_sl) {
    const double ratio = (c_alpha * abs_z) / (3.0 * fy_max);
    // Fy(z) = C_alpha * z * (1 - ratio + (1/3) * ratio^2)
    out.fy_n = c_alpha * z * (1.0 - ratio + (1.0 / 3.0) * ratio * ratio);
    // dFy/dz = C_alpha * (1 - ratio)^2, dFy/dalpha = (dFy/dz) / cos^2(alpha)
    const double cos_a = std::cos(alpha_clamped);
    const double one_minus_r = 1.0 - ratio;
    const double dfy_dz = c_alpha * one_minus_r * one_minus_r;
    out.dfy_dalpha_n_per_rad =
        (std::abs(input.slip_angle_rad) <= kMaxSlipAngleClampRad)
            ? (dfy_dz / (cos_a * cos_a))
            : 0.0;
    out.friction_saturated = fx_clipped;
  } else {
    out.fy_n = (z >= 0.0 ? 1.0 : -1.0) * fy_max;
    out.dfy_dalpha_n_per_rad = 0.0;
    out.friction_saturated = true;
  }

  out.friction_utilization = std::hypot(out.fx_n, out.fy_n) / f_max;
  return out;
}

std::unique_ptr<TireModel> createTireModel(TireModelType type) {
  switch (type) {
    case TireModelType::kLinear:
      return std::make_unique<LinearTireModel>();
    case TireModelType::kFialaNonlinear:
      return std::make_unique<FialaTireModel>();
  }
  return std::make_unique<LinearTireModel>();
}

}  // namespace truck_dynamic_minco
