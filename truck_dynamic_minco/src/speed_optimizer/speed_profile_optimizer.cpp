#include "truck_dynamic_minco/speed_optimizer/speed_profile_optimizer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "truck_dynamic_minco/common/math_utils.hpp"

namespace truck_dynamic_minco {
namespace {

constexpr double kMinSpeedForTimeEps = 0.05;
constexpr double kBoundarySpeedTolMps = 0.15;

}  // namespace

SpeedProfileOptimizer::SpeedProfileOptimizer(const VehicleParameters& params)
    : params_(params) {}

Result<SpeedProfileResult> SpeedProfileOptimizer::optimize(
    const std::vector<GeometricPathSample>& path,
    const SpeedProfileConfig& config) const {
  if (path.size() < 2) {
    return Result<SpeedProfileResult>::Error(
        ErrorCode::kNoGeometricPath,
        "SpeedProfileOptimizer requires at least 2 geometric path samples");
  }
  if (!isFinite(config.road_speed_limit_mps) || config.road_speed_limit_mps <= 0.0 ||
      !isFinite(config.start_speed_mps) || config.start_speed_mps < 0.0 ||
      !isFinite(config.max_accel_mps2) || config.max_accel_mps2 <= 0.0 ||
      !isFinite(config.max_decel_mps2) || config.max_decel_mps2 <= 0.0 ||
      !isFinite(config.max_jerk_mps3) || config.max_jerk_mps3 <= 0.0 ||
      !isFinite(config.max_lateral_accel_mps2) || config.max_lateral_accel_mps2 <= 0.0 ||
      !isFinite(config.max_yaw_rate_radps) || config.max_yaw_rate_radps <= 0.0) {
    return Result<SpeedProfileResult>::Error(
        ErrorCode::kInvalidInputState, "Invalid SpeedProfileConfig parameters");
  }

  const std::size_t n = path.size();
  if (!config.per_sample_speed_limit_mps.empty() &&
      config.per_sample_speed_limit_mps.size() != n) {
    return Result<SpeedProfileResult>::Error(
        ErrorCode::kInvalidInputState,
        "per_sample_speed_limit_mps size mismatch");
  }
  if (!config.local_speed_scale.empty() && config.local_speed_scale.size() != n) {
    return Result<SpeedProfileResult>::Error(ErrorCode::kInvalidInputState,
                                             "local_speed_scale size mismatch");
  }

  const double mu =
      config.road_friction_mu_override.value_or(params_.road.friction_estimate);
  if (!isFinite(mu) || mu <= 0.0) {
    return Result<SpeedProfileResult>::Error(
        ErrorCode::kInvalidVehicleParameter, "Road friction mu must be > 0");
  }

  const double total_mass = params_.mass_properties.tractor_mass_kg +
                            params_.mass_properties.trailer_mass_kg;
  const double a_fric_total =
      std::max(0.1, config.friction_budget_ratio * mu * kStandardGravityMps2);
  const double ay_budget = std::min(
      config.max_lateral_accel_mps2,
      std::max(0.1, config.lateral_friction_ratio * mu * kStandardGravityMps2));

  const double a_acc_cap = std::min(
      config.max_accel_mps2,
      params_.actuators.longitudinal.max_total_drive_force_n / total_mass);
  const double a_dec_cap = std::min(
      {config.max_decel_mps2,
       params_.actuators.longitudinal.max_total_brake_force_n / total_mass,
       a_fric_total});

  // 1. Construct pointwise upper speed envelope v_cap(s_k).
  std::vector<double> v_cap(n, config.road_speed_limit_mps);
  std::vector<double> w_cap(n, 0.0);
  const double L1 = params_.geometry.tractor_wheelbase_m;
  const double steer_rate_budget =
      0.75 * params_.actuators.steering.max_steer_rate_radps;

  for (std::size_t k = 0; k < n; ++k) {
    double vk = config.road_speed_limit_mps;
    if (!config.per_sample_speed_limit_mps.empty()) {
      vk = std::min(vk, config.per_sample_speed_limit_mps[k]);
    }
    const double abs_kap = std::abs(path[k].curvature_inv_m);
    if (abs_kap > 1e-6) {
      const double v_lat = std::sqrt(ay_budget / abs_kap);
      const double v_yaw = config.max_yaw_rate_radps / abs_kap;
      vk = std::min({vk, v_lat, v_yaw});
    }
    const double abs_dkap = std::abs(path[k].dkappa_ds_inv_m2);
    if (abs_dkap > 1e-6) {
      // Approximate steering rate limit: delta_dot ~ L1 * dkappa/ds * v
      const double v_steer_rate = steer_rate_budget / (L1 * abs_dkap);
      vk = std::min(vk, v_steer_rate);
    }
    if (!config.local_speed_scale.empty()) {
      const double sc = std::clamp(config.local_speed_scale[k], 0.05, 1.0);
      vk *= sc;
    }
    // Never allow negative speeds; keep interior cruising floor when road limit permits.
    const double floor_v =
        std::min(config.min_cruise_speed_mps, config.road_speed_limit_mps);
    vk = std::max(vk, floor_v);
    v_cap[k] = vk;
    w_cap[k] = vk * vk;
  }

  // Check initial speed feasibility against entry envelope.
  if (config.start_speed_mps > v_cap[0] + kBoundarySpeedTolMps) {
    return Result<SpeedProfileResult>::Error(
        ErrorCode::kNoDynamicFeasibleSpeedProfile,
        "Initial speed exceeds dynamic curvature/friction envelope at s=0");
  }

  // 2. Friction-coupled forward and backward DP in w(s) = v(s)^2.
  std::vector<double> w(n, 0.0);
  w[0] = std::min(config.start_speed_mps * config.start_speed_mps, w_cap[0]);

  for (std::size_t k = 0; k + 1 < n; ++k) {
    const double ds = path[k + 1].arc_length_m - path[k].arc_length_m;
    if (!isFinite(ds) || ds <= 0.0) {
      return Result<SpeedProfileResult>::Error(
          ErrorCode::kNoGeometricPath,
          "Path arc_length_m must be strictly increasing");
    }
    const double ay_k = std::abs(path[k].curvature_inv_m) * w[k];
    const double a_fric_rem =
        std::sqrt(std::max(0.0, a_fric_total * a_fric_total - ay_k * ay_k));
    const double a_acc = std::min(a_acc_cap, a_fric_rem);
    w[k + 1] = std::min(w_cap[k + 1], w[k] + 2.0 * a_acc * ds);
  }

  if (config.terminal_speed_mps.has_value()) {
    const double vt = std::max(0.0, *config.terminal_speed_mps);
    if (vt > v_cap[n - 1] + kBoundarySpeedTolMps) {
      return Result<SpeedProfileResult>::Error(
          ErrorCode::kNoDynamicFeasibleSpeedProfile,
          "Requested terminal speed exceeds envelope at s=L");
    }
    w[n - 1] = std::min(w[n - 1], vt * vt);
  }

  for (std::size_t k = n - 1; k > 0; --k) {
    const double ds = path[k].arc_length_m - path[k - 1].arc_length_m;
    const double ay_k = std::abs(path[k].curvature_inv_m) * w[k];
    const double a_fric_rem =
        std::sqrt(std::max(0.0, a_fric_total * a_fric_total - ay_k * ay_k));
    const double a_dec = std::min(a_dec_cap, a_fric_rem);
    w[k - 1] = std::min(w[k - 1], w[k] + 2.0 * a_dec * ds);
  }

  // Verify initial speed can safely brake for downstream curves/terminal boundary.
  const double feasible_v0 = std::sqrt(std::max(0.0, w[0]));
  if (feasible_v0 + kBoundarySpeedTolMps < config.start_speed_mps) {
    return Result<SpeedProfileResult>::Error(
        ErrorCode::kNoDynamicFeasibleSpeedProfile,
        "Cannot safely decelerate from start_speed_mps to satisfy downstream "
        "curve/terminal constraints");
  }

  // 3. Envelope-preserving jerk smoothing pass in arc-length domain.
  // Iteratively project w(s) so acceleration transitions respect max_jerk_mps3
  // while never exceeding w_cap(s) or braking envelope.
  std::vector<double> v(n, 0.0);
  for (std::size_t k = 0; k < n; ++k) {
    v[k] = std::sqrt(std::max(0.0, w[k]));
  }

  // Smooth sharp acceleration kinks without violating upper envelope v_cap.
  std::vector<double> v_smooth = v;
  for (int iter = 0; iter < 8; ++iter) {
    // Forward jerk-limited pass
    double a_prev = 0.0;
    for (std::size_t k = 0; k + 1 < n; ++k) {
      const double ds = path[k + 1].arc_length_m - path[k].arc_length_m;
      const double v_avg =
          std::max(kMinSpeedForTimeEps, 0.5 * (v_smooth[k] + v_smooth[k + 1]));
      const double dt = ds / v_avg;
      const double a_des =
          (v_smooth[k + 1] * v_smooth[k + 1] - v_smooth[k] * v_smooth[k]) /
          (2.0 * ds);
      double a_lim = a_des;
      if (k > 0) {
        const double da_max = config.max_jerk_mps3 * dt;
        a_lim = std::clamp(a_des, a_prev - da_max, a_prev + da_max);
      }
      a_lim = std::clamp(a_lim, -a_dec_cap, a_acc_cap);
      const double w_next =
          std::max(0.0, v_smooth[k] * v_smooth[k] + 2.0 * a_lim * ds);
      // Never exceed envelope w[k+1] from exact forward-backward pass!
      v_smooth[k + 1] = std::min(v[k + 1], std::sqrt(w_next));
      a_prev = (v_smooth[k + 1] * v_smooth[k + 1] - v_smooth[k] * v_smooth[k]) /
               (2.0 * ds);
    }
    // Re-enforce backward braking safety after forward smoothing.
    for (std::size_t k = n - 1; k > 0; --k) {
      const double ds = path[k].arc_length_m - path[k - 1].arc_length_m;
      const double ay_k =
          std::abs(path[k].curvature_inv_m) * v_smooth[k] * v_smooth[k];
      const double a_fric_rem =
          std::sqrt(std::max(0.0, a_fric_total * a_fric_total - ay_k * ay_k));
      const double a_dec = std::min(a_dec_cap, a_fric_rem);
      const double w_prev_max = v_smooth[k] * v_smooth[k] + 2.0 * a_dec * ds;
      v_smooth[k - 1] = std::min(v_smooth[k - 1], std::sqrt(w_prev_max));
    }
  }

  // Re-check boundary speed after smoothing.
  if (v_smooth[0] + kBoundarySpeedTolMps < config.start_speed_mps) {
    return Result<SpeedProfileResult>::Error(
        ErrorCode::kNoDynamicFeasibleSpeedProfile,
        "Jerk-smoothed speed profile violates start_speed_mps boundary");
  }

  // 4. Construct time-parameterized SpeedProfileResult and compute kinematics.
  SpeedProfileResult out;
  out.samples.resize(n);
  out.min_speed_mps = std::numeric_limits<double>::infinity();
  out.max_speed_mps = 0.0;

  double t_acc = 0.0;
  for (std::size_t k = 0; k < n; ++k) {
    if (k > 0) {
      const double ds = path[k].arc_length_m - path[k - 1].arc_length_m;
      const double v_avg =
          std::max(kMinSpeedForTimeEps, 0.5 * (v_smooth[k - 1] + v_smooth[k]));
      t_acc += ds / v_avg;
    }
    auto& smp = out.samples[k];
    smp.time_from_start_sec = t_acc;
    smp.arc_length_m = path[k].arc_length_m;
    smp.speed_mps = v_smooth[k];
    smp.speed_cap_mps = v_cap[k];
    smp.path = path[k];
    out.min_speed_mps = std::min(out.min_speed_mps, smp.speed_mps);
    out.max_speed_mps = std::max(out.max_speed_mps, smp.speed_mps);
  }

  // Compute longitudinal acceleration a_x = (v_{k+1}^2 - v_k^2) / (2 * ds) and jerk da_x/dt.
  for (std::size_t k = 0; k < n; ++k) {
    if (k + 1 < n) {
      const double ds = path[k + 1].arc_length_m - path[k].arc_length_m;
      out.samples[k].accel_mps2 =
          (v_smooth[k + 1] * v_smooth[k + 1] - v_smooth[k] * v_smooth[k]) /
          (2.0 * ds);
    } else {
      out.samples[k].accel_mps2 = out.samples[n - 2].accel_mps2;
    }
    out.max_abs_accel_mps2 =
        std::max(out.max_abs_accel_mps2, std::abs(out.samples[k].accel_mps2));
  }

  for (std::size_t k = 0; k < n; ++k) {
    if (k + 1 < n) {
      const double dt = std::max(1e-4, out.samples[k + 1].time_from_start_sec -
                                           out.samples[k].time_from_start_sec);
      out.samples[k].jerk_mps3 =
          (out.samples[k + 1].accel_mps2 - out.samples[k].accel_mps2) / dt;
    } else {
      out.samples[k].jerk_mps3 = 0.0;
    }
    out.max_abs_jerk_mps3 =
        std::max(out.max_abs_jerk_mps3, std::abs(out.samples[k].jerk_mps3));
  }

  out.total_duration_sec = out.samples.back().time_from_start_sec;
  out.total_length_m = path.back().arc_length_m - path.front().arc_length_m;
  return Result<SpeedProfileResult>::Ok(std::move(out));
}

}  // namespace truck_dynamic_minco
