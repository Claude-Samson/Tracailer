#pragma once

#include <optional>
#include <vector>

#include "truck_dynamic_minco/common/error_code.hpp"
#include "truck_dynamic_minco/common/types.hpp"
#include "truck_dynamic_minco/minco/single_trailer_trajectory.hpp"

namespace truck_dynamic_minco {

struct SpeedProfileConfig {
  // Global road speed limit [m/s] (> 0).
  double road_speed_limit_mps{22.2222};  // 80 km/h
  // Optional per-sample speed limits matching path sample size [m/s].
  std::vector<double> per_sample_speed_limit_mps{};
  // Optional per-sample multiplicative speed scaling factors in (0, 1] (used by Stage A fallback).
  std::vector<double> local_speed_scale{};

  // Initial speed at s = 0 [m/s] (>= 0).
  double start_speed_mps{15.0};
  // Optional terminal speed limit/target at s = L [m/s].
  std::optional<double> terminal_speed_mps{std::nullopt};
  // Minimum positive cruising speed along interior points [m/s] (>= 0.1).
  double min_cruise_speed_mps{1.0};

  // Comfort/dynamic longitudinal acceleration, braking deceleration (>0), and jerk limits.
  double max_accel_mps2{1.2};
  double max_decel_mps2{3.5};
  double max_jerk_mps3{2.0};

  // Lateral acceleration and yaw-rate screening bounds for initial speed envelope.
  double max_lateral_accel_mps2{2.5};
  double max_yaw_rate_radps{0.45};
  // Fraction of mu * g allocated to combined friction and lateral budget in initial planning.
  double friction_budget_ratio{0.75};
  double lateral_friction_ratio{0.60};
  // Road friction estimate override [dimensionless] (uses params.road.friction_estimate if nullopt).
  std::optional<double> road_friction_mu_override{std::nullopt};
};

struct SpeedProfileSample {
  double time_from_start_sec{0.0};
  double arc_length_m{0.0};
  double speed_mps{0.0};
  double speed_cap_mps{0.0};
  double accel_mps2{0.0};
  double jerk_mps3{0.0};
  GeometricPathSample path{};
};

struct SpeedProfileResult {
  std::vector<SpeedProfileSample> samples{};
  double total_duration_sec{0.0};
  double total_length_m{0.0};
  double min_speed_mps{0.0};
  double max_speed_mps{0.0};
  double max_abs_accel_mps2{0.0};
  double max_abs_jerk_mps3{0.0};
};

// Arc-length domain w(s) = v(s)^2 speed profile optimizer with friction-coupled forward/backward
// passes and envelope-preserving jerk smoothing (WP1.3).
class SpeedProfileOptimizer {
 public:
  explicit SpeedProfileOptimizer(const VehicleParameters& params);

  Result<SpeedProfileResult> optimize(
      const std::vector<GeometricPathSample>& path,
      const SpeedProfileConfig& config) const;

 private:
  VehicleParameters params_;
};

}  // namespace truck_dynamic_minco
