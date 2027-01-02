#include "truck_dynamic_minco/feasibility/stage_a_planner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace truck_dynamic_minco {

StageAPlanner::StageAPlanner(const VehicleParameters& params)
    : params_(params),
      collision_checker_(params.geometry),
      speed_optimizer_(params),
      validator_(params) {}

StageAPlanResult StageAPlanner::plan(
    const std::vector<Eigen::Vector2d>& waypoints_m, double start_yaw_rad,
    double end_yaw_rad, const ValidationInputState& initial_input,
    const CollisionScene& scene, const StageAPlanConfig& config) const {
  const auto t_start = std::chrono::steady_clock::now();
  const auto elapsedMs = [&t_start]() -> double {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t_start)
        .count();
  };
  const auto budgetExceeded = [&config, &elapsedMs]() -> bool {
    return config.max_compute_time_ms > 0.0 &&
           elapsedMs() > config.max_compute_time_ms;
  };

  StageAPlanResult out;
  const auto failTimeout = [&out, &elapsedMs, &config]() -> StageAPlanResult {
    out.verdict = FeasibilityVerdict::kFail;
    out.error_code = ErrorCode::kSolverTimeout;
    out.elapsed_ms = elapsedMs();
    out.speed_profile = SpeedProfileResult{};
    out.feasibility_report = DetailedFeasibilityReport{};
    out.feasibility_report.summary.verdict = FeasibilityVerdict::kFail;
    out.feasibility_report.summary.failure_code = ErrorCode::kSolverTimeout;
    out.feasibility_report.summary.violated_constraints.push_back(
        "StageAPlanner exceeded compute budget (" +
        std::to_string(out.elapsed_ms) + " ms > " +
        std::to_string(config.max_compute_time_ms) + " ms)");
    return out;
  };

  if (budgetExceeded()) {
    return failTimeout();
  }

  // 1. Fit 2D quintic MINCO reference path and propagate unclipped single-trailer geometry.
  const auto path_poly_res = SingleTrailerPathBuilder::fitQuintic2DPath(
      waypoints_m, start_yaw_rad, end_yaw_rad, 1.0);
  if (!path_poly_res.ok()) {
    out.verdict = FeasibilityVerdict::kFail;
    out.error_code = path_poly_res.status.code;
    out.elapsed_ms = elapsedMs();
    return out;
  }

  const auto geo_res = SingleTrailerPathBuilder::sampleAndPropagateTrailer(
      *path_poly_res.value, params_.geometry,
      initial_input.state.q(kIdxTrailerYaw), config.path_sample_ds_m);
  if (!geo_res.ok()) {
    out.verdict = FeasibilityVerdict::kFail;
    out.error_code = geo_res.status.code;
    out.elapsed_ms = elapsedMs();
    return out;
  }
  out.geometric_path = *geo_res.value;

  if (budgetExceeded()) {
    return failTimeout();
  }

  // 2. Geometric full-body + swept collision pre-check (do not slow down into a wall).
  std::vector<GeneralizedCoordinates> q_seed;
  q_seed.reserve(out.geometric_path.size());
  for (const auto& s : out.geometric_path) {
    q_seed.push_back(s.q());
  }
  const auto geo_col = collision_checker_.checkTrajectory(
      q_seed, scene, config.validation_config.collision_sweep_step_m,
      config.validation_config.collision_safety_margin_m);
  if (geo_col.verdict == FeasibilityVerdict::kFail) {
    out.verdict = FeasibilityVerdict::kFail;
    out.error_code = geo_col.error_code;
    out.feasibility_report.summary.verdict = FeasibilityVerdict::kFail;
    out.feasibility_report.summary.failure_code = geo_col.error_code;
    out.feasibility_report.summary.violated_constraints.push_back(
        "Geometric path failed full-body/swept collision pre-check: " +
        geo_col.detail);
    out.feasibility_report.summary.min_obstacle_clearance_m =
        std::min(geo_col.tractor_obstacle_clearance_m,
                 geo_col.trailer_obstacle_clearance_m);
    out.feasibility_report.min_road_clearance_m = std::min(
        geo_col.tractor_road_clearance_m, geo_col.trailer_road_clearance_m);
    return out;
  }

  // 3. Deterministic speed-reduction fallback loop (02_DYNAMIC_MINCO_OPTIMIZATION §3.4).
  const int max_attempts = std::max(1, config.max_speed_fallback_attempts);
  const std::size_t n = out.geometric_path.size();
  std::vector<double> local_scale(n, 1.0);
  double global_scale = 1.0;
  double lat_accel_scale = 1.0;
  double friction_scale = 1.0;

  for (int attempt = 1; attempt <= max_attempts; ++attempt) {
    if (budgetExceeded()) {
      return failTimeout();
    }
    out.attempts_used = attempt;
    out.applied_global_speed_scale = global_scale;

    SpeedProfileConfig spd_cfg = config.speed_config;
    spd_cfg.local_speed_scale = local_scale;
    spd_cfg.max_lateral_accel_mps2 *= lat_accel_scale;
    spd_cfg.max_yaw_rate_radps *= std::sqrt(lat_accel_scale);
    spd_cfg.friction_budget_ratio =
        std::max(0.50, spd_cfg.friction_budget_ratio * friction_scale);
    spd_cfg.lateral_friction_ratio =
        std::max(0.25, spd_cfg.lateral_friction_ratio * friction_scale);
    if (config.validation_config.road_friction_mu_override.has_value() &&
        !spd_cfg.road_friction_mu_override.has_value()) {
      spd_cfg.road_friction_mu_override =
          config.validation_config.road_friction_mu_override;
    }

    const auto spd_res = speed_optimizer_.optimize(out.geometric_path, spd_cfg);
    if (!spd_res.ok()) {
      out.verdict = FeasibilityVerdict::kFail;
      out.error_code = spd_res.status.code;
      out.feasibility_report.summary.verdict = FeasibilityVerdict::kFail;
      out.feasibility_report.summary.failure_code = spd_res.status.code;
      out.feasibility_report.summary.violated_constraints.push_back(
          spd_res.status.message);
      return out;
    }
    out.speed_profile = *spd_res.value;

    const auto val_rep = validator_.validate(
        out.speed_profile, initial_input, scene, config.validation_config);
    if (budgetExceeded()) {
      return failTimeout();
    }
    out.feasibility_report = val_rep;
    out.verdict = val_rep.summary.verdict;
    out.error_code = val_rep.summary.failure_code;
    out.elapsed_ms = elapsedMs();

    // Stop immediately on PASS or UNCERTAIN (governance/data issue cannot be fixed by slowing down).
    if (out.verdict == FeasibilityVerdict::kPass ||
        out.verdict == FeasibilityVerdict::kUncertain) {
      return out;
    }

    // Only retry speed reduction on dynamic/tracking/steering/tire failures.
    if (out.error_code == ErrorCode::kInitialStateInCollision ||
        out.error_code == ErrorCode::kInvalidInputState ||
        out.error_code == ErrorCode::kStaleState ||
        out.error_code == ErrorCode::kInvalidVehicleParameter) {
      return out;
    }

    if (attempt < max_attempts) {
      const double red =
          std::clamp(config.fallback_speed_reduction_factor, 0.5, 0.95);
      const double s_worst = val_rep.worst_dynamic_violation_arc_length_m;
      const double half_win = std::max(8.0, config.fallback_local_window_half_m);

      // Tighten dynamic lateral-accel & friction budgets directly so the backward braking pass
      // smoothly plans deceleration ahead of bends rather than causing sudden cliff braking.
      lat_accel_scale *= red;
      friction_scale *= 0.90;
      const double mild_global = std::sqrt(red);
      global_scale *= mild_global;

      const double entry_ramp_m = 12.0;
      for (std::size_t k = 0; k < n; ++k) {
        const double sk = out.geometric_path[k].arc_length_m;
        const double dist_s = std::abs(sk - s_worst);
        const double raw_factor = (dist_s <= half_win) ? mild_global : 1.0;
        const double ramp_w = std::clamp(sk / entry_ramp_m, 0.0, 1.0);
        const double factor = 1.0 - ramp_w * (1.0 - raw_factor);
        local_scale[k] = std::max(0.45, local_scale[k] * factor);
      }
      local_scale[0] = 1.0;
    }
  }

  // Exhausted deterministic fallback budget: reject trajectory with structured FAIL.
  return out;
}

}  // namespace truck_dynamic_minco
