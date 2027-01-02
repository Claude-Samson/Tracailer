#include "truck_dynamic_minco/adapters/gaea_adapter.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

#include "truck_dynamic_minco/common/math_utils.hpp"
#include "truck_dynamic_minco/common/parameter_loader.hpp"

namespace truck_dynamic_minco {
namespace adapters {

const char* toString(FallbackAction action) noexcept {
  switch (action) {
    case FallbackAction::kNone:
      return "NONE";
    case FallbackAction::kReduceSpeedAndReplan:
      return "REDUCE_SPEED_AND_REPLAN";
    case FallbackAction::kControlledDeceleration:
      return "CONTROLLED_DECELERATION";
    case FallbackAction::kHoldSafeStop:
      return "HOLD_SAFE_STOP";
    case FallbackAction::kRejectOutput:
      return "REJECT_OUTPUT";
  }
  return "UNKNOWN";
}

GaeaTruckPlannerAdapter::GaeaTruckPlannerAdapter(
    std::shared_ptr<const VehicleParameters> immutable_params)
    : params_(std::move(immutable_params)), planner_(*params_) {}

Result<std::unique_ptr<GaeaTruckPlannerAdapter>>
GaeaTruckPlannerAdapter::createFromYaml(const std::string& yaml_path) {
  auto loaded = loadVehicleParametersFromFile(yaml_path);
  if (!loaded.ok()) {
    return Result<std::unique_ptr<GaeaTruckPlannerAdapter>>::Error(
        loaded.status.code, loaded.status.message);
  }
  auto shared_params =
      std::make_shared<const VehicleParameters>(std::move(*loaded.value));
  return Result<std::unique_ptr<GaeaTruckPlannerAdapter>>::Ok(
      std::make_unique<GaeaTruckPlannerAdapter>(std::move(shared_params)));
}

GaeaPlanningResponse GaeaTruckPlannerAdapter::plan(
    const GaeaPlanningRequest& req) const {
  const auto t_start = std::chrono::steady_clock::now();
  const auto elapsedMs = [&t_start]() -> double {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t_start)
        .count();
  };

  GaeaPlanningResponse resp;
  resp.vehicle_parameter_version = params_->parameter_set_id;
  resp.parameter_checksum = params_->content_checksum;
  resp.budget_ms = req.compute_budget_ms;

  auto reject = [&resp, &elapsedMs](FeasibilityVerdict verdict, ErrorCode code,
                                    FallbackAction action,
                                    const std::string& reason,
                                    bool timed_out = false) -> GaeaPlanningResponse {
    resp.verdict = verdict;
    resp.publish_approved = false;
    resp.fallback_action = action;
    resp.error_code = code;
    resp.failure_reason = reason;
    resp.elapsed_ms = elapsedMs();
    resp.budget_exceeded = timed_out;
    resp.trajectory.clear();
    resp.feasibility_summary.verdict = verdict;
    resp.feasibility_summary.failure_code = code;
    resp.feasibility_summary.vehicle_parameter_version =
        resp.vehicle_parameter_version;
    resp.feasibility_summary.model_version = resp.model_version;
    resp.feasibility_summary.validator_version = resp.validator_version;
    resp.feasibility_summary.violated_constraints.push_back(reason);
    return resp;
  };

  // 1. Parameter set version check (03_SOFTWARE_ARCHITECTURE §4).
  if (!req.expected_parameter_set_id.empty() &&
      req.expected_parameter_set_id != params_->parameter_set_id) {
    return reject(FeasibilityVerdict::kFail, ErrorCode::kInvalidVehicleParameter,
                  FallbackAction::kRejectOutput,
                  "Parameter set version mismatch: expected '" +
                      req.expected_parameter_set_id + "' but loaded '" +
                      params_->parameter_set_id + "'");
  }

  // 2. Basic input validity & finiteness checks (never silently default missing signals to 0).
  if (!isFinite(req.now_timestamp_sec) || !isFinite(req.compute_budget_ms) ||
      req.compute_budget_ms <= 0.0) {
    return reject(FeasibilityVerdict::kFail, ErrorCode::kInvalidInputState,
                  FallbackAction::kHoldSafeStop,
                  "Non-finite timestamp or non-positive compute_budget_ms");
  }
  if (!req.localization.valid || !req.chassis.valid) {
    return reject(FeasibilityVerdict::kFail, ErrorCode::kInvalidInputState,
                  FallbackAction::kHoldSafeStop,
                  "Localization or chassis message marked invalid");
  }
  if (req.localization.frame_id != "ENU") {
    return reject(FeasibilityVerdict::kFail, ErrorCode::kInvalidInputState,
                  FallbackAction::kHoldSafeStop,
                  "Unsupported localization frame_id (expected ENU, got '" +
                      req.localization.frame_id + "')");
  }
  if (!isFinite(req.localization.x_rear_axle_m) ||
      !isFinite(req.localization.y_rear_axle_m) ||
      !isFinite(req.localization.yaw_rad) ||
      !isFinite(req.localization.yaw_rate_degps) ||
      !isFinite(req.chassis.veh_spd_kph) ||
      !isFinite(req.chassis.steer_whl_angle_deg) ||
      !isFinite(req.chassis.steer_wheel_zero_bias_deg)) {
    return reject(FeasibilityVerdict::kFail, ErrorCode::kInvalidInputState,
                  FallbackAction::kHoldSafeStop,
                  "Non-finite localization or chassis numeric field");
  }

  // 3. Explicit trailer articulation quality gate (never default missing hitch angle to 0).
  if (!req.trailer_angle.valid_for_control ||
      !isFinite(req.trailer_angle.beta_rad) ||
      !isFinite(req.trailer_angle.beta_rate_radps) ||
      !isFinite(req.trailer_angle.quality_score) ||
      req.trailer_angle.quality_score < req.min_trailer_quality) {
    return reject(FeasibilityVerdict::kUncertain, ErrorCode::kInvalidInputState,
                  FallbackAction::kControlledDeceleration,
                  "Trailer articulation angle invalid or below quality threshold");
  }

  // 4. Timestamp staleness checks across localization, chassis, trailer, and road friction.
  const double max_age = std::max(0.01, req.max_state_age_sec);
  const auto checkAge = [&](double ts) -> bool {
    if (!isFinite(ts)) return false;
    const double age = req.now_timestamp_sec - ts;
    return age >= -0.05 && age <= max_age;
  };
  if (!checkAge(req.localization.timestamp_sec) ||
      !checkAge(req.chassis.timestamp_sec) ||
      !checkAge(req.trailer_angle.timestamp_sec)) {
    return reject(FeasibilityVerdict::kFail, ErrorCode::kStaleState,
                  FallbackAction::kControlledDeceleration,
                  "Localization, chassis, or trailer angle timestamp is stale");
  }

  // 5. Road friction estimate validity & confidence gate.
  if (!req.road_friction.valid || !isFinite(req.road_friction.mu_estimate) ||
      req.road_friction.mu_estimate <= 0.05 ||
      !isFinite(req.road_friction.confidence) ||
      req.road_friction.confidence < req.min_friction_confidence) {
    return reject(FeasibilityVerdict::kUncertain,
                  ErrorCode::kInvalidInputState,
                  FallbackAction::kControlledDeceleration,
                  "Road friction estimate invalid or below minimum confidence");
  }

  if (req.waypoints_rear_axle_enu_m.size() < 2) {
    return reject(FeasibilityVerdict::kFail, ErrorCode::kNoGeometricPath,
                  FallbackAction::kRejectOutput,
                  "At least 2 reference waypoints are required");
  }

  // 6. Convert Gaea rear-axle ENU coordinates & steering wheel angle into core CG1 SI state.
  //    Lever arm x_rear_to_cg = -tractor_drive_axle_x_m (> 0).
  const double rear_to_cg_m = -params_->geometry.tractor_drive_axle_x_m;
  const double psi1 = req.localization.yaw_rad;
  const double c1 = std::cos(psi1);
  const double s1 = std::sin(psi1);
  const double psi2 = psi1 - req.trailer_angle.beta_rad;

  // Prefer chassis rad/s yaw rate if finite & non-zero; otherwise convert localization deg/s.
  const double r1 = isFinite(req.chassis.yaw_rate_radps) &&
                            std::abs(req.chassis.yaw_rate_radps) > 1e-9
                        ? req.chassis.yaw_rate_radps
                        : req.localization.yaw_rate_degps * (kPi / 180.0);
  const double r2 = r1 - req.trailer_angle.beta_rate_radps;

  const double vx_body = std::max(0.0, req.chassis.veh_spd_kph / 3.6);
  const double vy_cg = req.localization.vy_body_mps;
  const double x1_cg = req.localization.x_rear_axle_m + rear_to_cg_m * c1;
  const double y1_cg = req.localization.y_rear_axle_m + rear_to_cg_m * s1;

  const double steer_ratio = params_->actuators.steering.steering_ratio;
  const double delta_rad =
      ((req.chassis.steer_whl_angle_deg - req.chassis.steer_wheel_zero_bias_deg) /
       steer_ratio) *
      (kPi / 180.0);

  ValidationInputState init_in;
  init_in.state.q << x1_cg, y1_cg, psi1, psi2;
  init_in.state.qdot << (c1 * vx_body - s1 * vy_cg),
      (s1 * vx_body + c1 * vy_cg), r1, r2;
  init_in.state.steering_actual_rad = delta_rad;
  init_in.state.longitudinal_force_actual_n = 0.0;
  init_in.tractor_pose_quality = SignalQuality::kMeasured;
  init_in.trailer_yaw_quality = SignalQuality::kMeasured;
  init_in.steering_quality = SignalQuality::kMeasured;
  init_in.state_age_sec =
      std::max(0.0, req.now_timestamp_sec - req.localization.timestamp_sec);
  init_in.max_allowed_state_age_sec = max_age;

  // Shift ENU waypoints from tractor rear-axle center to tractor CG1 along local path tangent.
  std::vector<Eigen::Vector2d> waypoints_cg;
  waypoints_cg.reserve(req.waypoints_rear_axle_enu_m.size());
  const std::size_t nw = req.waypoints_rear_axle_enu_m.size();
  for (std::size_t i = 0; i < nw; ++i) {
    double yaw_wp = req.start_yaw_rad;
    if (i == 0) {
      yaw_wp = req.start_yaw_rad;
    } else if (i + 1 == nw) {
      yaw_wp = req.end_yaw_rad;
    } else {
      const Eigen::Vector2d d =
          req.waypoints_rear_axle_enu_m[i + 1] -
          req.waypoints_rear_axle_enu_m[i - 1];
      yaw_wp = (d.norm() > 1e-6) ? std::atan2(d.y(), d.x()) : req.start_yaw_rad;
    }
    waypoints_cg.emplace_back(
        req.waypoints_rear_axle_enu_m[i].x() + rear_to_cg_m * std::cos(yaw_wp),
        req.waypoints_rear_axle_enu_m[i].y() + rear_to_cg_m * std::sin(yaw_wp));
  }

  // 7. Configure StageAPlanner with strict real-time wall-clock budget and governance gate.
  StageAPlanConfig cfg;
  cfg.max_speed_fallback_attempts = std::max(1, req.max_speed_fallback_attempts);
  cfg.max_compute_time_ms = req.compute_budget_ms;
  cfg.speed_config.start_speed_mps = vx_body;
  cfg.speed_config.road_speed_limit_mps = req.road_speed_limit_mps;
  cfg.speed_config.max_lateral_accel_mps2 = req.max_lateral_accel_mps2;
  cfg.speed_config.road_friction_mu_override = req.road_friction.mu_estimate;
  cfg.validation_config.road_friction_mu_override = req.road_friction.mu_estimate;
  cfg.validation_config.road_friction_confidence_override =
      req.road_friction.confidence;
  cfg.validation_config.min_road_friction_confidence =
      req.min_friction_confidence;
  cfg.validation_config.allow_provisional_prototype_pass =
      (req.shadow_mode_only && req.allow_provisional_in_shadow_mode);

  const StageAPlanResult plan_res = planner_.plan(
      waypoints_cg, req.start_yaw_rad, req.end_yaw_rad, init_in,
      req.collision_scene, cfg);

  resp.elapsed_ms = elapsedMs();
  resp.fallback_attempts_used = plan_res.attempts_used;
  resp.verdict = plan_res.verdict;
  resp.error_code = plan_res.error_code;
  resp.budget_exceeded = (plan_res.error_code == ErrorCode::kSolverTimeout) ||
                         (resp.elapsed_ms > req.compute_budget_ms);
  resp.feasibility_summary = plan_res.feasibility_report.summary;
  resp.feasibility_summary.vehicle_parameter_version =
      resp.vehicle_parameter_version;
  resp.feasibility_summary.model_version = resp.model_version;
  resp.feasibility_summary.validator_version = resp.validator_version;
  resp.min_road_clearance_m = plan_res.feasibility_report.min_road_clearance_m;

  // Hard real-time budget gate: never publish if budget exceeded.
  if (resp.budget_exceeded) {
    return reject(FeasibilityVerdict::kFail, ErrorCode::kSolverTimeout,
                  FallbackAction::kControlledDeceleration,
                  "Planning compute budget exceeded (" +
                      std::to_string(resp.elapsed_ms) + " ms > " +
                      std::to_string(req.compute_budget_ms) + " ms)",
                  true);
  }

  // Only PASS may produce a publishable trajectory; UNCERTAIN/FAIL never disguise as PASS.
  if (resp.verdict == FeasibilityVerdict::kPass) {
    resp.trajectory = plan_res.feasibility_report.closed_loop_trajectory;
    // Production publish approval strictly requires non-shadow mode AND verified hard-eligible params.
    resp.publish_approved =
        (!req.shadow_mode_only) && isEligibleForHardConstraints(*params_);
    resp.fallback_action = resp.publish_approved ? FallbackAction::kNone
                                                 : FallbackAction::kRejectOutput;
    if (!resp.publish_approved && req.shadow_mode_only) {
      resp.failure_reason =
          "Shadow-mode PASS (provisional/evaluation only; publish suppressed)";
    }
    return resp;
  }

  // Clear trajectory on FAIL or UNCERTAIN so downstream cannot consume an unverified trajectory.
  resp.trajectory.clear();
  resp.publish_approved = false;
  if (!resp.feasibility_summary.violated_constraints.empty()) {
    resp.failure_reason = resp.feasibility_summary.violated_constraints.front();
  } else {
    resp.failure_reason = toString(resp.error_code);
  }

  if (resp.verdict == FeasibilityVerdict::kUncertain) {
    resp.fallback_action = FallbackAction::kControlledDeceleration;
  } else if (resp.error_code == ErrorCode::kInitialStateInCollision ||
             resp.error_code == ErrorCode::kTractorCollision ||
             resp.error_code == ErrorCode::kTrailerCollision ||
             resp.error_code == ErrorCode::kSweepCollision) {
    resp.fallback_action = FallbackAction::kHoldSafeStop;
  } else {
    resp.fallback_action = FallbackAction::kControlledDeceleration;
  }
  return resp;
}

}  // namespace adapters
}  // namespace truck_dynamic_minco
