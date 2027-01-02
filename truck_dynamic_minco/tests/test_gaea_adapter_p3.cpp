#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <cmath>
#include <string>
#include <thread>
#include <vector>

#include "truck_dynamic_minco/adapters/gaea_adapter.hpp"
#include "truck_dynamic_minco/common/parameter_loader.hpp"

using namespace truck_dynamic_minco;
using namespace truck_dynamic_minco::adapters;

namespace {

GaeaPlanningRequest makeValidRobotruckShadowRequest(
    const std::string& param_set_id) {
  GaeaPlanningRequest req;
  req.now_timestamp_sec = 100.0;
  req.expected_parameter_set_id = param_set_id;
  req.compute_budget_ms = 100.0;
  req.max_state_age_sec = 0.20;
  req.min_trailer_quality = 0.50;
  req.min_friction_confidence = 0.30;
  req.shadow_mode_only = true;
  req.allow_provisional_in_shadow_mode = true;

  req.localization.timestamp_sec = 99.98;
  req.localization.frame_id = "ENU";
  req.localization.x_rear_axle_m = 0.0;
  req.localization.y_rear_axle_m = 0.0;
  req.localization.yaw_rad = 0.0;
  req.localization.yaw_rate_degps = 0.0;
  req.localization.vx_body_mps = 25.0 / 3.6;
  req.localization.vy_body_mps = 0.0;
  req.localization.valid = true;

  req.chassis.timestamp_sec = 99.99;
  req.chassis.veh_spd_kph = 25.0;
  req.chassis.steer_whl_angle_deg = -2.52;
  req.chassis.steer_wheel_zero_bias_deg = -2.52;
  req.chassis.yaw_rate_radps = 0.0;
  req.chassis.valid = true;

  req.trailer_angle.timestamp_sec = 99.95;
  req.trailer_angle.beta_rad = 0.0;
  req.trailer_angle.beta_rate_radps = 0.0;
  req.trailer_angle.quality_score = 0.95;
  req.trailer_angle.valid_for_control = true;

  req.road_friction.timestamp_sec = 99.90;
  req.road_friction.mu_estimate = 0.75;
  req.road_friction.confidence = 0.80;
  req.road_friction.valid = true;

  req.waypoints_rear_axle_enu_m = {{0.0, 0.0}, {28.0, 1.75}, {56.0, 3.5}};
  req.start_yaw_rad = 0.0;
  req.end_yaw_rad = 0.0;
  req.road_speed_limit_mps = 25.0 / 3.6;
  req.max_lateral_accel_mps2 = 2.5;
  RoadCorridor corridor;
  corridor.centerline_m = {Eigen::Vector2d(-25.0, 1.75),
                           Eigen::Vector2d(85.0, 1.75)};
  corridor.left_width_m = {4.35, 4.35};
  corridor.right_width_m = {4.35, 4.35};
  req.collision_scene.road_corridor = corridor;
  return req;
}

}  // namespace

TEST_CASE("WP3.1 Gaea adapter valid shadow planning and strict production governance",
          "[p3][adapter]") {
  const std::string yaml_path =
      std::string(TRUCK_DYNAMIC_MINCO_SOURCE_DIR) +
      "/config/robotruck_hr_empty_trailer_identified.yaml";
  auto adapter_res = GaeaTruckPlannerAdapter::createFromYaml(yaml_path);
  REQUIRE(adapter_res.ok());
  const auto& adapter = **adapter_res.value;
  const std::string pid = adapter.vehicleParameters().parameter_set_id;

  SECTION("Shadow mode with provisional opt-in produces PASS trajectory but publish_approved=false") {
    auto req = makeValidRobotruckShadowRequest(pid);
    const auto resp = adapter.plan(req);
    REQUIRE(resp.verdict == FeasibilityVerdict::kPass);
    REQUIRE(resp.error_code == ErrorCode::kOk);
    REQUIRE_FALSE(resp.publish_approved);  // Shadow mode + provisional never approves live publish
    REQUIRE_FALSE(resp.trajectory.empty());
    REQUIRE(resp.vehicle_parameter_version == pid);
    REQUIRE_FALSE(resp.parameter_checksum.empty());
    REQUIRE(resp.elapsed_ms > 0.0);
    REQUIRE_FALSE(resp.budget_exceeded);
    // Verify rear-axle -> CG1 shift (+2.2695 m) was applied cleanly.
    CHECK(std::abs(resp.trajectory.front().x_tractor_cg_m - 2.2695) < 1e-3);
  }

  SECTION("Production mode with provisional parameters MUST return UNCERTAIN and empty trajectory") {
    auto req = makeValidRobotruckShadowRequest(pid);
    req.shadow_mode_only = false;
    req.allow_provisional_in_shadow_mode = false;
    const auto resp = adapter.plan(req);
    REQUIRE(resp.verdict == FeasibilityVerdict::kUncertain);
    REQUIRE_FALSE(resp.publish_approved);
    REQUIRE(resp.trajectory.empty());
    REQUIRE(resp.fallback_action == FallbackAction::kControlledDeceleration);
  }

  SECTION("Verified parameter snapshot in non-shadow mode approves publish_approved=true") {
    VehicleParameters verified_params = adapter.vehicleParameters();
    verified_params.provenance.status = ParameterStatus::kVerified;
    verified_params.provenance.allow_for_hard_constraints = true;
    GaeaTruckPlannerAdapter verified_adapter(
        std::make_shared<const VehicleParameters>(verified_params));

    auto req = makeValidRobotruckShadowRequest(pid);
    req.shadow_mode_only = false;
    req.allow_provisional_in_shadow_mode = false;
    const auto resp = verified_adapter.plan(req);
    REQUIRE(resp.verdict == FeasibilityVerdict::kPass);
    REQUIRE(resp.publish_approved);
    REQUIRE(resp.fallback_action == FallbackAction::kNone);
    REQUIRE_FALSE(resp.trajectory.empty());
  }
}

TEST_CASE("WP3.3 Fault injection matrix rejects stale/invalid/mismatched/timed-out requests",
          "[p3][fault_injection]") {
  const std::string yaml_path =
      std::string(TRUCK_DYNAMIC_MINCO_SOURCE_DIR) +
      "/config/robotruck_hr_empty_trailer_identified.yaml";
  auto adapter_res = GaeaTruckPlannerAdapter::createFromYaml(yaml_path);
  REQUIRE(adapter_res.ok());
  const auto& adapter = **adapter_res.value;
  const std::string pid = adapter.vehicleParameters().parameter_set_id;

  SECTION("Missing or invalid trailer angle triggers UNCERTAIN + controlled deceleration") {
    auto req = makeValidRobotruckShadowRequest(pid);
    req.trailer_angle.valid_for_control = false;
    const auto resp = adapter.plan(req);
    REQUIRE(resp.verdict == FeasibilityVerdict::kUncertain);
    REQUIRE(resp.error_code == ErrorCode::kInvalidInputState);
    REQUIRE_FALSE(resp.publish_approved);
    REQUIRE(resp.trajectory.empty());
    REQUIRE(resp.fallback_action == FallbackAction::kControlledDeceleration);
  }

  SECTION("Stale localization timestamp triggers STALE_STATE") {
    auto req = makeValidRobotruckShadowRequest(pid);
    req.localization.timestamp_sec = 99.0;  // 1.0 s stale > 0.20 s
    const auto resp = adapter.plan(req);
    REQUIRE(resp.verdict == FeasibilityVerdict::kFail);
    REQUIRE(resp.error_code == ErrorCode::kStaleState);
    REQUIRE_FALSE(resp.publish_approved);
    REQUIRE(resp.trajectory.empty());
  }

  SECTION("Coordinate frame mismatch (NED != ENU) triggers INVALID_INPUT_STATE + safe stop") {
    auto req = makeValidRobotruckShadowRequest(pid);
    req.localization.frame_id = "NED";
    const auto resp = adapter.plan(req);
    REQUIRE(resp.verdict == FeasibilityVerdict::kFail);
    REQUIRE(resp.error_code == ErrorCode::kInvalidInputState);
    REQUIRE(resp.fallback_action == FallbackAction::kHoldSafeStop);
    REQUIRE(resp.trajectory.empty());
  }

  SECTION("Vehicle parameter version mismatch triggers INVALID_VEHICLE_PARAMETER") {
    auto req = makeValidRobotruckShadowRequest("wrong-param-set-v99");
    const auto resp = adapter.plan(req);
    REQUIRE(resp.verdict == FeasibilityVerdict::kFail);
    REQUIRE(resp.error_code == ErrorCode::kInvalidVehicleParameter);
    REQUIRE(resp.fallback_action == FallbackAction::kRejectOutput);
    REQUIRE(resp.trajectory.empty());
  }

  SECTION("Low road friction confidence triggers UNCERTAIN (never fake PASS)") {
    auto req = makeValidRobotruckShadowRequest(pid);
    req.road_friction.confidence = 0.10;
    const auto resp = adapter.plan(req);
    REQUIRE(resp.verdict == FeasibilityVerdict::kUncertain);
    REQUIRE_FALSE(resp.publish_approved);
    REQUIRE(resp.trajectory.empty());
  }

  SECTION("Compute budget exhaustion returns SOLVER_TIMEOUT with empty trajectory") {
    auto req = makeValidRobotruckShadowRequest(pid);
    req.compute_budget_ms = 0.001;  // Impossible 1 microsecond budget
    const auto resp = adapter.plan(req);
    REQUIRE(resp.verdict == FeasibilityVerdict::kFail);
    REQUIRE(resp.error_code == ErrorCode::kSolverTimeout);
    REQUIRE(resp.budget_exceeded);
    REQUIRE_FALSE(resp.publish_approved);
    REQUIRE(resp.trajectory.empty());
  }

  SECTION("Hard obstacle on path returns FAIL + HOLD_SAFE_STOP") {
    auto req = makeValidRobotruckShadowRequest(pid);
    req.collision_scene.circles.push_back(
        {"hard_obs", Eigen::Vector2d(28.0, 1.75), 1.5});
    const auto resp = adapter.plan(req);
    REQUIRE(resp.verdict == FeasibilityVerdict::kFail);
    REQUIRE_FALSE(resp.publish_approved);
    REQUIRE(resp.trajectory.empty());
    REQUIRE(resp.fallback_action == FallbackAction::kHoldSafeStop);
  }
}

TEST_CASE("WP3.2 Thread safety: 4 concurrent threads share immutable GaeaTruckPlannerAdapter",
          "[p3][thread_safety]") {
  const std::string yaml_path =
      std::string(TRUCK_DYNAMIC_MINCO_SOURCE_DIR) +
      "/config/robotruck_hr_empty_trailer_identified.yaml";
  auto adapter_res = GaeaTruckPlannerAdapter::createFromYaml(yaml_path);
  REQUIRE(adapter_res.ok());
  const auto& adapter = **adapter_res.value;
  const std::string pid = adapter.vehicleParameters().parameter_set_id;

  constexpr int kThreads = 4;
  constexpr int kItersPerThread = 10;
  std::atomic<int> pass_count{0};
  std::vector<double> final_xs(kThreads, 0.0);

  std::vector<std::thread> workers;
  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&, t]() {
      auto req = makeValidRobotruckShadowRequest(pid);
      for (int i = 0; i < kItersPerThread; ++i) {
        const auto resp = adapter.plan(req);
        if (resp.verdict == FeasibilityVerdict::kPass &&
            !resp.trajectory.empty()) {
          pass_count.fetch_add(1, std::memory_order_relaxed);
          final_xs[t] = resp.trajectory.back().x_tractor_cg_m;
        }
      }
    });
  }
  for (auto& th : workers) {
    th.join();
  }

  REQUIRE(pass_count.load() == kThreads * kItersPerThread);
  for (int t = 1; t < kThreads; ++t) {
    CHECK(std::abs(final_xs[t] - final_xs[0]) < 1e-12);
  }
}
