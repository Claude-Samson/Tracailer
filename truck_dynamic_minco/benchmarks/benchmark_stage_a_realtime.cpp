#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "truck_dynamic_minco/adapters/gaea_adapter.hpp"
#include "truck_dynamic_minco/common/parameter_loader.hpp"

using truck_dynamic_minco::CollisionScene;
using truck_dynamic_minco::FeasibilityVerdict;
using truck_dynamic_minco::adapters::GaeaPlanningRequest;
using truck_dynamic_minco::adapters::GaeaPlanningResponse;
using truck_dynamic_minco::adapters::GaeaTruckPlannerAdapter;

namespace {

struct BenchScenario {
  std::string id;
  std::string yaml_rel;
  std::vector<Eigen::Vector2d> waypoints;
  double speed_mps;
  double mu;
  double road_y_min;
  double road_y_max;
  std::vector<truck_dynamic_minco::CircleObstacle> circles;
};

double percentile(std::vector<double> vals, double q) {
  if (vals.empty()) return 0.0;
  std::sort(vals.begin(), vals.end());
  const double pos = q * static_cast<double>(vals.size() - 1);
  const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
  const std::size_t hi = std::min(vals.size() - 1, lo + 1);
  const double frac = pos - static_cast<double>(lo);
  return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

GaeaPlanningRequest buildRequest(const BenchScenario& sc,
                                 const std::string& param_set_id) {
  GaeaPlanningRequest req;
  req.now_timestamp_sec = 100.0;
  req.expected_parameter_set_id = param_set_id;
  req.compute_budget_ms = 100.0;
  req.shadow_mode_only = true;
  req.allow_provisional_in_shadow_mode = true;

  req.localization.timestamp_sec = 99.98;
  req.localization.frame_id = "ENU";
  req.localization.x_rear_axle_m = sc.waypoints.front().x();
  req.localization.y_rear_axle_m = sc.waypoints.front().y();
  req.localization.yaw_rad = 0.0;
  req.localization.yaw_rate_degps = 0.0;
  req.localization.vx_body_mps = sc.speed_mps;
  req.localization.vy_body_mps = 0.0;
  req.localization.valid = true;

  req.chassis.timestamp_sec = 99.99;
  req.chassis.veh_spd_kph = sc.speed_mps * 3.6;
  req.chassis.steer_whl_angle_deg = 0.0;
  req.chassis.steer_wheel_zero_bias_deg = 0.0;
  req.chassis.yaw_rate_radps = 0.0;
  req.chassis.valid = true;

  req.trailer_angle.timestamp_sec = 99.96;
  req.trailer_angle.beta_rad = 0.0;
  req.trailer_angle.beta_rate_radps = 0.0;
  req.trailer_angle.quality_score = 0.95;
  req.trailer_angle.valid_for_control = true;

  req.road_friction.timestamp_sec = 99.90;
  req.road_friction.mu_estimate = sc.mu;
  req.road_friction.confidence = 0.85;
  req.road_friction.valid = true;

  req.waypoints_rear_axle_enu_m = sc.waypoints;
  req.start_yaw_rad = 0.0;
  req.end_yaw_rad = 0.0;
  req.road_speed_limit_mps = sc.speed_mps;
  req.max_lateral_accel_mps2 = 2.5;

  const double y_mid = 0.5 * (sc.road_y_min + sc.road_y_max);
  const double half_w = 0.5 * (sc.road_y_max - sc.road_y_min);
  truck_dynamic_minco::RoadCorridor corridor;
  corridor.centerline_m = {
      Eigen::Vector2d(-25.0, y_mid),
      Eigen::Vector2d(sc.waypoints.back().x() + 30.0, y_mid),
  };
  corridor.left_width_m = {half_w, half_w};
  corridor.right_width_m = {half_w, half_w};
  req.collision_scene.road_corridor = corridor;
  req.collision_scene.circles = sc.circles;
  return req;
}

}  // namespace

int main(int argc, char** argv) {
  int num_iters = 100;
  if (argc >= 2) {
    num_iters = std::max(10, std::stoi(argv[1]));
  }
  const std::string src_dir = TRUCK_DYNAMIC_MINCO_SOURCE_DIR;

  const std::vector<BenchScenario> scenarios = {
      {"E1_46t_70kph_lane_change",
       "config/provisional_heavy_truck_ref.yaml",
       {{0.0, 0.0}, {50.0, 1.75}, {100.0, 3.5}},
       70.0 / 3.6,
       0.80,
       -2.25,
       5.75,
       {}},
      {"E3_46t_60kph_s_curve",
       "config/provisional_heavy_truck_ref.yaml",
       {{0.0, 0.0}, {40.0, 2.8}, {85.0, -2.8}, {125.0, 0.0}},
       60.0 / 3.6,
       0.80,
       -5.2,
       5.2,
       {}},
      {"E6_46t_65kph_obstacle_bypass",
       "config/provisional_heavy_truck_ref.yaml",
       {{0.0, 0.0}, {48.0, 3.5}, {96.0, 3.5}},
       65.0 / 3.6,
       0.80,
       -2.25,
       6.25,
       {{"obs_e6", Eigen::Vector2d(40.0, -0.3), 1.0}}},
      {"R1_robotruck_25kph_lane_shift",
       "config/robotruck_hr_empty_trailer_identified.yaml",
       {{0.0, 0.0}, {28.0, 1.75}, {56.0, 3.5}},
       25.0 / 3.6,
       0.75,
       -2.6,
       6.1,
       {}},
      {"R2_robotruck_32kph_s_bend",
       "config/robotruck_hr_empty_trailer_identified.yaml",
       {{0.0, 0.0}, {36.0, 2.5}, {74.0, -2.5}, {110.0, 0.0}},
       32.0 / 3.6,
       0.75,
       -5.6,
       5.6,
       {}},
      {"R3_robotruck_28kph_obstacle_bypass",
       "config/robotruck_hr_empty_trailer_identified.yaml",
       {{0.0, 0.0}, {40.0, 3.6}, {80.0, 3.6}},
       28.0 / 3.6,
       0.75,
       -2.6,
       6.8,
       {{"obs_r3", Eigen::Vector2d(32.0, -0.4), 0.9}}},
  };

  std::cout << "| 场景 | 迭代次数 | 裁决 | 回退次数 | P50 (ms) | P95 (ms) | P99 (ms) | Max (ms) |\n";
  std::cout << "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |\n";
  std::cout << std::fixed << std::setprecision(3);

  bool all_pass = true;
  for (const auto& sc : scenarios) {
    auto adapter_res =
        GaeaTruckPlannerAdapter::createFromYaml(src_dir + "/" + sc.yaml_rel);
    if (!adapter_res.ok()) {
      std::cerr << "Failed to load " << sc.yaml_rel << ": "
                << adapter_res.status.message << "\n";
      return 1;
    }
    const auto& adapter = **adapter_res.value;
    const auto req =
        buildRequest(sc, adapter.vehicleParameters().parameter_set_id);

    // Warm-up runs
    for (int w = 0; w < 5; ++w) {
      (void)adapter.plan(req);
    }

    std::vector<double> times_ms;
    times_ms.reserve(static_cast<std::size_t>(num_iters));
    GaeaPlanningResponse last_resp;
    for (int i = 0; i < num_iters; ++i) {
      const auto t0 = std::chrono::steady_clock::now();
      last_resp = adapter.plan(req);
      const double dt_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
      times_ms.push_back(dt_ms);
    }
    const bool ok_pass = (last_resp.verdict == FeasibilityVerdict::kPass);
    all_pass = all_pass && ok_pass;
    std::cout << "| `" << sc.id << "` | " << num_iters << " | "
              << (ok_pass ? "PASS (shadow)" : "FAIL") << " | "
              << last_resp.fallback_attempts_used << " | "
              << percentile(times_ms, 0.50) << " | "
              << percentile(times_ms, 0.95) << " | "
              << percentile(times_ms, 0.99) << " | "
              << percentile(times_ms, 1.00) << " |\n";
  }

  return all_pass ? 0 : 2;
}
