#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <string>
#include <vector>

#include "truck_dynamic_minco/common/math_utils.hpp"
#include "truck_dynamic_minco/common/parameter_loader.hpp"
#include "truck_dynamic_minco/feasibility/stage_a_planner.hpp"

using namespace truck_dynamic_minco;

namespace {

VehicleParameters loadRefParams() {
  const std::string path = std::string(TRUCK_DYNAMIC_MINCO_SOURCE_DIR) +
                           "/config/provisional_heavy_truck_ref.yaml";
  const auto res = loadVehicleParametersFromFile(path);
  REQUIRE(res.ok());
  return *res.value;
}

ValidationInputState makeAlignedInitState(const Eigen::Vector2d& p0,
                                          double yaw0, double vx0) {
  ValidationInputState in;
  in.state.q = GeneralizedCoordinates(p0.x(), p0.y(), yaw0, yaw0);
  in.state.qdot = GeneralizedVelocity(vx0 * std::cos(yaw0),
                                      vx0 * std::sin(yaw0), 0.0, 0.0);
  in.state.steering_actual_rad = 0.0;
  in.state.longitudinal_force_actual_n = 2700.0;
  in.tractor_pose_quality = SignalQuality::kMeasured;
  in.trailer_yaw_quality = SignalQuality::kMeasured;
  in.steering_quality = SignalQuality::kMeasured;
  in.state_age_sec = 0.01;
  return in;
}

}  // namespace

TEST_CASE("WP1.3 SpeedProfileOptimizer enforces active corner slowdown and rejects unbrakable entry speeds",
          "[wp1.3][speed_opt]") {
  const VehicleParameters params = loadRefParams();
  const SpeedProfileOptimizer opt(params);

  // 90-degree intersection turn with ~16 m effective radius.
  const std::vector<Eigen::Vector2d> waypoints = {
      {0.0, 0.0}, {40.0, 0.0}, {58.0, 5.0}, {63.0, 22.0}, {63.0, 60.0},
  };
  const auto poly = SingleTrailerPathBuilder::fitQuintic2DPath(
      waypoints, 0.0, 0.5 * kPi, 1.0);
  REQUIRE(poly.ok());
  const auto path = SingleTrailerPathBuilder::sampleAndPropagateTrailer(
      *poly.value, params.geometry, 0.0, 0.5);
  REQUIRE(path.ok());

  SECTION("80 km/h road limit actively decelerates before sharp intersection apex") {
    SpeedProfileConfig cfg;
    cfg.road_speed_limit_mps = 80.0 / 3.6;  // 22.22 m/s
    cfg.start_speed_mps = 12.0;
    cfg.terminal_speed_mps = 10.0;
    cfg.max_lateral_accel_mps2 = 2.0;
    cfg.max_decel_mps2 = 2.5;
    cfg.max_accel_mps2 = 1.0;

    const auto res = opt.optimize(*path.value, cfg);
    REQUIRE(res.ok());
    const auto& prof = *res.value;

    // Must actively slow down far below 60-80 km/h inside the sharp turn!
    REQUIRE(prof.min_speed_mps < 7.5);
    REQUIRE(prof.samples.front().speed_mps == Catch::Approx(12.0).margin(0.2));
    REQUIRE(prof.samples.back().speed_mps <= 10.0 + 0.1);
    REQUIRE(prof.max_abs_accel_mps2 <= cfg.max_decel_mps2 + 0.15);
    // Every point respects its upper curvature/road cap.
    for (const auto& s : prof.samples) {
      REQUIRE(s.speed_mps <= s.speed_cap_mps + 1e-6);
    }
  }

  SECTION("Excessive entry speed that cannot brake before sharp turn is explicitly rejected") {
    SpeedProfileConfig cfg;
    cfg.road_speed_limit_mps = 25.0;
    cfg.start_speed_mps = 24.0;  // far too fast to brake in 40 m at 1.5 m/s^2
    cfg.max_decel_mps2 = 1.5;
    cfg.max_lateral_accel_mps2 = 1.5;

    const auto res = opt.optimize(*path.value, cfg);
    REQUIRE_FALSE(res.ok());
    REQUIRE(res.status.code == ErrorCode::kNoDynamicFeasibleSpeedProfile);
  }
}

TEST_CASE("WP1.4 Governance gates: provisional parameters, missing trailer yaw, stale state, low friction confidence",
          "[wp1.4][governance]") {
  const VehicleParameters params = loadRefParams();
  const SpeedProfileOptimizer spd_opt(params);
  const DynamicFeasibilityValidator validator(params);

  const std::vector<Eigen::Vector2d> waypoints = {
      {0.0, 0.0}, {40.0, 0.0}, {80.0, 0.0},
  };
  const auto poly = SingleTrailerPathBuilder::fitQuintic2DPath(waypoints, 0.0, 0.0);
  REQUIRE(poly.ok());
  const auto path = SingleTrailerPathBuilder::sampleAndPropagateTrailer(
      *poly.value, params.geometry, 0.0, 1.0);
  REQUIRE(path.ok());

  SpeedProfileConfig scfg;
  scfg.road_speed_limit_mps = 18.0;
  scfg.start_speed_mps = 18.0;
  const auto prof = spd_opt.optimize(*path.value, scfg);
  REQUIRE(prof.ok());

  CollisionScene empty_scene;
  ValidationInputState init = makeAlignedInitState({0.0, 0.0}, 0.0, 18.0);

  SECTION("Default strict governance returns UNCERTAIN for provisional parameters (never PASS)") {
    FeasibilityValidationConfig vcfg;
    vcfg.allow_provisional_prototype_pass = false;
    vcfg.road_friction_confidence_override = 0.90;
    const auto rep = validator.validate(*prof.value, init, empty_scene, vcfg);
    REQUIRE(rep.provisional_parameters_used);
    REQUIRE(rep.summary.verdict == FeasibilityVerdict::kUncertain);
    REQUIRE_FALSE(rep.summary.feasible());
  }

  SECTION("Missing trailer yaw returns UNCERTAIN") {
    ValidationInputState bad = init;
    bad.trailer_yaw_quality = SignalQuality::kMissing;
    FeasibilityValidationConfig vcfg;
    vcfg.allow_provisional_prototype_pass = true;
    vcfg.road_friction_confidence_override = 0.90;
    const auto rep = validator.validate(*prof.value, bad, empty_scene, vcfg);
    REQUIRE(rep.summary.verdict == FeasibilityVerdict::kUncertain);
  }

  SECTION("Stale input state returns FAIL with STALE_STATE") {
    ValidationInputState stale = init;
    stale.state_age_sec = 0.50;
    stale.max_allowed_state_age_sec = 0.20;
    FeasibilityValidationConfig vcfg;
    vcfg.allow_provisional_prototype_pass = true;
    vcfg.road_friction_confidence_override = 0.90;
    const auto rep = validator.validate(*prof.value, stale, empty_scene, vcfg);
    REQUIRE(rep.summary.verdict == FeasibilityVerdict::kFail);
    REQUIRE(rep.summary.failure_code == ErrorCode::kStaleState);
  }

  SECTION("Low road friction confidence returns UNCERTAIN") {
    FeasibilityValidationConfig vcfg;
    vcfg.allow_provisional_prototype_pass = true;
    vcfg.min_road_friction_confidence = 0.60;
    vcfg.road_friction_confidence_override = 0.20;
    const auto rep = validator.validate(*prof.value, init, empty_scene, vcfg);
    REQUIRE(rep.summary.verdict == FeasibilityVerdict::kUncertain);
  }
}

TEST_CASE("WP1.4 Scenario E1 (70 km/h lane change): same path PASS on dry road vs FAIL on icy road",
          "[wp1.4][scenario][E1]") {
  const VehicleParameters params = loadRefParams();
  const SpeedProfileOptimizer spd_opt(params);
  const DynamicFeasibilityValidator validator(params);

  // Smooth monotone 100 m urban arterial lane change (+3.5 m lateral shift) at 70 km/h (~19.44 m/s).
  // Using 3 waypoints avoids artificial spline ringing from over-clamped flat segments.
  const std::vector<Eigen::Vector2d> waypoints = {
      {0.0, 0.0}, {50.0, 1.75}, {100.0, 3.5},
  };
  const auto poly = SingleTrailerPathBuilder::fitQuintic2DPath(waypoints, 0.0, 0.0);
  REQUIRE(poly.ok());
  const auto path = SingleTrailerPathBuilder::sampleAndPropagateTrailer(
      *poly.value, params.geometry, 0.0, 0.5);
  REQUIRE(path.ok());

  const double v_70kph = 70.0 / 3.6;
  SpeedProfileConfig scfg;
  scfg.road_speed_limit_mps = v_70kph;
  scfg.start_speed_mps = v_70kph;
  scfg.max_lateral_accel_mps2 = 3.0;
  scfg.road_friction_mu_override = 0.80;
  const auto prof = spd_opt.optimize(*path.value, scfg);
  REQUIRE(prof.ok());

  CollisionScene scene;
  RoadCorridor road;
  road.centerline_m = {Eigen::Vector2d(-25.0, 1.75), Eigen::Vector2d(130.0, 1.75)};
  road.left_width_m = {4.0, 4.0};
  road.right_width_m = {4.0, 4.0};
  scene.road_corridor = road;

  ValidationInputState init = makeAlignedInitState({0.0, 0.0}, 0.0, v_70kph);

  // Case 1: Dry road (mu = 0.80) -> prototype PASS.
  FeasibilityValidationConfig dry_cfg;
  dry_cfg.allow_provisional_prototype_pass = true;
  dry_cfg.road_friction_mu_override = 0.80;
  dry_cfg.road_friction_confidence_override = 0.90;
  const auto dry_rep = validator.validate(*prof.value, init, scene, dry_cfg);
  INFO("E1 dry failure_code=" << toString(dry_rep.summary.failure_code)
       << " util=" << dry_rep.summary.max_tire_friction_utilization
       << " ay=" << dry_rep.summary.max_abs_lateral_accel_mps2
       << " ltr=" << dry_rep.summary.max_load_transfer_ratio
       << " elat=" << dry_rep.peak_lateral_tracking_error_m.value
       << " epsi=" << dry_rep.peak_heading_tracking_error_rad.value
       << " beta=" << dry_rep.summary.max_abs_articulation_rad
       << " road_clr=" << dry_rep.min_road_clearance_m);
  for (const auto& vc : dry_rep.summary.violated_constraints) {
    INFO("E1 dry violation: " << vc);
  }
  REQUIRE(dry_rep.summary.verdict == FeasibilityVerdict::kPass);
  REQUIRE(dry_rep.summary.max_tire_friction_utilization < 0.70);
  REQUIRE(dry_rep.peak_lateral_tracking_error_m.value < 0.40);
  REQUIRE_FALSE(dry_rep.closed_loop_trajectory.empty());

  // Case 2: Exact same trajectory evaluated on icy road (mu = 0.08) -> MUST BE REJECTED (FAIL)!
  FeasibilityValidationConfig ice_cfg = dry_cfg;
  ice_cfg.road_friction_mu_override = 0.08;
  const auto ice_rep = validator.validate(*prof.value, init, scene, ice_cfg);
  REQUIRE(ice_rep.summary.verdict == FeasibilityVerdict::kFail);
  REQUIRE(ice_rep.summary.failure_code == ErrorCode::kTireForceLimit);
  REQUIRE(ice_rep.summary.max_tire_friction_utilization >
          dry_rep.summary.max_tire_friction_utilization);
}

TEST_CASE("WP1.4 StageAPlanner: S-curve automatic speed fallback (E3), intersection slowdown (E4), and obstacle rejection (E6)",
          "[wp1.4][stage_a]") {
  const VehicleParameters params = loadRefParams();
  const StageAPlanner planner(params);

  SECTION("E3 Continuous S-curve: optimistic initial speed triggers fallback speed reduction and succeeds") {
    const std::vector<Eigen::Vector2d> waypoints = {
        {0.0, 0.0},   {25.0, 0.0},  {50.0, 4.5},
        {80.0, 0.0},  {110.0, -4.5}, {140.0, 0.0},
    };
    CollisionScene scene;
    ValidationInputState init = makeAlignedInitState({0.0, 0.0}, 0.0, 14.0);

    StageAPlanConfig cfg;
    cfg.speed_config.road_speed_limit_mps = 22.0;  // optimistic ~79 km/h target
    cfg.speed_config.start_speed_mps = 14.0;
    cfg.speed_config.max_lateral_accel_mps2 = 4.5;  // intentionally aggressive initial envelope
    cfg.speed_config.friction_budget_ratio = 0.90;
    cfg.speed_config.lateral_friction_ratio = 0.85;
    cfg.validation_config.allow_provisional_prototype_pass = true;
    cfg.validation_config.road_friction_mu_override = 0.75;
    cfg.validation_config.road_friction_confidence_override = 0.90;
    cfg.validation_config.max_abs_lateral_accel_mps2 = 2.2;  // stricter validator gate
    cfg.validation_config.max_abs_load_transfer_ratio = 0.60;
    cfg.max_speed_fallback_attempts = 6;
    cfg.fallback_speed_reduction_factor = 0.75;

    const auto res = planner.plan(waypoints, 0.0, 0.0, init, scene, cfg);
    INFO("E3 failure_code=" << toString(res.error_code)
         << " attempts=" << res.attempts_used
         << " scale=" << res.applied_global_speed_scale
         << " min_v=" << res.speed_profile.min_speed_mps
         << " max_v=" << res.speed_profile.max_speed_mps
         << " util=" << res.feasibility_report.summary.max_tire_friction_utilization
         << " ay=" << res.feasibility_report.summary.max_abs_lateral_accel_mps2
         << " ltr=" << res.feasibility_report.summary.max_load_transfer_ratio
         << " elat=" << res.feasibility_report.peak_lateral_tracking_error_m.value
         << " epsi=" << res.feasibility_report.peak_heading_tracking_error_rad.value);
    for (const auto& vc : res.feasibility_report.summary.violated_constraints) {
      INFO("E3 violation: " << vc);
    }
    REQUIRE(res.verdict == FeasibilityVerdict::kPass);
    REQUIRE(res.attempts_used >= 2);
    REQUIRE(res.applied_global_speed_scale < 1.0);
    REQUIRE(res.feasibility_report.summary.max_abs_lateral_accel_mps2 <= 2.2 + 1e-6);
    REQUIRE(res.feasibility_report.summary.max_load_transfer_ratio <= 0.60 + 1e-6);
  }

  SECTION("E4 Urban intersection 90-degree turn: active deceleration passes independent validation") {
    const std::vector<Eigen::Vector2d> waypoints = {
        {0.0, 0.0}, {35.0, 0.0}, {55.0, 6.0}, {61.0, 26.0}, {61.0, 65.0},
    };
    CollisionScene scene;
    ValidationInputState init = makeAlignedInitState({0.0, 0.0}, 0.0, 10.0);

    StageAPlanConfig cfg;
    cfg.speed_config.road_speed_limit_mps = 18.0;
    cfg.speed_config.start_speed_mps = 10.0;
    cfg.speed_config.max_lateral_accel_mps2 = 1.6;
    cfg.speed_config.max_decel_mps2 = 2.5;
    cfg.validation_config.allow_provisional_prototype_pass = true;
    cfg.validation_config.road_friction_mu_override = 0.80;
    cfg.validation_config.road_friction_confidence_override = 0.90;
    cfg.validation_config.max_lateral_tracking_error_m = 0.85;

    const auto res = planner.plan(waypoints, 0.0, 0.5 * kPi, init, scene, cfg);
    REQUIRE(res.verdict == FeasibilityVerdict::kPass);
    REQUIRE(res.speed_profile.min_speed_mps < 7.0);
    REQUIRE(res.feasibility_report.summary.max_abs_articulation_rad > 0.20);
    REQUIRE(res.feasibility_report.summary.max_abs_articulation_rad <
            cfg.validation_config.max_abs_articulation_rad);
  }

  SECTION("E6 Obstacle blocking trailer path is strictly rejected (never relaxed to PASS)") {
    const std::vector<Eigen::Vector2d> waypoints = {
        {0.0, 0.0}, {30.0, 0.0}, {60.0, 0.0},
    };
    CollisionScene scene;
    scene.circles.push_back(CircleObstacle{"blocking_car", Eigen::Vector2d(35.0, 0.5), 1.0});

    ValidationInputState init = makeAlignedInitState({0.0, 0.0}, 0.0, 15.0);
    StageAPlanConfig cfg;
    cfg.speed_config.road_speed_limit_mps = 15.0;
    cfg.speed_config.start_speed_mps = 15.0;
    cfg.validation_config.allow_provisional_prototype_pass = true;
    cfg.validation_config.road_friction_confidence_override = 0.90;

    const auto res = planner.plan(waypoints, 0.0, 0.0, init, scene, cfg);
    REQUIRE(res.verdict == FeasibilityVerdict::kFail);
    REQUIRE((res.error_code == ErrorCode::kTractorCollision ||
             res.error_code == ErrorCode::kTrailerCollision ||
             res.error_code == ErrorCode::kSweepCollision));
  }
}
