#pragma once

#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "truck_dynamic_minco/collision/body_collision.hpp"
#include "truck_dynamic_minco/common/error_code.hpp"
#include "truck_dynamic_minco/common/types.hpp"
#include "truck_dynamic_minco/speed_optimizer/speed_profile_optimizer.hpp"
#include "truck_dynamic_minco/vehicle_model/articulated_truck_model.hpp"

namespace truck_dynamic_minco {

struct PeakObservedMetric {
  double value{0.0};
  double time_sec{0.0};
  double arc_length_m{0.0};
};

// Hard constraint thresholds and governance configuration for DynamicFeasibilityValidator.
// NOTE: All numerical defaults here are conservative engineering prototype values; for real-vehicle
// deployment, every threshold MUST come from OEM/field/approved safety requirements.
struct FeasibilityValidationConfig {
  // Independent fine integration time step [s] (must be finer than reference sampling).
  double integration_dt_s{0.0025};
  // Swept collision corner step size [m].
  double collision_sweep_step_m{0.10};
  // Minimum required obstacle/road clearance margin [m].
  double collision_safety_margin_m{0.0};

  // Hard dynamic limits.
  double max_tire_friction_utilization{0.92};
  double max_abs_articulation_rad{1.15};       // ~66 deg hard jackknife limit
  double max_abs_articulation_rate_radps{0.75};
  double max_abs_lateral_accel_mps2{3.2};
  double max_abs_yaw_rate_radps{0.60};
  // Quasi-static LTR screening threshold (ADR-005: screening only, not full rollover certification).
  double max_abs_load_transfer_ratio{0.85};
  // Closed-loop tracking error bounds proving the candidate controller can follow the trajectory.
  double max_lateral_tracking_error_m{0.65};
  double max_heading_tracking_error_rad{0.25};

  // Governance & uncertainty gates.
  double min_road_friction_confidence{0.50};
  // By default, provisional/unverified vehicle parameters yield UNCERTAIN (never PASS).
  // Set true ONLY for offline prototype evaluation; report always records provisional_parameters_used.
  bool allow_provisional_prototype_pass{false};
  // Optional road friction override (uses params.road.friction_estimate if nullopt).
  std::optional<double> road_friction_mu_override{std::nullopt};
  std::optional<double> road_friction_confidence_override{std::nullopt};
};

struct ValidationInputState {
  ExtendedTruckState state{};
  SignalQuality tractor_pose_quality{SignalQuality::kMeasured};
  SignalQuality trailer_yaw_quality{SignalQuality::kMeasured};
  SignalQuality steering_quality{SignalQuality::kMeasured};
  double state_age_sec{0.0};
  double max_allowed_state_age_sec{0.20};
};

struct DetailedFeasibilityReport {
  DynamicFeasibilityReport summary{};

  PeakObservedMetric peak_friction_utilization{};
  PeakObservedMetric peak_articulation_rad{};
  PeakObservedMetric peak_articulation_rate_radps{};
  PeakObservedMetric peak_lateral_accel_mps2{};
  PeakObservedMetric peak_yaw_rate_radps{};
  PeakObservedMetric peak_steering_angle_rad{};
  PeakObservedMetric peak_steering_rate_radps{};
  PeakObservedMetric peak_ltr{};
  PeakObservedMetric peak_lateral_tracking_error_m{};
  PeakObservedMetric peak_heading_tracking_error_rad{};

  double min_wheel_normal_load_n{std::numeric_limits<double>::infinity()};
  double min_road_clearance_m{std::numeric_limits<double>::infinity()};
  double worst_dynamic_violation_arc_length_m{0.0};
  bool any_wheel_unloaded{false};
  bool any_tire_saturated{false};
  bool provisional_parameters_used{true};

  // Recorded closed-loop simulated trajectory points (decimated for diagnostics/output).
  std::vector<DynamicTrajectoryPoint> closed_loop_trajectory{};
};

// Independent closed-loop dynamic feasibility validator (WP1.4).
// Re-integrates the candidate trajectory on a finer grid through the full P0 Fiala + actuator +
// load-transfer 4-DOF model and independently verifies full-body swept collision & road boundaries.
class DynamicFeasibilityValidator {
 public:
  static constexpr const char* kModelVersion = "p0_4dof_fiala_qs_lt_v1";
  static constexpr const char* kValidatorVersion = "p1_indep_rk4_sat_v1";

  explicit DynamicFeasibilityValidator(const VehicleParameters& params);

  DetailedFeasibilityReport validate(
      const SpeedProfileResult& reference_profile,
      const ValidationInputState& initial_input,
      const CollisionScene& scene,
      const FeasibilityValidationConfig& config = {}) const;

 private:
  VehicleParameters params_;
  ArticulatedTruckModel plant_;
  ArticulatedCollisionChecker collision_checker_;
};

}  // namespace truck_dynamic_minco
