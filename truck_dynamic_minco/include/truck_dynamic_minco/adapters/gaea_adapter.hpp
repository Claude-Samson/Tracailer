#pragma once

#include <memory>
#include <string>
#include <vector>

#include "truck_dynamic_minco/collision/body_collision.hpp"
#include "truck_dynamic_minco/common/error_code.hpp"
#include "truck_dynamic_minco/common/types.hpp"
#include "truck_dynamic_minco/feasibility/stage_a_planner.hpp"

namespace truck_dynamic_minco {
namespace adapters {

// Explicit conservative fallback recommendations when verdict != PASS.
enum class FallbackAction {
  kNone = 0,
  kReduceSpeedAndReplan,
  kControlledDeceleration,
  kHoldSafeStop,
  kRejectOutput
};

const char* toString(FallbackAction action) noexcept;

// Decoupled Gaea/CyberRT localization DTO (matches /hirain/localization/global_pose semantics).
struct GaeaLocalizationMsg {
  double timestamp_sec{0.0};
  std::string frame_id{"ENU"};
  double x_rear_axle_m{0.0};
  double y_rear_axle_m{0.0};
  double yaw_rad{0.0};
  double yaw_rate_degps{0.0};
  double vx_body_mps{0.0};
  double vy_body_mps{0.0};
  bool valid{false};
};

// Decoupled Gaea/CyberRT chassis DTO (matches /rina/AD/uniform_chassis semantics).
struct GaeaChassisMsg {
  double timestamp_sec{0.0};
  double veh_spd_kph{0.0};
  double steer_whl_angle_deg{0.0};
  double steer_wheel_zero_bias_deg{0.0};
  double yaw_rate_radps{0.0};
  double veh_weight_kg{0.0};
  bool veh_weight_valid{false};
  bool valid{false};
};

// Decoupled Gaea/CyberRT trailer articulation DTO (matches trailer_hitch_fused semantics).
struct GaeaTrailerAngleMsg {
  double timestamp_sec{0.0};
  double beta_rad{0.0};  // beta = psi1 - psi2 (rad)
  double beta_rate_radps{0.0};
  double quality_score{0.0};  // [0, 1]
  bool valid_for_control{false};
};

// Decoupled Gaea/CyberRT road friction estimate with timestamp & confidence.
struct GaeaRoadFrictionMsg {
  double timestamp_sec{0.0};
  double mu_estimate{0.0};
  double confidence{0.0};  // [0, 1]
  bool valid{false};
};

struct GaeaPlanningRequest {
  double now_timestamp_sec{0.0};
  std::string expected_parameter_set_id{};
  double compute_budget_ms{50.0};
  double max_state_age_sec{0.20};
  double min_trailer_quality{0.50};
  double min_friction_confidence{0.30};

  // Strict governance default: provisional parameters CANNOT approve normal publishing.
  // Shadow-mode evaluation may explicitly opt in, while keeping publish_approved=false
  // unless parameters are verified OR explicitly flagged for offline SIL shadow studies.
  bool shadow_mode_only{false};
  bool allow_provisional_in_shadow_mode{false};

  GaeaLocalizationMsg localization{};
  GaeaChassisMsg chassis{};
  GaeaTrailerAngleMsg trailer_angle{};
  GaeaRoadFrictionMsg road_friction{};

  // Reference waypoints in ENU frame at tractor rear-axle center (converted by adapter to CG1).
  std::vector<Eigen::Vector2d> waypoints_rear_axle_enu_m{};
  double start_yaw_rad{0.0};
  double end_yaw_rad{0.0};
  double road_speed_limit_mps{10.0};
  double max_lateral_accel_mps2{2.2};

  CollisionScene collision_scene{};
  int max_speed_fallback_attempts{5};
};

struct GaeaPlanningResponse {
  FeasibilityVerdict verdict{FeasibilityVerdict::kFail};
  bool publish_approved{false};
  FallbackAction fallback_action{FallbackAction::kRejectOutput};
  ErrorCode error_code{ErrorCode::kOk};
  std::string failure_reason{};

  // Traceability versions (03_SOFTWARE_ARCHITECTURE §5).
  std::string vehicle_parameter_version{};
  std::string parameter_checksum{};
  std::string model_version{"planar_4dof_v1"};
  std::string validator_version{"independent_rk4_2p5ms_swept_v1"};
  std::string adapter_version{"gaea_adapter_p3_v1"};

  // Real-time budget & fallback telemetry (03_SOFTWARE_ARCHITECTURE §8).
  double elapsed_ms{0.0};
  double budget_ms{0.0};
  bool budget_exceeded{false};
  int fallback_attempts_used{0};

  // Populated ONLY when verdict == kPass (never returns unverified/stale trajectory on FAIL/TIMEOUT).
  std::vector<DynamicTrajectoryPoint> trajectory{};
  DynamicFeasibilityReport feasibility_summary{};
  double min_road_clearance_m{0.0};
};

// Stateless, thread-safe Gaea/CyberRT adapter wrapping StageAPlanner & DynamicFeasibilityValidator.
// Strictly delegates all fifth-wheel kinematics, 4-DOF dynamics, and collision checks to core.
class GaeaTruckPlannerAdapter {
 public:
  // Construct from an already validated immutable VehicleParameters snapshot.
  explicit GaeaTruckPlannerAdapter(
      std::shared_ptr<const VehicleParameters> immutable_params);

  // Factory helper loading and validating a YAML parameter set into an immutable adapter instance.
  static Result<std::unique_ptr<GaeaTruckPlannerAdapter>> createFromYaml(
      const std::string& yaml_path);

  const VehicleParameters& vehicleParameters() const noexcept { return *params_; }

  // Thread-safe planning entry point. Never mutates internal state and never caches/returns
  // previous trajectories upon timeout or failure.
  GaeaPlanningResponse plan(const GaeaPlanningRequest& request) const;

 private:
  std::shared_ptr<const VehicleParameters> params_;
  StageAPlanner planner_;
};

}  // namespace adapters
}  // namespace truck_dynamic_minco
