#pragma once

#include <Eigen/Core>
#include <cstdint>
#include <string>
#include <vector>

#include "truck_dynamic_minco/common/error_code.hpp"

namespace truck_dynamic_minco {

// Generalized coordinates: q = [X1, Y1, psi1, psi2]^T
//   q(0): X1   - tractor CG world X [m]
//   q(1): Y1   - tractor CG world Y [m]
//   q(2): psi1 - tractor yaw angle in world frame [rad], CCW positive
//   q(3): psi2 - trailer yaw angle in world frame [rad], CCW positive
using GeneralizedCoordinates = Eigen::Vector4d;
using GeneralizedVelocity = Eigen::Vector4d;
using GeneralizedAcceleration = Eigen::Vector4d;

constexpr int kGeneralizedDof = 4;

// Coordinate index constants for readability and safety.
constexpr int kIdxTractorX = 0;
constexpr int kIdxTractorY = 1;
constexpr int kIdxTractorYaw = 2;
constexpr int kIdxTrailerYaw = 3;

// Explicit validity/quality flag; missing data must never be silently zeroed.
enum class SignalQuality {
  kMissing = 0,
  kEstimatedLowConfidence,
  kEstimatedNominal,
  kMeasured,
};

enum class FeasibilityVerdict {
  kPass = 0,
  kFail,
  kUncertain,
};

enum class ParameterStatus {
  kUnverified = 0,
  kProvisional,
  kVerified,
};

inline const char* toString(ParameterStatus status) noexcept {
  switch (status) {
    case ParameterStatus::kUnverified:
      return "unverified";
    case ParameterStatus::kProvisional:
      return "provisional";
    case ParameterStatus::kVerified:
      return "verified";
  }
  return "unknown";
}

inline const char* toString(FeasibilityVerdict verdict) noexcept {
  switch (verdict) {
    case FeasibilityVerdict::kPass:
      return "PASS";
    case FeasibilityVerdict::kFail:
      return "FAIL";
    case FeasibilityVerdict::kUncertain:
      return "UNCERTAIN";
  }
  return "UNKNOWN";
}

struct Polygon2D {
  // Vertices in the local body frame (origin at body CG, +x forward, +y left),
  // ordered counterclockwise.
  std::vector<Eigen::Vector2d> vertices_m{};
};

struct AxleGroupGeometry {
  std::string name{};
  // Longitudinal position in parent rigid body CG frame (+x forward, -x rear) [m].
  double x_in_body_m{0.0};
  // Lateral offset in parent rigid body CG frame (+y left) [m], typically 0 for symmetric axle.
  double y_in_body_m{0.0};
  // Effective track width between left/right tire group centers [m].
  double track_width_m{0.0};
  // Effective tire rolling radius [m].
  double tire_radius_m{0.0};
  // Static normal load carried by this axle group on level ground [N].
  double static_normal_load_n{0.0};
};

struct VehicleGeometry {
  // l_h > 0: longitudinal distance from tractor CG rearward to fifth wheel [m].
  // Fifth wheel in tractor body frame is at (-tractor_cg_to_hitch_m, 0).
  double tractor_cg_to_hitch_m{0.0};
  // l_t > 0: longitudinal distance from trailer CG forward to fifth wheel [m].
  // Fifth wheel in trailer body frame is at (+trailer_cg_to_hitch_m, 0).
  double trailer_cg_to_hitch_m{0.0};

  // Tractor wheelbase (distance between front steer axle and drive axle group) [m].
  double tractor_wheelbase_m{0.0};
  // Tractor front steer axle x in tractor CG frame (> 0, forward of CG) [m].
  double tractor_front_axle_x_m{0.0};
  // Tractor drive axle group x in tractor CG frame (< 0, rearward of CG) [m].
  double tractor_drive_axle_x_m{0.0};
  // Trailer axle group x in trailer CG frame (< 0, rearward of trailer CG) [m].
  double trailer_axle_group_x_m{0.0};

  double tractor_width_m{0.0};
  double tractor_front_overhang_m{0.0};
  double tractor_rear_overhang_m{0.0};
  double trailer_length_m{0.0};
  double trailer_width_m{0.0};

  AxleGroupGeometry tractor_front_axle{};
  AxleGroupGeometry tractor_drive_axle_group{};
  AxleGroupGeometry trailer_axle_group{};

  Polygon2D tractor_body_polygon{};
  Polygon2D trailer_body_polygon{};

  // Convenience positive distances matching 01_VEHICLE_MODEL_SPEC / 06_PARAMETER_IDENTIFICATION.
  double a_f() const noexcept { return tractor_front_axle_x_m; }
  double b_r() const noexcept { return -tractor_drive_axle_x_m; }
  double b_t() const noexcept { return -trailer_axle_group_x_m; }
};

struct VehicleMassProperties {
  double tractor_mass_kg{0.0};
  double trailer_mass_kg{0.0};
  double tractor_yaw_inertia_kgm2{0.0};
  double trailer_yaw_inertia_kgm2{0.0};
  double tractor_cg_height_m{0.0};
  double trailer_cg_height_m{0.0};
};

struct AxleTireParameters {
  // Effective linear cornering stiffness C_alpha > 0 [N/rad] for the axle group.
  double cornering_stiffness_n_per_rad{0.0};
  // Valid linear slip angle envelope [rad] (for linear model applicability warning/checks).
  double linear_slip_angle_limit_rad{0.0};
  // Maximum longitudinal traction force capability [N] (>= 0; 0 for unpowered axles).
  double max_drive_force_n{0.0};
  // Maximum longitudinal braking force magnitude [N] (> 0).
  double max_brake_force_n{0.0};
  // Rolling resistance coefficient (dimensionless, >= 0).
  double rolling_resistance_coeff{0.0};
};

struct TireParameters {
  AxleTireParameters tractor_front{};
  AxleTireParameters tractor_drive_group{};
  AxleTireParameters trailer_axle_group{};
  // Low-speed regularization threshold v_eps > 0 [m/s] for slip angle calculation.
  double low_speed_vx_eps_mps{0.5};
};

struct SteeringActuatorParameters {
  // First-order time constant tau_delta > 0 [s].
  double time_constant_s{0.0};
  // Equivalent front-wheel steering angle limit [rad] (> 0).
  double max_steer_angle_rad{0.0};
  // Equivalent front-wheel steering command limit [rad] (> 0).
  double max_steer_command_rad{0.0};
  // Equivalent front-wheel steering rate limit [rad/s] (> 0).
  double max_steer_rate_radps{0.0};
  // Steering wheel angle to equivalent front wheel angle gear ratio (> 0).
  double steering_ratio{0.0};
};

struct LongitudinalActuatorParameters {
  // Total maximum propulsion force [N] (> 0).
  double max_total_drive_force_n{0.0};
  // Total maximum braking force magnitude [N] (> 0).
  double max_total_brake_force_n{0.0};
  // Maximum force rate of change [N/s] (> 0).
  double max_force_rate_nps{0.0};
  // Brake force distribution fractions across [tractor_front, tractor_drive, trailer_axle].
  // Must be non-negative and sum to 1.0.
  double brake_dist_tractor_front{0.0};
  double brake_dist_tractor_drive{0.0};
  double brake_dist_trailer_axle{0.0};
};

struct ActuatorParameters {
  SteeringActuatorParameters steering{};
  LongitudinalActuatorParameters longitudinal{};
};

struct RoadParameters {
  // Nominal road-tire friction coefficient estimate mu > 0.
  double friction_estimate{0.0};
  // Confidence score in [0, 1].
  double friction_confidence{0.0};
  // Timestamp of the friction estimate [s].
  double timestamp_sec{0.0};
};

struct ParameterProvenance {
  std::vector<std::string> source_documents{};
  std::string measurement_date{};
  std::string calibration_version{};
  std::string uncertainty_summary{};
  ParameterStatus status{ParameterStatus::kUnverified};
  bool allow_for_hard_constraints{false};
};

struct VehicleParameters {
  int schema_version{0};
  std::string vehicle_id{};
  std::string parameter_set_id{};
  std::string valid_from{};
  std::string source_revision{};
  std::string payload_condition{};

  VehicleGeometry geometry{};
  VehicleMassProperties mass_properties{};
  TireParameters tires{};
  ActuatorParameters actuators{};
  RoadParameters road{};
  ParameterProvenance provenance{};

  // Computed SHA-256 hex digest or canonical content hash when loaded from file/string.
  std::string content_checksum{};
};

// Complete state snapshot (03_SOFTWARE_ARCHITECTURE.md §3).
struct ArticulatedTruckState {
  double x_tractor_cg_m{0.0};
  double y_tractor_cg_m{0.0};
  double yaw_tractor_rad{0.0};
  double yaw_trailer_rad{0.0};

  double xdot_tractor_world_mps{0.0};
  double ydot_tractor_world_mps{0.0};
  double yaw_rate_tractor_radps{0.0};
  double yaw_rate_trailer_radps{0.0};

  // Equivalent front-wheel steering angle [rad], left positive.
  double steering_actual_rad{0.0};
  // beta = yaw_tractor_rad - yaw_trailer_rad [rad].
  double articulation_angle_rad{0.0};
  double timestamp_sec{0.0};

  SignalQuality tractor_pose_quality{SignalQuality::kMissing};
  SignalQuality trailer_yaw_quality{SignalQuality::kMissing};
  SignalQuality steering_quality{SignalQuality::kMissing};

  GeneralizedCoordinates q() const noexcept {
    return GeneralizedCoordinates(x_tractor_cg_m, y_tractor_cg_m,
                                  yaw_tractor_rad, yaw_trailer_rad);
  }

  GeneralizedVelocity qdot() const noexcept {
    return GeneralizedVelocity(xdot_tractor_world_mps, ydot_tractor_world_mps,
                               yaw_rate_tractor_radps, yaw_rate_trailer_radps);
  }
};

struct DynamicTrajectoryPoint {
  double time_from_start_sec{0.0};
  double x_tractor_cg_m{0.0};
  double y_tractor_cg_m{0.0};
  double yaw_tractor_rad{0.0};
  double x_trailer_cg_m{0.0};
  double y_trailer_cg_m{0.0};
  double yaw_trailer_rad{0.0};

  double vx_tractor_mps{0.0};
  double vy_tractor_mps{0.0};
  double yaw_rate_tractor_radps{0.0};
  double yaw_rate_trailer_radps{0.0};

  double ax_longitudinal_mps2{0.0};
  double ay_lateral_mps2{0.0};
  double steering_command_rad{0.0};
  double steering_actual_rad{0.0};
  double steering_rate_radps{0.0};

  double articulation_angle_rad{0.0};
  double articulation_rate_radps{0.0};
};

struct DynamicFeasibilityReport {
  FeasibilityVerdict verdict{FeasibilityVerdict::kFail};
  ErrorCode failure_code{ErrorCode::kOk};
  std::vector<std::string> violated_constraints{};

  double max_tire_friction_utilization{0.0};
  double max_abs_articulation_rad{0.0};
  double max_abs_articulation_rate_radps{0.0};
  double max_abs_lateral_accel_mps2{0.0};
  double max_abs_yaw_rate_radps{0.0};
  double max_abs_steering_rate_radps{0.0};
  double min_normal_load_n{0.0};
  double min_obstacle_clearance_m{0.0};
  double max_load_transfer_ratio{0.0};

  std::string vehicle_parameter_version{};
  std::string model_version{};
  std::string validator_version{};

  bool feasible() const noexcept { return verdict == FeasibilityVerdict::kPass; }
};

// Strict validation of parameter completeness, finiteness, units and physical consistency.
Status validateVehicleParameters(const VehicleParameters& params);

// Only verified parameters explicitly approved for hard constraints may back PASS decisions.
bool isEligibleForHardConstraints(const VehicleParameters& params) noexcept;

}  // namespace truck_dynamic_minco
