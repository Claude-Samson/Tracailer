#pragma once

#include <Eigen/Core>
#include <memory>
#include <optional>
#include <string>

#include "truck_dynamic_minco/actuator/actuator_model.hpp"
#include "truck_dynamic_minco/common/error_code.hpp"
#include "truck_dynamic_minco/common/types.hpp"
#include "truck_dynamic_minco/tire/load_transfer.hpp"
#include "truck_dynamic_minco/tire/tire_model.hpp"
#include "truck_dynamic_minco/vehicle_model/planar_4dof_dynamics.hpp"

namespace truck_dynamic_minco {

struct TruckModelOptions {
  TireModelType tire_model_type{TireModelType::kLinear};
  bool enable_quasi_static_load_transfer{true};
  bool enable_rolling_resistance{true};
  int load_transfer_fixed_point_iters{6};
};

// Full continuous dynamic state: 4 generalized coordinates + 4 generalized velocities
// + actual steering angle + actual total longitudinal force.
struct ExtendedTruckState {
  GeneralizedCoordinates q{GeneralizedCoordinates::Zero()};
  GeneralizedVelocity qdot{GeneralizedVelocity::Zero()};
  double steering_actual_rad{0.0};
  double longitudinal_force_actual_n{0.0};
  double time_sec{0.0};
};

struct TruckControlCommand {
  double steering_command_rad{0.0};
  double longitudinal_force_command_n{0.0};
  // Optional road friction mu override (uses params.road.friction_estimate if nullopt).
  std::optional<double> road_friction_mu_override{std::nullopt};
};

struct AxleDynamicsSnapshot {
  Eigen::Vector2d contact_velocity_world_mps{Eigen::Vector2d::Zero()};
  Eigen::Vector2d contact_velocity_wheel_mps{Eigen::Vector2d::Zero()};
  double slip_angle_rad{0.0};
  TireEvalOutput tire{};
  AxleNormalLoadState normal_load{};
};

// Full observable snapshot matching docs/truck_dynamic_minco/01_VEHICLE_MODEL_SPEC.md §10.
struct TruckDynamicsSnapshot {
  ExtendedTruckState state{};
  DynamicsEvaluation rigid_body{};
  SteeringActuatorOutput steering_actuator{};
  AxleLongitudinalForceAllocation longitudinal_allocation{};
  VehicleNormalLoadReport load_report{};

  AxleDynamicsSnapshot tractor_front{};
  AxleDynamicsSnapshot tractor_drive{};
  AxleDynamicsSnapshot trailer_axle{};

  // Body-frame velocities and body sideslip angles [rad].
  Eigen::Vector2d tractor_body_vel_mps{Eigen::Vector2d::Zero()};
  Eigen::Vector2d trailer_body_vel_mps{Eigen::Vector2d::Zero()};
  double tractor_sideslip_rad{0.0};
  double trailer_sideslip_rad{0.0};

  // Articulation state (unwrapped raw and wrapped).
  double articulation_angle_raw_rad{0.0};
  double articulation_angle_wrapped_rad{0.0};
  double articulation_rate_radps{0.0};

  // Aggregate constraint-screening observables.
  double max_tire_friction_utilization{0.0};
  double min_axle_normal_load_n{0.0};
  double min_wheel_normal_load_n{0.0};
  double max_abs_load_transfer_ratio{0.0};
  bool any_tire_saturated{false};
  bool any_tire_exceeds_linear_region{false};
  bool any_wheel_unloaded{false};

  std::string vehicle_parameter_id{};
  std::string tire_model_name{};
};

// Closed-loop single-articulated heavy truck dynamic plant (WP0.1-WP0.4 integration).
class ArticulatedTruckModel {
 public:
  ArticulatedTruckModel(const VehicleParameters& params,
                        TruckModelOptions options = {});

  const VehicleParameters& parameters() const noexcept { return params_; }
  const TruckModelOptions& options() const noexcept { return options_; }
  const Planar4DofDynamics& dynamics() const noexcept { return dynamics_; }
  const HitchKinematics& hitch() const noexcept { return dynamics_.hitch(); }
  const TireModel& tireModel() const noexcept { return *tire_model_; }
  const SteeringActuatorModel& steeringActuator() const noexcept {
    return steering_actuator_;
  }
  const LongitudinalActuatorModel& longitudinalActuator() const noexcept {
    return longitudinal_actuator_;
  }

  // Evaluate instantaneous state derivatives and all dynamic observables.
  Result<TruckDynamicsSnapshot> evaluate(
      const ExtendedTruckState& state,
      const TruckControlCommand& cmd) const noexcept;

  // Advance the full extended state (q, qdot, delta, Fx_actual) over dt_s using RK4.
  Result<ExtendedTruckState> stepRK4(const ExtendedTruckState& state,
                                     const TruckControlCommand& cmd,
                                     double dt_s) const noexcept;

  // Exact RK4 step reusing a pre-evaluated k1 snapshot at `state` (avoids duplicate k1 eval).
  Result<ExtendedTruckState> stepRK4WithInitialSnapshot(
      const ExtendedTruckState& state, const TruckControlCommand& cmd,
      const TruckDynamicsSnapshot& k1_snap, double dt_s) const noexcept;

 private:
  // Allocation-free derivative kernel for RK4 intermediate stages k2, k3, k4 (WP3.2).
  Status evaluateDerivativesOnly(const ExtendedTruckState& state,
                                 const TruckControlCommand& cmd,
                                 GeneralizedAcceleration* out_qddot,
                                 double* out_steer_rate) const noexcept;

  VehicleParameters params_;
  TruckModelOptions options_;
  Planar4DofDynamics dynamics_;
  QuasiStaticLoadTransfer load_transfer_;
  SteeringActuatorModel steering_actuator_;
  LongitudinalActuatorModel longitudinal_actuator_;
  std::unique_ptr<TireModel> tire_model_;
};

}  // namespace truck_dynamic_minco
