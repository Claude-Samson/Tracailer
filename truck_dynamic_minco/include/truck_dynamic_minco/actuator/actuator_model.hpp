#pragma once

#include "truck_dynamic_minco/common/types.hpp"

namespace truck_dynamic_minco {

struct SteeringActuatorOutput {
  double clamped_command_rad{0.0};
  double steer_rate_radps{0.0};
  bool command_saturated{false};
  bool angle_saturated{false};
  bool rate_saturated{false};
};

// First-order steering actuator with command, angle, and rate limits (WP0.4):
//   tau_delta * delta_dot = delta_cmd - delta
class SteeringActuatorModel {
 public:
  explicit SteeringActuatorModel(const SteeringActuatorParameters& params);

  const SteeringActuatorParameters& params() const noexcept { return params_; }

  // Compute constrained derivative delta_dot [rad/s] at current delta and command.
  SteeringActuatorOutput evaluateDerivative(
      double steering_actual_rad, double steering_command_rad) const noexcept;

  // Analytical unsaturated first-order step response for constant command:
  //   delta(t) = delta_cmd_clamped + (delta_0 - delta_cmd_clamped) * exp(-t / tau).
  double analyticalUnsaturatedStepResponse(double initial_steering_rad,
                                           double steering_command_rad,
                                           double elapsed_time_s) const noexcept;

  // Exact discrete step (analytic inside linear regime, rate-limited otherwise).
  double stepDiscrete(double steering_actual_rad, double steering_command_rad,
                      double dt_s) const noexcept;

  // Conversions between steering wheel angle and equivalent front wheel angle [rad].
  double steeringWheelToFrontWheel(double steering_wheel_rad) const noexcept;
  double frontWheelToSteeringWheel(double front_wheel_rad) const noexcept;

 private:
  SteeringActuatorParameters params_;
};

struct AxleLongitudinalForceAllocation {
  double total_applied_force_n{0.0};
  double tractor_front_fx_n{0.0};
  double tractor_drive_fx_n{0.0};
  double trailer_axle_fx_n{0.0};
  bool force_saturated{false};
  bool rate_saturated{false};
};

// Equivalent longitudinal propulsion/braking actuator and axle-group force allocator (WP0.4).
class LongitudinalActuatorModel {
 public:
  LongitudinalActuatorModel(const LongitudinalActuatorParameters& lon_params,
                            const TireParameters& tire_params);

  // Apply total drive/brake limits and force-rate limit over dt_s.
  double stepTotalForce(double current_force_n, double command_force_n,
                        double dt_s, bool* force_saturated = nullptr,
                        bool* rate_saturated = nullptr) const noexcept;

  // Distribute total longitudinal force across [front, drive, trailer] axle groups.
  // Drive (>0) goes to powered drive axle; brake (<0) uses configured brake distribution.
  AxleLongitudinalForceAllocation allocateToAxles(
      double total_force_n) const noexcept;

  // Smooth rolling resistance force in wheel frame (opposes longitudinal velocity).
  static double rollingResistanceForce(double rolling_resistance_coeff,
                                       double normal_load_n, double vx_wheel_mps,
                                       double low_speed_vx_eps_mps) noexcept;

 private:
  LongitudinalActuatorParameters lon_params_;
  TireParameters tire_params_;
};

}  // namespace truck_dynamic_minco
