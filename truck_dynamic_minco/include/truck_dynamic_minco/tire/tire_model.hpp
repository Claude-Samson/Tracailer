#pragma once

#include <Eigen/Core>
#include <memory>
#include <string>

#include "truck_dynamic_minco/common/types.hpp"

namespace truck_dynamic_minco {

enum class TireModelType {
  kLinear = 0,
  kFialaNonlinear = 1,
};

struct TireEvalInput {
  // Tire slip angle alpha [rad]: positive alpha produces positive Fy (+y left in wheel frame).
  double slip_angle_rad{0.0};
  // Desired longitudinal force in wheel frame [N] (+x traction, -x braking).
  double fx_command_n{0.0};
  // Dynamic normal load on the axle group [N] (>= 0).
  double normal_load_n{0.0};
  // Tire-road friction coefficient mu (> 0).
  double friction_mu{0.8};
  // Axle tire parameters.
  AxleTireParameters params{};
};

struct TireEvalOutput {
  // Resulting tire forces in wheel frame [N].
  double fx_n{0.0};
  double fy_n{0.0};
  // Analytical sensitivity dFy / dalpha [N/rad] at fixed Fx, Fz, mu.
  double dfy_dalpha_n_per_rad{0.0};

  // Friction circle capacity mu * Fz [N] and combined utilization sqrt(Fx^2 + Fy^2) / (mu * Fz).
  double max_friction_force_n{0.0};
  double friction_utilization{0.0};

  bool tire_unloaded{false};
  bool exceeds_linear_region{false};
  bool friction_saturated{false};
};

// Compute contact point velocity in wheel frame [vx_w, vy_w]^T = R(body_yaw + steer)^T * v_world.
Eigen::Vector2d computeWheelFrameVelocity(
    const Eigen::Vector2d& contact_vel_world_mps, double body_yaw_rad,
    double wheel_steer_rad) noexcept;

// Compute numerically stabilized slip angle alpha [rad] from wheel-frame velocity:
//   alpha = -atan2(vy_w, max(|vx_w|, v_eps))
// Consistent with alpha = delta - atan2(vy_body, vx_body) for forward motion while
// guaranteeing zero lateral force at standstill (v = 0) even when delta != 0.
double computeStabilizedSlipAngle(const Eigen::Vector2d& vel_wheel_mps,
                                  double low_speed_vx_eps_mps) noexcept;

// Unified polymorphic tire model interface supporting linear (P0) and nonlinear (Fiala/Dugoff) models.
class TireModel {
 public:
  virtual ~TireModel() = default;

  virtual TireModelType type() const noexcept = 0;
  virtual std::string name() const = 0;

  virtual TireEvalOutput evaluate(const TireEvalInput& input) const noexcept = 0;
};

// P0 Linear cornering stiffness tire model: Fy = C_alpha * alpha, with friction circle monitoring.
class LinearTireModel final : public TireModel {
 public:
  TireModelType type() const noexcept override { return TireModelType::kLinear; }
  std::string name() const override { return "linear_cornering_stiffness"; }

  TireEvalOutput evaluate(const TireEvalInput& input) const noexcept override;
};

// Continuous C1-smooth saturating Fiala brush tire model with combined Fx-Fy friction circle coupling.
class FialaTireModel final : public TireModel {
 public:
  TireModelType type() const noexcept override {
    return TireModelType::kFialaNonlinear;
  }
  std::string name() const override { return "fiala_brush_nonlinear"; }

  TireEvalOutput evaluate(const TireEvalInput& input) const noexcept override;
};

std::unique_ptr<TireModel> createTireModel(TireModelType type);

}  // namespace truck_dynamic_minco
