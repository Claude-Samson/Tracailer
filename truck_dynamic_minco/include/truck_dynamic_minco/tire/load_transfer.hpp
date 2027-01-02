#pragma once

#include "truck_dynamic_minco/common/types.hpp"

namespace truck_dynamic_minco {

struct AxleNormalLoadState {
  // Total dynamic vertical load on the axle group (clamped >= 0 for tire evaluation) [N].
  double total_normal_load_n{0.0};
  // Unclamped total vertical load before non-negative protection (<= 0 flags axle lift) [N].
  double raw_total_normal_load_n{0.0};
  // Quasi-static left/right wheel-group vertical loads [N] (clamped >= 0).
  double left_wheel_load_n{0.0};
  double right_wheel_load_n{0.0};
  // Raw unclamped minimum wheel load [N] (<= 0 indicates inner-wheel unloading).
  double raw_min_wheel_load_n{0.0};
  // Quasi-static Load Transfer Ratio: (Fz_R - Fz_L) / (Fz_R + Fz_L).
  // Positive when left turn (ay > 0) loads right side. Screening indicator ONLY (ADR-005).
  double load_transfer_ratio{0.0};
  bool axle_unloaded{false};
  bool wheel_unloaded{false};
};

struct VehicleNormalLoadReport {
  AxleNormalLoadState tractor_front{};
  AxleNormalLoadState tractor_drive{};
  AxleNormalLoadState trailer_axle{};

  double min_axle_normal_load_n{0.0};
  double min_wheel_normal_load_n{0.0};
  double max_abs_load_transfer_ratio{0.0};
  bool any_axle_unloaded{false};
  bool any_wheel_unloaded{false};
};

// Quasi-static longitudinal and lateral normal load transfer model (WP0.4).
// NOTE (ADR-005): Intended strictly for P0/P1 planar screening; does NOT constitute
// full roll-dynamics rollover certification.
class QuasiStaticLoadTransfer {
 public:
  QuasiStaticLoadTransfer(const VehicleGeometry& geometry,
                          const VehicleMassProperties& mass_properties);
  explicit QuasiStaticLoadTransfer(const VehicleParameters& params);

  // Compute dynamic axle and left/right wheel normal loads from body-frame accelerations.
  // ax1, ay1: tractor CG body-frame acceleration (+x forward, +y left) [m/s^2].
  // ax2, ay2: trailer CG body-frame acceleration (+x forward, +y left) [m/s^2].
  VehicleNormalLoadReport compute(double ax_tractor_mps2,
                                  double ay_tractor_mps2,
                                  double ax_trailer_mps2,
                                  double ay_trailer_mps2) const noexcept;

 private:
  VehicleGeometry geometry_;
  VehicleMassProperties mass_;
};

}  // namespace truck_dynamic_minco
