#include "truck_dynamic_minco/tire/load_transfer.hpp"

#include <algorithm>
#include <cmath>

#include "truck_dynamic_minco/common/math_utils.hpp"

namespace truck_dynamic_minco {
namespace {

constexpr double kUnloadedThresholdN = 1e-6;

AxleNormalLoadState buildAxleLoadState(double raw_total_fz_n, double ay_body_mps2,
                                       double cg_height_m,
                                       double track_width_m) noexcept {
  AxleNormalLoadState st;
  st.raw_total_normal_load_n = raw_total_fz_n;
  st.axle_unloaded = raw_total_fz_n <= kUnloadedThresholdN;
  st.total_normal_load_n = std::max(0.0, raw_total_fz_n);

  if (st.axle_unloaded || track_width_m <= 1e-6) {
    st.left_wheel_load_n = 0.0;
    st.right_wheel_load_n = 0.0;
    st.raw_min_wheel_load_n = 0.0;
    st.load_transfer_ratio = 0.0;
    st.wheel_unloaded = true;
    return st;
  }

  // Quasi-static lateral transfer: left turn (+ay) loads right side (+Fz_R) and unloads left side (-Fz_L).
  // delta_Fz_lat = Fz_axle * (ay * h_cg) / (g * track_width)
  const double delta_fz_lat =
      st.total_normal_load_n * (ay_body_mps2 * cg_height_m) /
      (kStandardGravityMps2 * track_width_m);
  const double raw_left = 0.5 * st.total_normal_load_n - delta_fz_lat;
  const double raw_right = 0.5 * st.total_normal_load_n + delta_fz_lat;

  st.raw_min_wheel_load_n = std::min(raw_left, raw_right);
  st.wheel_unloaded = st.raw_min_wheel_load_n <= kUnloadedThresholdN;
  st.left_wheel_load_n = std::clamp(raw_left, 0.0, st.total_normal_load_n);
  st.right_wheel_load_n = std::clamp(raw_right, 0.0, st.total_normal_load_n);
  st.load_transfer_ratio =
      (2.0 * ay_body_mps2 * cg_height_m) / (kStandardGravityMps2 * track_width_m);
  return st;
}

}  // namespace

QuasiStaticLoadTransfer::QuasiStaticLoadTransfer(
    const VehicleGeometry& geometry,
    const VehicleMassProperties& mass_properties)
    : geometry_(geometry), mass_(mass_properties) {}

QuasiStaticLoadTransfer::QuasiStaticLoadTransfer(
    const VehicleParameters& params)
    : geometry_(params.geometry), mass_(params.mass_properties) {}

VehicleNormalLoadReport QuasiStaticLoadTransfer::compute(
    double ax_tractor_mps2, double ay_tractor_mps2, double ax_trailer_mps2,
    double ay_trailer_mps2) const noexcept {
  const double L1 = geometry_.tractor_wheelbase_m;
  const double L2 = geometry_.trailer_cg_to_hitch_m + geometry_.b_t();

  // Tractor longitudinal pitch load transfer (+ax shifts load rearward onto drive axle).
  const double dfz_lon_tractor =
      (mass_.tractor_mass_kg * ax_tractor_mps2 * mass_.tractor_cg_height_m) / L1;

  // Trailer longitudinal pitch load transfer (+ax shifts load from fifth wheel to trailer axle).
  const double dfz_lon_trailer =
      (mass_.trailer_mass_kg * ax_trailer_mps2 * mass_.trailer_cg_height_m) / L2;

  // Fifth-wheel vertical load change (-dfz_lon_trailer) distributes across tractor front/drive axles
  // via lever arms to conserve total vertical weight exactly.
  const double x_hitch = -geometry_.tractor_cg_to_hitch_m;
  const double gamma_front = (x_hitch - geometry_.tractor_drive_axle_x_m) / L1;
  const double gamma_drive = 1.0 - gamma_front;

  const double raw_fz_front =
      geometry_.tractor_front_axle.static_normal_load_n - dfz_lon_tractor -
      gamma_front * dfz_lon_trailer;
  const double raw_fz_drive =
      geometry_.tractor_drive_axle_group.static_normal_load_n + dfz_lon_tractor -
      gamma_drive * dfz_lon_trailer;
  const double raw_fz_trailer =
      geometry_.trailer_axle_group.static_normal_load_n + dfz_lon_trailer;

  VehicleNormalLoadReport rep;
  rep.tractor_front = buildAxleLoadState(
      raw_fz_front, ay_tractor_mps2, mass_.tractor_cg_height_m,
      geometry_.tractor_front_axle.track_width_m);
  rep.tractor_drive = buildAxleLoadState(
      raw_fz_drive, ay_tractor_mps2, mass_.tractor_cg_height_m,
      geometry_.tractor_drive_axle_group.track_width_m);
  rep.trailer_axle = buildAxleLoadState(
      raw_fz_trailer, ay_trailer_mps2, mass_.trailer_cg_height_m,
      geometry_.trailer_axle_group.track_width_m);

  rep.min_axle_normal_load_n =
      std::min({rep.tractor_front.total_normal_load_n,
                rep.tractor_drive.total_normal_load_n,
                rep.trailer_axle.total_normal_load_n});
  rep.min_wheel_normal_load_n =
      std::min({rep.tractor_front.left_wheel_load_n,
                rep.tractor_front.right_wheel_load_n,
                rep.tractor_drive.left_wheel_load_n,
                rep.tractor_drive.right_wheel_load_n,
                rep.trailer_axle.left_wheel_load_n,
                rep.trailer_axle.right_wheel_load_n});
  rep.max_abs_load_transfer_ratio =
      std::max({std::abs(rep.tractor_front.load_transfer_ratio),
                std::abs(rep.tractor_drive.load_transfer_ratio),
                std::abs(rep.trailer_axle.load_transfer_ratio)});
  rep.any_axle_unloaded = rep.tractor_front.axle_unloaded ||
                          rep.tractor_drive.axle_unloaded ||
                          rep.trailer_axle.axle_unloaded;
  rep.any_wheel_unloaded = rep.tractor_front.wheel_unloaded ||
                           rep.tractor_drive.wheel_unloaded ||
                           rep.trailer_axle.wheel_unloaded;
  return rep;
}

}  // namespace truck_dynamic_minco
