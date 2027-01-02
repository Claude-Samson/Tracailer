#pragma once

#include <Eigen/Core>
#include <vector>

#include "truck_dynamic_minco/common/error_code.hpp"
#include "truck_dynamic_minco/common/types.hpp"
#include "truck_dynamic_minco/hitch/hitch_kinematics.hpp"
#include "truck_dynamic_minco/minco/minco_quintic.hpp"

namespace truck_dynamic_minco {

// Arc-length parameterized geometric reference sample for a single-articulated truck (Stage A).
// IMPORTANT (ADR-003): Geometric tangent heading and kinematic trailer propagation are ONLY
// initial geometric seeds for Stage A; they must NEVER be treated as high-speed dynamic proof.
struct GeometricPathSample {
  double arc_length_m{0.0};
  Eigen::Vector2d tractor_cg_pos_m{Eigen::Vector2d::Zero()};
  Eigen::Vector2d trailer_cg_pos_m{Eigen::Vector2d::Zero()};
  double yaw_tractor_rad{0.0};
  double yaw_trailer_rad{0.0};
  // Unclipped articulation angle beta = yaw_tractor - yaw_trailer [rad].
  double articulation_angle_rad{0.0};
  // Signed planar curvature kappa [1/m] (positive = left turn).
  double curvature_inv_m{0.0};
  // Curvature derivative d(kappa)/ds [1/m^2].
  double dkappa_ds_inv_m2{0.0};

  GeneralizedCoordinates q() const noexcept {
    return GeneralizedCoordinates(tractor_cg_pos_m.x(), tractor_cg_pos_m.y(),
                                  yaw_tractor_rad, yaw_trailer_rad);
  }
};

// Fixed single-articulated geometric trajectory utilities (WP1.1 + WP1.2 seed propagation).
class SingleTrailerPathBuilder {
 public:
  // Generate a smooth 2D quintic MINCO reference curve through waypoints with chord-length parameter.
  // Boundary tangent directions (unit vectors) specify initial/terminal path tangents.
  static Result<minco::PolyTrajectory<2, 5>> fitQuintic2DPath(
      const std::vector<Eigen::Vector2d>& waypoints_m,
      double start_yaw_rad, double end_yaw_rad,
      double nominal_param_speed = 1.0);

  // Sample a 2D MINCO curve into uniform-ish arc-length samples and propagate the single trailer's
  // yaw via exact fifth-wheel low-speed kinematics (d psi2 / ds) WITHOUT any articulation clipping.
  static Result<std::vector<GeometricPathSample>> sampleAndPropagateTrailer(
      const minco::PolyTrajectory<2, 5>& path_2d,
      const VehicleGeometry& geometry, double initial_trailer_yaw_rad,
      double sample_ds_m = 0.5);
};

}  // namespace truck_dynamic_minco
