#include "truck_dynamic_minco/collision/body_collision.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "truck_dynamic_minco/common/math_utils.hpp"

namespace truck_dynamic_minco {
namespace {

constexpr double kGeomEps = 1e-12;

void projectPolygonOntoAxis(const std::vector<Eigen::Vector2d>& poly,
                            const Eigen::Vector2d& unit_axis, double* min_proj,
                            double* max_proj) noexcept {
  double lo = std::numeric_limits<double>::infinity();
  double hi = -std::numeric_limits<double>::infinity();
  for (const auto& v : poly) {
    const double p = v.dot(unit_axis);
    if (p < lo) lo = p;
    if (p > hi) hi = p;
  }
  *min_proj = lo;
  *max_proj = hi;
}

bool pointInConvexPolygonCCW(const Eigen::Vector2d& p,
                             const std::vector<Eigen::Vector2d>& poly_ccw) noexcept {
  const std::size_t n = poly_ccw.size();
  if (n < 3) return false;
  for (std::size_t i = 0; i < n; ++i) {
    const Eigen::Vector2d& a = poly_ccw[i];
    const Eigen::Vector2d& b = poly_ccw[(i + 1) % n];
    const Eigen::Vector2d e = b - a;
    const double cross = e.x() * (p.y() - a.y()) - e.y() * (p.x() - a.x());
    if (cross < -kGeomEps) {
      return false;
    }
  }
  return true;
}

}  // namespace

double pointToSegmentDistance(const Eigen::Vector2d& p,
                              const Eigen::Vector2d& a,
                              const Eigen::Vector2d& b) noexcept {
  const Eigen::Vector2d ab = b - a;
  const double len_sq = ab.squaredNorm();
  if (len_sq <= kGeomEps) {
    return (p - a).norm();
  }
  const double t = std::clamp((p - a).dot(ab) / len_sq, 0.0, 1.0);
  const Eigen::Vector2d proj = a + t * ab;
  return (p - proj).norm();
}

double convexPolygonCircleSignedDistance(
    const std::vector<Eigen::Vector2d>& poly_ccw,
    const Eigen::Vector2d& center, double radius) noexcept {
  const std::size_t n = poly_ccw.size();
  if (n < 3) return std::numeric_limits<double>::infinity();

  double min_edge_dist = std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < n; ++i) {
    const double d =
        pointToSegmentDistance(center, poly_ccw[i], poly_ccw[(i + 1) % n]);
    if (d < min_edge_dist) min_edge_dist = d;
  }

  if (pointInConvexPolygonCCW(center, poly_ccw)) {
    return -(min_edge_dist + radius);
  }
  return min_edge_dist - radius;
}

double convexPolygonsSignedDistance(
    const std::vector<Eigen::Vector2d>& poly_a_ccw,
    const std::vector<Eigen::Vector2d>& poly_b_ccw) noexcept {
  const std::size_t na = poly_a_ccw.size();
  const std::size_t nb = poly_b_ccw.size();
  if (na < 3 || nb < 3) return std::numeric_limits<double>::infinity();

  // Separating Axis Theorem (SAT) to detect overlap and penetration depth.
  bool separated = false;
  double min_overlap = std::numeric_limits<double>::infinity();

  auto testAxes = [&](const std::vector<Eigen::Vector2d>& src) {
    const std::size_t m = src.size();
    for (std::size_t i = 0; i < m; ++i) {
      const Eigen::Vector2d edge = src[(i + 1) % m] - src[i];
      const double len = edge.norm();
      if (len <= kGeomEps) continue;
      // Outward normal for CCW polygon: (edge.y, -edge.x) / len
      const Eigen::Vector2d axis(edge.y() / len, -edge.x() / len);
      double min_a = 0.0, max_a = 0.0, min_b = 0.0, max_b = 0.0;
      projectPolygonOntoAxis(poly_a_ccw, axis, &min_a, &max_a);
      projectPolygonOntoAxis(poly_b_ccw, axis, &min_b, &max_b);
      const double overlap = std::min(max_a, max_b) - std::max(min_a, min_b);
      if (overlap < 0.0) {
        separated = true;
        return;
      }
      if (overlap < min_overlap) {
        min_overlap = overlap;
      }
    }
  };

  testAxes(poly_a_ccw);
  if (!separated) {
    testAxes(poly_b_ccw);
  }

  if (!separated) {
    return -min_overlap;
  }

  // Separated: exact Euclidean distance equals min vertex-to-edge distance across both polygons.
  double min_dist = std::numeric_limits<double>::infinity();
  for (const auto& va : poly_a_ccw) {
    for (std::size_t j = 0; j < nb; ++j) {
      const double d =
          pointToSegmentDistance(va, poly_b_ccw[j], poly_b_ccw[(j + 1) % nb]);
      if (d < min_dist) min_dist = d;
    }
  }
  for (const auto& vb : poly_b_ccw) {
    for (std::size_t i = 0; i < na; ++i) {
      const double d =
          pointToSegmentDistance(vb, poly_a_ccw[i], poly_a_ccw[(i + 1) % na]);
      if (d < min_dist) min_dist = d;
    }
  }
  return min_dist;
}

ArticulatedCollisionChecker::ArticulatedCollisionChecker(
    const VehicleGeometry& geometry)
    : hitch_(geometry) {}

double ArticulatedCollisionChecker::polygonRoadCorridorClearance(
    const std::vector<Eigen::Vector2d>& poly_world,
    const RoadCorridor& corridor) noexcept {
  if (corridor.empty() ||
      corridor.left_width_m.size() != corridor.centerline_m.size() ||
      corridor.right_width_m.size() != corridor.centerline_m.size()) {
    return std::numeric_limits<double>::infinity();
  }

  const std::size_t m = corridor.centerline_m.size();
  double min_clearance = std::numeric_limits<double>::infinity();

  for (const auto& v : poly_world) {
    double best_dist_sq = std::numeric_limits<double>::infinity();
    double best_signed_lat = 0.0;
    double best_left_w = 0.0;
    double best_right_w = 0.0;

    for (std::size_t i = 0; i + 1 < m; ++i) {
      const Eigen::Vector2d& a = corridor.centerline_m[i];
      const Eigen::Vector2d& b = corridor.centerline_m[i + 1];
      const Eigen::Vector2d ab = b - a;
      const double len_sq = ab.squaredNorm();
      if (len_sq <= kGeomEps) continue;
      const double t = std::clamp((v - a).dot(ab) / len_sq, 0.0, 1.0);
      const Eigen::Vector2d proj = a + t * ab;
      const Eigen::Vector2d diff = v - proj;
      const double dist_sq = diff.squaredNorm();
      if (dist_sq < best_dist_sq) {
        best_dist_sq = dist_sq;
        const double len = std::sqrt(len_sq);
        // Left normal of directed segment a -> b: (-ab.y, ab.x) / len
        const Eigen::Vector2d left_normal(-ab.y() / len, ab.x() / len);
        best_signed_lat = diff.dot(left_normal);
        best_left_w =
            corridor.left_width_m[i] +
            t * (corridor.left_width_m[i + 1] - corridor.left_width_m[i]);
        best_right_w =
            corridor.right_width_m[i] +
            t * (corridor.right_width_m[i + 1] - corridor.right_width_m[i]);
      }
    }

    const double vertex_clearance =
        std::min(best_left_w - best_signed_lat, best_right_w + best_signed_lat);
    if (vertex_clearance < min_clearance) {
      min_clearance = vertex_clearance;
    }
  }
  return min_clearance;
}

bool ArticulatedCollisionChecker::isPolygonInsideBounds(
    const std::vector<Eigen::Vector2d>& poly_world,
    const KnownMapBounds& bounds) noexcept {
  for (const auto& v : poly_world) {
    if (v.x() < bounds.min_x_m || v.x() > bounds.max_x_m ||
        v.y() < bounds.min_y_m || v.y() > bounds.max_y_m) {
      return false;
    }
  }
  return true;
}

CollisionCheckResult ArticulatedCollisionChecker::checkPose(
    const GeneralizedCoordinates& q, const CollisionScene& scene,
    double safety_margin_m) const {
  CollisionCheckResult res;
  if (!isFiniteMatrix(q) || !isFinite(safety_margin_m) ||
      safety_margin_m < 0.0) {
    res.verdict = FeasibilityVerdict::kFail;
    res.error_code = ErrorCode::kInvalidInputState;
    res.detail = "Non-finite configuration or negative safety margin";
    return res;
  }

  const auto tractor_poly = hitch_.tractorBodyPolygonWorld(q);
  const auto trailer_poly = hitch_.trailerBodyPolygonWorld(q);

  // 1. Check known map bounds (conservative unknown-region policy).
  if (scene.known_map_bounds.has_value()) {
    const bool tr_in =
        isPolygonInsideBounds(tractor_poly, *scene.known_map_bounds);
    const bool tl_in =
        isPolygonInsideBounds(trailer_poly, *scene.known_map_bounds);
    if (!tr_in || !tl_in) {
      res.out_of_known_map = true;
    }
  }

  // 2. Check circular obstacles.
  for (const auto& c : scene.circles) {
    const double d_tr =
        convexPolygonCircleSignedDistance(tractor_poly, c.center_m, c.radius_m);
    const double d_tl =
        convexPolygonCircleSignedDistance(trailer_poly, c.center_m, c.radius_m);
    res.tractor_obstacle_clearance_m =
        std::min(res.tractor_obstacle_clearance_m, d_tr);
    res.trailer_obstacle_clearance_m =
        std::min(res.trailer_obstacle_clearance_m, d_tl);
  }

  // 3. Check convex polygon obstacles.
  for (const auto& poly : scene.polygons) {
    const double d_tr =
        convexPolygonsSignedDistance(tractor_poly, poly.vertices_m);
    const double d_tl =
        convexPolygonsSignedDistance(trailer_poly, poly.vertices_m);
    res.tractor_obstacle_clearance_m =
        std::min(res.tractor_obstacle_clearance_m, d_tr);
    res.trailer_obstacle_clearance_m =
        std::min(res.trailer_obstacle_clearance_m, d_tl);
  }

  // 4. Check road corridor boundaries for both tractor and trailer.
  if (scene.road_corridor.has_value() && !scene.road_corridor->empty()) {
    res.tractor_road_clearance_m =
        polygonRoadCorridorClearance(tractor_poly, *scene.road_corridor);
    res.trailer_road_clearance_m =
        polygonRoadCorridorClearance(trailer_poly, *scene.road_corridor);
  }

  res.min_overall_clearance_m = std::min(
      {res.tractor_obstacle_clearance_m, res.trailer_obstacle_clearance_m,
       res.tractor_road_clearance_m, res.trailer_road_clearance_m});

  res.tractor_in_collision = res.tractor_obstacle_clearance_m <= safety_margin_m;
  res.trailer_in_collision = res.trailer_obstacle_clearance_m <= safety_margin_m;
  res.road_boundary_violated =
      (res.tractor_road_clearance_m < safety_margin_m) ||
      (res.trailer_road_clearance_m < safety_margin_m);

  // Determine verdict & primary error code (hard collisions take precedence over UNCERTAIN).
  if (res.tractor_in_collision) {
    res.verdict = FeasibilityVerdict::kFail;
    res.error_code = ErrorCode::kTractorCollision;
    res.detail = "Tractor full-body footprint violates obstacle clearance";
  } else if (res.trailer_in_collision) {
    res.verdict = FeasibilityVerdict::kFail;
    res.error_code = ErrorCode::kTrailerCollision;
    res.detail = "Trailer full-body footprint violates obstacle clearance";
  } else if (res.road_boundary_violated) {
    res.verdict = FeasibilityVerdict::kFail;
    res.error_code = ErrorCode::kRoadBoundaryViolation;
    res.detail = "Tractor or trailer footprint protrudes outside road boundary";
  } else if (res.out_of_known_map) {
    res.verdict = FeasibilityVerdict::kUncertain;
    res.error_code = ErrorCode::kIndependentValidationFailed;
    res.detail = "Vehicle footprint enters unmapped/out-of-bounds region";
  } else {
    res.verdict = FeasibilityVerdict::kPass;
    res.error_code = ErrorCode::kOk;
  }

  return res;
}

CollisionCheckResult ArticulatedCollisionChecker::checkSweptSegment(
    const GeneralizedCoordinates& q0, const GeneralizedCoordinates& q1,
    const CollisionScene& scene, double max_corner_step_m,
    double safety_margin_m) const {
  if (!isFinite(max_corner_step_m) || max_corner_step_m <= 1e-4) {
    CollisionCheckResult bad;
    bad.verdict = FeasibilityVerdict::kFail;
    bad.error_code = ErrorCode::kInvalidInputState;
    bad.detail = "max_corner_step_m must be finite and > 1e-4 m";
    return bad;
  }

  const auto tr0 = hitch_.tractorBodyPolygonWorld(q0);
  const auto tr1 = hitch_.tractorBodyPolygonWorld(q1);
  const auto tl0 = hitch_.trailerBodyPolygonWorld(q0);
  const auto tl1 = hitch_.trailerBodyPolygonWorld(q1);

  double max_disp = 0.0;
  for (std::size_t i = 0; i < tr0.size() && i < tr1.size(); ++i) {
    max_disp = std::max(max_disp, (tr1[i] - tr0[i]).norm());
  }
  for (std::size_t i = 0; i < tl0.size() && i < tl1.size(); ++i) {
    max_disp = std::max(max_disp, (tl1[i] - tl0[i]).norm());
  }

  // Shortest-angle displacement for yaw interpolation.
  GeneralizedCoordinates dq = q1 - q0;
  dq(kIdxTractorYaw) = angleDiff(q1(kIdxTractorYaw), q0(kIdxTractorYaw));
  dq(kIdxTrailerYaw) = angleDiff(q1(kIdxTrailerYaw), q0(kIdxTrailerYaw));

  const int n_sub =
      std::max(1, static_cast<int>(std::ceil(max_disp / max_corner_step_m)));

  CollisionCheckResult worst = checkPose(q0, scene, safety_margin_m);
  const bool start_ok = (worst.verdict == FeasibilityVerdict::kPass);
  const CollisionCheckResult end_res = checkPose(q1, scene, safety_margin_m);
  const bool end_ok = (end_res.verdict == FeasibilityVerdict::kPass);

  auto mergeResult = [&](const CollisionCheckResult& r, bool is_interior) {
    worst.tractor_obstacle_clearance_m =
        std::min(worst.tractor_obstacle_clearance_m, r.tractor_obstacle_clearance_m);
    worst.trailer_obstacle_clearance_m =
        std::min(worst.trailer_obstacle_clearance_m, r.trailer_obstacle_clearance_m);
    worst.tractor_road_clearance_m =
        std::min(worst.tractor_road_clearance_m, r.tractor_road_clearance_m);
    worst.trailer_road_clearance_m =
        std::min(worst.trailer_road_clearance_m, r.trailer_road_clearance_m);
    worst.min_overall_clearance_m =
        std::min(worst.min_overall_clearance_m, r.min_overall_clearance_m);
    worst.tractor_in_collision = worst.tractor_in_collision || r.tractor_in_collision;
    worst.trailer_in_collision = worst.trailer_in_collision || r.trailer_in_collision;
    worst.road_boundary_violated =
        worst.road_boundary_violated || r.road_boundary_violated;
    worst.out_of_known_map = worst.out_of_known_map || r.out_of_known_map;

    if (r.verdict == FeasibilityVerdict::kFail &&
        worst.verdict != FeasibilityVerdict::kFail) {
      worst.verdict = FeasibilityVerdict::kFail;
      if (is_interior && start_ok && end_ok &&
          (r.tractor_in_collision || r.trailer_in_collision)) {
        worst.sweep_collision_detected = true;
        worst.error_code = ErrorCode::kSweepCollision;
        worst.detail =
            "Intermediate swept footprint collides despite collision-free endpoints";
      } else {
        worst.error_code = r.error_code;
        worst.detail = r.detail;
      }
    } else if (r.verdict == FeasibilityVerdict::kUncertain &&
               worst.verdict == FeasibilityVerdict::kPass) {
      worst.verdict = FeasibilityVerdict::kUncertain;
      worst.error_code = r.error_code;
      worst.detail = r.detail;
    }
  };

  for (int k = 1; k < n_sub; ++k) {
    const double alpha = static_cast<double>(k) / static_cast<double>(n_sub);
    const GeneralizedCoordinates q_mid = q0 + alpha * dq;
    mergeResult(checkPose(q_mid, scene, safety_margin_m), /*is_interior=*/true);
  }
  mergeResult(end_res, /*is_interior=*/false);
  return worst;
}

CollisionCheckResult ArticulatedCollisionChecker::checkTrajectory(
    const std::vector<GeneralizedCoordinates>& q_samples,
    const CollisionScene& scene, double max_corner_step_m,
    double safety_margin_m) const {
  CollisionCheckResult agg;
  if (q_samples.empty()) {
    agg.verdict = FeasibilityVerdict::kFail;
    agg.error_code = ErrorCode::kNoGeometricPath;
    agg.detail = "Empty trajectory passed to checkTrajectory";
    return agg;
  }

  if (q_samples.size() == 1) {
    agg = checkPose(q_samples[0], scene, safety_margin_m);
    agg.worst_sample_index = 0;
    return agg;
  }

  for (std::size_t i = 0; i + 1 < q_samples.size(); ++i) {
    const auto seg = checkSweptSegment(q_samples[i], q_samples[i + 1], scene,
                                       max_corner_step_m, safety_margin_m);
    if (seg.min_overall_clearance_m < agg.min_overall_clearance_m) {
      agg.worst_sample_index = static_cast<int>(i);
    }
    agg.tractor_obstacle_clearance_m =
        std::min(agg.tractor_obstacle_clearance_m, seg.tractor_obstacle_clearance_m);
    agg.trailer_obstacle_clearance_m =
        std::min(agg.trailer_obstacle_clearance_m, seg.trailer_obstacle_clearance_m);
    agg.tractor_road_clearance_m =
        std::min(agg.tractor_road_clearance_m, seg.tractor_road_clearance_m);
    agg.trailer_road_clearance_m =
        std::min(agg.trailer_road_clearance_m, seg.trailer_road_clearance_m);
    agg.min_overall_clearance_m =
        std::min(agg.min_overall_clearance_m, seg.min_overall_clearance_m);
    agg.tractor_in_collision =
        agg.tractor_in_collision || seg.tractor_in_collision;
    agg.trailer_in_collision =
        agg.trailer_in_collision || seg.trailer_in_collision;
    agg.road_boundary_violated =
        agg.road_boundary_violated || seg.road_boundary_violated;
    agg.out_of_known_map = agg.out_of_known_map || seg.out_of_known_map;
    agg.sweep_collision_detected =
        agg.sweep_collision_detected || seg.sweep_collision_detected;

    if (seg.verdict == FeasibilityVerdict::kFail &&
        agg.verdict != FeasibilityVerdict::kFail) {
      agg.verdict = FeasibilityVerdict::kFail;
      agg.error_code = seg.error_code;
      agg.detail = seg.detail;
      agg.worst_sample_index = static_cast<int>(i);
    } else if (seg.verdict == FeasibilityVerdict::kUncertain &&
               agg.verdict == FeasibilityVerdict::kPass) {
      agg.verdict = FeasibilityVerdict::kUncertain;
      agg.error_code = seg.error_code;
      agg.detail = seg.detail;
      agg.worst_sample_index = static_cast<int>(i);
    }
  }
  return agg;
}

}  // namespace truck_dynamic_minco
