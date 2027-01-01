#pragma once

#include <Eigen/Core>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "truck_dynamic_minco/common/error_code.hpp"
#include "truck_dynamic_minco/common/types.hpp"
#include "truck_dynamic_minco/hitch/hitch_kinematics.hpp"

namespace truck_dynamic_minco {

struct CircleObstacle {
  std::string id{};
  Eigen::Vector2d center_m{Eigen::Vector2d::Zero()};
  double radius_m{0.0};
};

struct ConvexPolygonObstacle {
  std::string id{};
  // Vertices in world frame, ordered counterclockwise.
  std::vector<Eigen::Vector2d> vertices_m{};
};

struct RoadCorridor {
  // Ordered road centerline polyline vertices in world frame (size >= 2).
  std::vector<Eigen::Vector2d> centerline_m{};
  // Left (+normal) and right (-normal) drivable half-widths at each centerline vertex [m].
  std::vector<double> left_width_m{};
  std::vector<double> right_width_m{};

  bool empty() const noexcept { return centerline_m.size() < 2; }
};

struct KnownMapBounds {
  double min_x_m{-std::numeric_limits<double>::infinity()};
  double max_x_m{std::numeric_limits<double>::infinity()};
  double min_y_m{-std::numeric_limits<double>::infinity()};
  double max_y_m{std::numeric_limits<double>::infinity()};
};

struct CollisionScene {
  std::vector<CircleObstacle> circles{};
  std::vector<ConvexPolygonObstacle> polygons{};
  std::optional<RoadCorridor> road_corridor{std::nullopt};
  // Optional known map bounds; any body vertex outside yields UNCERTAIN (conservative policy).
  std::optional<KnownMapBounds> known_map_bounds{std::nullopt};
};

struct CollisionCheckResult {
  FeasibilityVerdict verdict{FeasibilityVerdict::kPass};
  ErrorCode error_code{ErrorCode::kOk};
  std::string detail{};

  double tractor_obstacle_clearance_m{std::numeric_limits<double>::infinity()};
  double trailer_obstacle_clearance_m{std::numeric_limits<double>::infinity()};
  double tractor_road_clearance_m{std::numeric_limits<double>::infinity()};
  double trailer_road_clearance_m{std::numeric_limits<double>::infinity()};
  double min_overall_clearance_m{std::numeric_limits<double>::infinity()};

  bool tractor_in_collision{false};
  bool trailer_in_collision{false};
  bool road_boundary_violated{false};
  bool out_of_known_map{false};
  bool sweep_collision_detected{false};
  int worst_sample_index{-1};
};

// Exact 2D computational geometry primitives (CCW convex polygons).
double pointToSegmentDistance(const Eigen::Vector2d& p,
                              const Eigen::Vector2d& a,
                              const Eigen::Vector2d& b) noexcept;

// Exact signed distance between a CCW convex polygon and a circle (>0 separated, <=0 penetrating).
double convexPolygonCircleSignedDistance(
    const std::vector<Eigen::Vector2d>& poly_ccw,
    const Eigen::Vector2d& center, double radius) noexcept;

// Exact signed distance between two CCW convex polygons via SAT + edge-vertex distance.
// Returns > 0 when separated, <= 0 (negative penetration depth) when overlapping.
double convexPolygonsSignedDistance(
    const std::vector<Eigen::Vector2d>& poly_a_ccw,
    const std::vector<Eigen::Vector2d>& poly_b_ccw) noexcept;

// Full-body tractor + trailer polygon and swept collision checker (WP1.2).
// Never simplifies the articulated truck to a single center point or circle.
class ArticulatedCollisionChecker {
 public:
  explicit ArticulatedCollisionChecker(const VehicleGeometry& geometry);

  // Check full tractor and trailer footprints at a single configuration q.
  CollisionCheckResult checkPose(const GeneralizedCoordinates& q,
                                 const CollisionScene& scene,
                                 double safety_margin_m = 0.0) const;

  // Continuous swept check between q0 and q1 using adaptive subdivision bounded by max_corner_step_m.
  CollisionCheckResult checkSweptSegment(
      const GeneralizedCoordinates& q0, const GeneralizedCoordinates& q1,
      const CollisionScene& scene, double max_corner_step_m = 0.10,
      double safety_margin_m = 0.0) const;

  // Check an entire sequence of articulated poses including swept transitions between consecutive poses.
  CollisionCheckResult checkTrajectory(
      const std::vector<GeneralizedCoordinates>& q_samples,
      const CollisionScene& scene, double max_corner_step_m = 0.10,
      double safety_margin_m = 0.0) const;

 private:
  // Compute minimum signed clearance of a polygon against a road corridor (>0 inside, <0 outside).
  static double polygonRoadCorridorClearance(
      const std::vector<Eigen::Vector2d>& poly_world,
      const RoadCorridor& corridor) noexcept;

  static bool isPolygonInsideBounds(
      const std::vector<Eigen::Vector2d>& poly_world,
      const KnownMapBounds& bounds) noexcept;

  HitchKinematics hitch_;
};

}  // namespace truck_dynamic_minco
