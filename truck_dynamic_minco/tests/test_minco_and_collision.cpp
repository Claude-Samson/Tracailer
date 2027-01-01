#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <string>
#include <vector>

#include "truck_dynamic_minco/collision/body_collision.hpp"
#include "truck_dynamic_minco/common/math_utils.hpp"
#include "truck_dynamic_minco/common/parameter_loader.hpp"
#include "truck_dynamic_minco/minco/minco_quintic.hpp"
#include "truck_dynamic_minco/minco/single_trailer_trajectory.hpp"

using namespace truck_dynamic_minco;

namespace {

VehicleParameters loadRefParams() {
  const std::string path = std::string(TRUCK_DYNAMIC_MINCO_SOURCE_DIR) +
                           "/config/provisional_heavy_truck_ref.yaml";
  const auto res = loadVehicleParametersFromFile(path);
  REQUIRE(res.ok());
  return *res.value;
}

std::vector<Eigen::Vector2d> makeRectCCW(double cx, double cy, double hx,
                                         double hy) {
  return {
      Eigen::Vector2d(cx - hx, cy - hy),
      Eigen::Vector2d(cx + hx, cy - hy),
      Eigen::Vector2d(cx + hx, cy + hy),
      Eigen::Vector2d(cx - hx, cy + hy),
  };
}

}  // namespace

TEST_CASE("WP1.1 Quintic MINCO satisfies boundary conditions, C0-C4 continuity, energy integral, and adjoint gradients",
          "[wp1.1][minco]") {
  constexpr int kDim = 4;  // Generalized coordinate q = [X1, Y1, psi1, psi2]
  const int N = 4;

  minco::MinJerkOpt<kDim> opt;
  Eigen::Matrix<double, kDim, 1> weights;
  weights << 1.0, 1.5, 2.0, 2.5;
  REQUIRE(opt.reset(N, weights).ok());

  minco::MinJerkOpt<kDim>::BoundaryPVA head, tail;
  head << 0.0, 15.0, 0.2,
          0.0, 0.0, 0.1,
          0.0, 0.02, 0.0,
          0.0, 0.01, 0.0;
  tail << 100.0, 18.0, -0.3,
          3.75, 0.0, 0.0,
          0.05, 0.0, 0.0,
          0.03, 0.0, 0.0;

  Eigen::Matrix<double, kDim, Eigen::Dynamic> in_ps(kDim, N - 1);
  in_ps << 24.0, 52.0, 78.0,
           0.6, 2.1, 3.4,
           0.08, 0.04, -0.02,
           0.05, 0.03, 0.01;
  Eigen::VectorXd ts(N);
  ts << 1.5, 1.8, 1.6, 1.4;

  REQUIRE(opt.generate(head, tail, in_ps, ts).ok());
  const auto traj = opt.getTraj();
  REQUIRE(traj.pieceNum() == N);
  REQUIRE(traj.totalDuration() == Catch::Approx(ts.sum()).margin(1e-12));

  // 1. Exact head & tail boundary conditions (p, v, a).
  REQUIRE((traj.getPos(0.0) - head.col(0)).norm() < 1e-11);
  REQUIRE((traj.getVel(0.0) - head.col(1)).norm() < 1e-11);
  REQUIRE((traj.getAcc(0.0) - head.col(2)).norm() < 1e-11);

  const double T_tot = traj.totalDuration();
  REQUIRE((traj.getPos(T_tot) - tail.col(0)).norm() < 1e-10);
  REQUIRE((traj.getVel(T_tot) - tail.col(1)).norm() < 1e-10);
  REQUIRE((traj.getAcc(T_tot) - tail.col(2)).norm() < 1e-10);

  // 2. Intermediate waypoint interpolation & C0-C4 junction continuity.
  for (int i = 0; i < N - 1; ++i) {
    const double dur = traj[i].duration();
    REQUIRE((traj[i].getPos(dur) - in_ps.col(i)).norm() < 1e-10);
    REQUIRE((traj[i].getPos(dur) - traj[i + 1].getPos(0.0)).norm() < 1e-10);
    REQUIRE((traj[i].getVel(dur) - traj[i + 1].getVel(0.0)).norm() < 1e-10);
    REQUIRE((traj[i].getAcc(dur) - traj[i + 1].getAcc(0.0)).norm() < 1e-10);
    REQUIRE((traj[i].getJer(dur) - traj[i + 1].getJer(0.0)).norm() < 1e-9);
    REQUIRE((traj[i].getSnap(dur) - traj[i + 1].getSnap(0.0)).norm() < 1e-9);
  }

  // 3. Weighted jerk energy integral matches 3-point Gauss-Legendre quadrature
  // (exact for degree <= 5; squared jerk of a quintic polynomial has degree 4).
  const double ana_cost = opt.getTrajJerkCost();
  const double gl_nodes[3] = {-std::sqrt(3.0 / 5.0), 0.0, std::sqrt(3.0 / 5.0)};
  const double gl_weights[3] = {5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0};
  double num_cost = 0.0;
  for (int i = 0; i < N; ++i) {
    const double dur = traj[i].duration();
    const double half_dur = 0.5 * dur;
    double seg_sum = 0.0;
    for (int k = 0; k < 3; ++k) {
      const double tau = half_dur * (gl_nodes[k] + 1.0);
      const auto j = traj[i].getJer(tau);
      seg_sum += gl_weights[k] * (j.array().square() * weights.array()).sum();
    }
    num_cost += half_dur * seg_sum;
  }
  REQUIRE(std::abs(ana_cost - num_cost) / std::max(1.0, ana_cost) < 1e-13);

  // 4. Adjoint gradients dJ/dP, dJ/dT, dJ/dtailPVA match central finite differences!
  Eigen::MatrixXd gdC;
  Eigen::VectorXd gdT;
  Eigen::Matrix<double, kDim, Eigen::Dynamic> gdP;
  minco::MinJerkOpt<kDim>::BoundaryPVA gdTail;
  opt.calJerkGradCT(gdC, gdT);
  opt.calGradCTtoQT(gdC, gdT, gdP, gdTail);

  auto evalCost = [&](const Eigen::Matrix<double, kDim, Eigen::Dynamic>& P,
                      const Eigen::VectorXd& T,
                      const minco::MinJerkOpt<kDim>::BoundaryPVA& tl) {
    minco::MinJerkOpt<kDim> tmp;
    REQUIRE(tmp.reset(N, weights).ok());
    REQUIRE(tmp.generate(head, tl, P, T).ok());
    return tmp.getTrajJerkCost();
  };

  const double eps = 1e-6;
  for (int r = 0; r < kDim; ++r) {
    for (int c = 0; c < N - 1; ++c) {
      auto P_p = in_ps;
      auto P_m = in_ps;
      P_p(r, c) += eps;
      P_m(r, c) -= eps;
      const double g_num = (evalCost(P_p, ts, tail) - evalCost(P_m, ts, tail)) / (2.0 * eps);
      REQUIRE(std::abs(gdP(r, c) - g_num) / std::max(1.0, std::abs(g_num)) < 1e-6);
    }
  }
  for (int i = 0; i < N; ++i) {
    auto T_p = ts;
    auto T_m = ts;
    T_p(i) += eps;
    T_m(i) -= eps;
    const double g_num = (evalCost(in_ps, T_p, tail) - evalCost(in_ps, T_m, tail)) / (2.0 * eps);
    REQUIRE(std::abs(gdT(i) - g_num) / std::max(1.0, std::abs(g_num)) < 1e-6);
  }
  for (int r = 0; r < kDim; ++r) {
    for (int c = 0; c < 3; ++c) {
      auto tl_p = tail;
      auto tl_m = tail;
      tl_p(r, c) += eps;
      tl_m(r, c) -= eps;
      const double g_num = (evalCost(in_ps, ts, tl_p) - evalCost(in_ps, ts, tl_m)) / (2.0 * eps);
      REQUIRE(std::abs(gdTail(r, c) - g_num) / std::max(1.0, std::abs(g_num)) < 1e-6);
    }
  }

  // 5. Reject invalid durations or piece counts.
  REQUIRE_FALSE(opt.reset(0).ok());
  REQUIRE(opt.reset(N).ok());
  Eigen::VectorXd bad_ts = ts;
  bad_ts(1) = -0.1;
  REQUIRE_FALSE(opt.generate(head, tail, in_ps, bad_ts).ok());
}

TEST_CASE("WP1.1 SingleTrailerPathBuilder propagates single trailer without articulation clipping",
          "[wp1.1][minco][trailer]") {
  const VehicleParameters params = loadRefParams();

  // Sharp 90-degree intersection left turn (radius ~ 15 m).
  const std::vector<Eigen::Vector2d> waypoints = {
      {0.0, 0.0}, {15.0, 0.0}, {26.0, 4.5}, {30.0, 15.0}, {30.0, 35.0},
  };
  const auto path_res = SingleTrailerPathBuilder::fitQuintic2DPath(
      waypoints, 0.0, 0.5 * kPi, 1.0);
  REQUIRE(path_res.ok());

  const auto samples_res = SingleTrailerPathBuilder::sampleAndPropagateTrailer(
      *path_res.value, params.geometry, 0.0, 0.5);
  REQUIRE(samples_res.ok());
  const auto& samples = *samples_res.value;
  REQUIRE(samples.size() > 50);

  // Trailer lags behind tractor through the 90-deg turn, then realigns along +Y.
  double max_beta = 0.0;
  for (const auto& s : samples) {
    max_beta = std::max(max_beta, std::abs(s.articulation_angle_rad));
    // Verify fifth-wheel consistency on every sample.
    const HitchKinematics hitch(params.geometry);
    REQUIRE(hitch.hitchConstraintResidual(s.q(), s.trailer_cg_pos_m).norm() < 1e-12);
  }
  REQUIRE(max_beta > 0.20);  // substantial articulation during 90-deg turn
  REQUIRE(std::abs(samples.back().articulation_angle_rad) < max_beta);
}

TEST_CASE("WP1.2 Exact convex polygon and circle signed distance primitives",
          "[wp1.2][collision][geom]") {
  const auto box_a = makeRectCCW(0.0, 0.0, 2.0, 1.0);  // [-2,2] x [-1,1]
  const auto box_b_sep = makeRectCCW(5.0, 0.0, 1.0, 1.0);  // [4,6] x [-1,1] -> gap = 2.0 m
  const auto box_b_ovl = makeRectCCW(2.5, 0.0, 1.0, 1.0);  // [1.5,3.5] -> overlap = 0.5 m

  REQUIRE(convexPolygonsSignedDistance(box_a, box_b_sep) ==
          Catch::Approx(2.0).margin(1e-12));
  REQUIRE(convexPolygonsSignedDistance(box_a, box_b_ovl) ==
          Catch::Approx(-0.5).margin(1e-12));

  // Circle separated by 1.0 m vs penetrating by 0.5 m.
  REQUIRE(convexPolygonCircleSignedDistance(box_a, Eigen::Vector2d(4.0, 0.0), 1.0) ==
          Catch::Approx(1.0).margin(1e-12));
  REQUIRE(convexPolygonCircleSignedDistance(box_a, Eigen::Vector2d(2.0, 0.0), 0.5) ==
          Catch::Approx(-0.5).margin(1e-12));
}

TEST_CASE("WP1.2 Full-body checker distinguishes tractor vs trailer off-tracking, swept collisions, road boundaries, and unknown map",
          "[wp1.2][collision]") {
  const VehicleParameters params = loadRefParams();
  const ArticulatedCollisionChecker checker(params.geometry);

  SECTION("Trailer-only collision during articulated turn is caught even when tractor is clear") {
    // Tractor at (0, 0) yaw=0, trailer swung to yaw=-0.5 rad (tail swung into +Y).
    const GeneralizedCoordinates q(0.0, 0.0, 0.0, -0.5);
    const HitchKinematics hitch(params.geometry);
    const Eigen::Vector2d trailer_cg = hitch.trailerCgPosition(q);

    CollisionScene scene;
    // Place an obstacle right at trailer CG (far behind tractor CG, tractor is > 6 m away).
    scene.circles.push_back(CircleObstacle{"trailer_hit", trailer_cg, 0.5});

    const auto res = checker.checkPose(q, scene);
    REQUIRE(res.verdict == FeasibilityVerdict::kFail);
    REQUIRE(res.error_code == ErrorCode::kTrailerCollision);
    REQUIRE_FALSE(res.tractor_in_collision);
    REQUIRE(res.trailer_in_collision);
    REQUIRE(res.tractor_obstacle_clearance_m > 2.0);
    REQUIRE(res.trailer_obstacle_clearance_m < 0.0);
  }

  SECTION("Swept collision catches thin obstacle missed by sparse endpoints") {
    // Truck moves straight from X=0 to X=30 (tractor length 7.3m + trailer 13m = ~20m).
    // At q0 (X=0): tractor front is at x=+3.0; at q1 (X=30): trailer rear is at x=30 - 2 - 5.4 - 6.1 = 16.5.
    // Put a small bollard at x=10.0, y=0.0: BOTH endpoints q0 and q1 are completely clear!
    const GeneralizedCoordinates q0(0.0, 0.0, 0.0, 0.0);
    const GeneralizedCoordinates q1(30.0, 0.0, 0.0, 0.0);

    CollisionScene scene;
    scene.circles.push_back(CircleObstacle{"bollard", Eigen::Vector2d(10.0, 0.0), 0.3});

    REQUIRE(checker.checkPose(q0, scene).verdict == FeasibilityVerdict::kPass);
    REQUIRE(checker.checkPose(q1, scene).verdict == FeasibilityVerdict::kPass);

    const auto swept = checker.checkSweptSegment(q0, q1, scene, 0.15, 0.0);
    REQUIRE(swept.verdict == FeasibilityVerdict::kFail);
    REQUIRE(swept.error_code == ErrorCode::kSweepCollision);
    REQUIRE(swept.sweep_collision_detected);
  }

  SECTION("Road corridor catches trailer off-tracking outside narrow lane") {
    CollisionScene scene;
    RoadCorridor road;
    road.centerline_m = {Eigen::Vector2d(-30.0, 0.0), Eigen::Vector2d(50.0, 0.0)};
    road.left_width_m = {2.0, 2.0};
    road.right_width_m = {2.0, 2.0};
    scene.road_corridor = road;

    // Straight aligned truck (width 2.55m -> half-width 1.275m < 2.0m) passes cleanly.
    const auto straight = checker.checkPose(GeneralizedCoordinates(0.0, 0.0, 0.0, 0.0), scene);
    REQUIRE(straight.verdict == FeasibilityVerdict::kPass);
    REQUIRE(straight.tractor_road_clearance_m == Catch::Approx(0.725).margin(1e-6));
    REQUIRE(straight.trailer_road_clearance_m == Catch::Approx(0.725).margin(1e-6));

    // Articulated trailer yaw = -0.35 rad swings trailer rear outside the 2.0m road boundary.
    const auto swung = checker.checkPose(GeneralizedCoordinates(0.0, 0.0, 0.0, -0.35), scene);
    REQUIRE(swung.verdict == FeasibilityVerdict::kFail);
    REQUIRE(swung.error_code == ErrorCode::kRoadBoundaryViolation);
    REQUIRE(swung.road_boundary_violated);
  }

  SECTION("Out-of-known-map vehicle footprint yields UNCERTAIN (never silent PASS)") {
    CollisionScene scene;
    scene.known_map_bounds = KnownMapBounds{-10.0, 50.0, -20.0, 20.0};

    // Tractor CG at X=0 -> trailer rear reaches x = -13.5 < -10.0 (outside known map!).
    const auto res = checker.checkPose(GeneralizedCoordinates(0.0, 0.0, 0.0, 0.0), scene);
    REQUIRE(res.verdict == FeasibilityVerdict::kUncertain);
    REQUIRE(res.out_of_known_map);

    // Tractor CG at X=20 -> entire vehicle lies in [6.5, 23.0] subset of [-10, 50] -> PASS.
    const auto inside = checker.checkPose(GeneralizedCoordinates(20.0, 0.0, 0.0, 0.0), scene);
    REQUIRE(inside.verdict == FeasibilityVerdict::kPass);
    REQUIRE_FALSE(inside.out_of_known_map);
  }
}
