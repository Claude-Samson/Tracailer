#include "truck_dynamic_minco/minco/single_trailer_trajectory.hpp"

#include <algorithm>
#include <cmath>

#include "truck_dynamic_minco/common/math_utils.hpp"

namespace truck_dynamic_minco {

Result<minco::PolyTrajectory<2, 5>> SingleTrailerPathBuilder::fitQuintic2DPath(
    const std::vector<Eigen::Vector2d>& waypoints_m, double start_yaw_rad,
    double end_yaw_rad, double nominal_param_speed) {
  if (waypoints_m.size() < 2) {
    return Result<minco::PolyTrajectory<2, 5>>::Error(
        ErrorCode::kInvalidInputState,
        "fitQuintic2DPath requires at least 2 waypoints");
  }
  if (!isFinite(start_yaw_rad) || !isFinite(end_yaw_rad) ||
      !isFinite(nominal_param_speed) || nominal_param_speed <= 0.0) {
    return Result<minco::PolyTrajectory<2, 5>>::Error(
        ErrorCode::kInvalidInputState,
        "Invalid yaw or nominal_param_speed in fitQuintic2DPath");
  }
  for (const auto& pt : waypoints_m) {
    if (!isFiniteMatrix(pt)) {
      return Result<minco::PolyTrajectory<2, 5>>::Error(
          ErrorCode::kInvalidInputState, "Non-finite waypoint in fitQuintic2DPath");
    }
  }

  const int n_pieces = static_cast<int>(waypoints_m.size()) - 1;
  Eigen::VectorXd ts(n_pieces);
  for (int i = 0; i < n_pieces; ++i) {
    const double seg_len = (waypoints_m[static_cast<std::size_t>(i + 1)] -
                            waypoints_m[static_cast<std::size_t>(i)])
                               .norm();
    if (seg_len < 1e-4) {
      return Result<minco::PolyTrajectory<2, 5>>::Error(
          ErrorCode::kInvalidInputState,
          "Consecutive waypoints are degenerate (< 1e-4 m)");
    }
    ts(i) = seg_len / nominal_param_speed;
  }

  minco::MinJerkOpt<2> opt;
  Status st = opt.reset(n_pieces);
  if (!st.ok()) {
    return Result<minco::PolyTrajectory<2, 5>>::Error(st.code, st.message);
  }

  minco::MinJerkOpt<2>::BoundaryPVA head_pva =
      minco::MinJerkOpt<2>::BoundaryPVA::Zero();
  head_pva.col(0) = waypoints_m.front();
  head_pva.col(1) = nominal_param_speed * headingUnitVector(start_yaw_rad);

  minco::MinJerkOpt<2>::BoundaryPVA tail_pva =
      minco::MinJerkOpt<2>::BoundaryPVA::Zero();
  tail_pva.col(0) = waypoints_m.back();
  tail_pva.col(1) = nominal_param_speed * headingUnitVector(end_yaw_rad);

  Eigen::Matrix<double, 2, Eigen::Dynamic> in_ps(2, n_pieces - 1);
  for (int i = 0; i < n_pieces - 1; ++i) {
    in_ps.col(i) = waypoints_m[static_cast<std::size_t>(i + 1)];
  }

  st = opt.generate(head_pva, tail_pva, in_ps, ts);
  if (!st.ok()) {
    return Result<minco::PolyTrajectory<2, 5>>::Error(st.code, st.message);
  }
  return Result<minco::PolyTrajectory<2, 5>>::Ok(opt.getTraj());
}

Result<std::vector<GeometricPathSample>>
SingleTrailerPathBuilder::sampleAndPropagateTrailer(
    const minco::PolyTrajectory<2, 5>& path_2d,
    const VehicleGeometry& geometry, double initial_trailer_yaw_rad,
    double sample_ds_m) {
  if (path_2d.empty()) {
    return Result<std::vector<GeometricPathSample>>::Error(
        ErrorCode::kNoGeometricPath, "Empty 2D MINCO trajectory");
  }
  if (!isFinite(initial_trailer_yaw_rad) || !isFinite(sample_ds_m) ||
      sample_ds_m <= 1e-4) {
    return Result<std::vector<GeometricPathSample>>::Error(
        ErrorCode::kInvalidInputState,
        "Invalid initial_trailer_yaw_rad or sample_ds_m");
  }
  if (geometry.tractor_cg_to_hitch_m <= 0.0 ||
      geometry.trailer_cg_to_hitch_m <= 0.0 ||
      geometry.trailer_axle_group_x_m >= 0.0) {
    return Result<std::vector<GeometricPathSample>>::Error(
        ErrorCode::kInvalidVehicleParameter,
        "Invalid hitch or trailer axle geometry");
  }

  const double total_param_t = path_2d.totalDuration();
  if (!isFinite(total_param_t) || total_param_t <= 0.0) {
    return Result<std::vector<GeometricPathSample>>::Error(
        ErrorCode::kNoGeometricPath, "Non-positive trajectory duration");
  }

  // First pass: dense parameter sampling to build exact arc-length lookup table.
  const int dense_n = std::max(50, static_cast<int>(std::ceil(total_param_t * 100.0)));
  std::vector<double> t_grid(static_cast<std::size_t>(dense_n + 1));
  std::vector<double> s_grid(static_cast<std::size_t>(dense_n + 1), 0.0);
  t_grid[0] = 0.0;
  Eigen::Vector2d prev_p = path_2d.getPos(0.0);
  for (int i = 1; i <= dense_n; ++i) {
    const double ti = total_param_t * static_cast<double>(i) / dense_n;
    t_grid[static_cast<std::size_t>(i)] = ti;
    const Eigen::Vector2d p = path_2d.getPos(ti);
    s_grid[static_cast<std::size_t>(i)] =
        s_grid[static_cast<std::size_t>(i - 1)] + (p - prev_p).norm();
    prev_p = p;
  }

  const double total_s = s_grid.back();
  if (total_s < 1e-4) {
    return Result<std::vector<GeometricPathSample>>::Error(
        ErrorCode::kNoGeometricPath, "Path total arc length is degenerate");
  }

  const int num_intervals =
      std::max(1, static_cast<int>(std::ceil(total_s / sample_ds_m)));
  const double actual_ds = total_s / static_cast<double>(num_intervals);

  auto paramTFromS = [&](double s_query) -> double {
    if (s_query <= 0.0) return 0.0;
    if (s_query >= total_s) return total_param_t;
    const auto it = std::lower_bound(s_grid.begin(), s_grid.end(), s_query);
    const std::size_t hi =
        static_cast<std::size_t>(std::distance(s_grid.begin(), it));
    if (hi == 0) return 0.0;
    const std::size_t lo = hi - 1;
    const double ds_seg = s_grid[hi] - s_grid[lo];
    const double alpha = (ds_seg > 1e-12) ? ((s_query - s_grid[lo]) / ds_seg) : 0.0;
    return t_grid[lo] + alpha * (t_grid[hi] - t_grid[lo]);
  };

  const HitchKinematics hitch(geometry);
  std::vector<GeometricPathSample> samples;
  samples.reserve(static_cast<std::size_t>(num_intervals + 1));

  double psi1_unwrapped = 0.0;
  for (int k = 0; k <= num_intervals; ++k) {
    const double sk = static_cast<double>(k) * actual_ds;
    const double tk = paramTFromS(sk);
    const Eigen::Vector2d pos = path_2d.getPos(tk);
    const Eigen::Vector2d vel = path_2d.getVel(tk);
    const Eigen::Vector2d acc = path_2d.getAcc(tk);
    const double speed = vel.norm();
    if (speed < 1e-6) {
      return Result<std::vector<GeometricPathSample>>::Error(
          ErrorCode::kNoGeometricPath,
          "Zero geometric tangent speed along MINCO curve");
    }

    const double yaw_wrapped = std::atan2(vel.y(), vel.x());
    if (k == 0) {
      psi1_unwrapped = yaw_wrapped;
    } else {
      psi1_unwrapped = unwrapAngle(psi1_unwrapped, yaw_wrapped);
    }

    const double cross_va = vel.x() * acc.y() - vel.y() * acc.x();
    const double kappa = cross_va / (speed * speed * speed);

    GeometricPathSample smp;
    smp.arc_length_m = sk;
    smp.tractor_cg_pos_m = pos;
    smp.yaw_tractor_rad = psi1_unwrapped;
    smp.curvature_inv_m = kappa;
    samples.push_back(smp);
  }

  // Compute d(kappa)/ds via central/one-sided differences.
  const std::size_t m = samples.size();
  for (std::size_t k = 0; k < m; ++k) {
    if (m == 1) {
      samples[k].dkappa_ds_inv_m2 = 0.0;
    } else if (k == 0) {
      samples[k].dkappa_ds_inv_m2 =
          (samples[1].curvature_inv_m - samples[0].curvature_inv_m) / actual_ds;
    } else if (k == m - 1) {
      samples[k].dkappa_ds_inv_m2 =
          (samples[m - 1].curvature_inv_m - samples[m - 2].curvature_inv_m) /
          actual_ds;
    } else {
      samples[k].dkappa_ds_inv_m2 =
          (samples[k + 1].curvature_inv_m - samples[k - 1].curvature_inv_m) /
          (2.0 * actual_ds);
    }
  }

  // Propagate trailer yaw psi2(s) via RK4 along arc length using exact fifth-wheel low-speed kinematics:
  //   d psi2 / ds = (sin(psi1 - psi2) - L_tail_equiv * kappa * cos(psi1 - psi2)) / L_head_equiv
  // STRICTLY NO ARTICULATION ANGLE CLIPPING (05_TRACAILER_MIGRATION_AUDIT §3.3).
  double psi2 = initial_trailer_yaw_rad;
  for (std::size_t k = 0; k < m; ++k) {
    samples[k].yaw_trailer_rad = psi2;
    samples[k].articulation_angle_rad =
        angleDiff(samples[k].yaw_tractor_rad, psi2);
    samples[k].trailer_cg_pos_m = hitch.trailerCgPosition(samples[k].q());

    if (k + 1 < m) {
      const double psi1_a = samples[k].yaw_tractor_rad;
      const double psi1_b = samples[k + 1].yaw_tractor_rad;
      const double psi1_m = 0.5 * (psi1_a + psi1_b);
      const double kap_a = samples[k].curvature_inv_m;
      const double kap_b = samples[k + 1].curvature_inv_m;
      const double kap_m = 0.5 * (kap_a + kap_b);

      auto rhs = [&](double p1, double kap, double p2) {
        return hitch.lowSpeedKinematicTrailerYawRate(1.0, kap, p1 - p2);
      };

      const double k1 = rhs(psi1_a, kap_a, psi2);
      const double k2 = rhs(psi1_m, kap_m, psi2 + 0.5 * actual_ds * k1);
      const double k3 = rhs(psi1_m, kap_m, psi2 + 0.5 * actual_ds * k2);
      const double k4 = rhs(psi1_b, kap_b, psi2 + actual_ds * k3);
      psi2 += (actual_ds / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
  }

  return Result<std::vector<GeometricPathSample>>::Ok(std::move(samples));
}

}  // namespace truck_dynamic_minco
