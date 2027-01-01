#include "truck_dynamic_minco/interfaces/c_api.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "truck_dynamic_minco/collision/body_collision.hpp"
#include "truck_dynamic_minco/common/parameter_loader.hpp"
#include "truck_dynamic_minco/feasibility/stage_a_planner.hpp"
#include "truck_dynamic_minco/vehicle_model/articulated_truck_model.hpp"

namespace {

void writeError(char* buf, size_t len, const std::string& msg) {
  if (!buf || len == 0) return;
  std::snprintf(buf, len, "%s", msg.c_str());
}

truck_dynamic_minco::CollisionScene buildCollisionScene(
    size_t num_circles, const double* circles_xyr, size_t num_road_pts,
    const double* road_xy_lr) {
  truck_dynamic_minco::CollisionScene scene;
  if (circles_xyr && num_circles > 0) {
    scene.circles.reserve(num_circles);
    for (size_t i = 0; i < num_circles; ++i) {
      scene.circles.push_back(truck_dynamic_minco::CircleObstacle{
          "c_" + std::to_string(i),
          Eigen::Vector2d(circles_xyr[3 * i + 0], circles_xyr[3 * i + 1]),
          circles_xyr[3 * i + 2]});
    }
  }
  if (road_xy_lr && num_road_pts >= 2) {
    truck_dynamic_minco::RoadCorridor road;
    road.centerline_m.reserve(num_road_pts);
    road.left_width_m.reserve(num_road_pts);
    road.right_width_m.reserve(num_road_pts);
    for (size_t i = 0; i < num_road_pts; ++i) {
      road.centerline_m.emplace_back(road_xy_lr[4 * i + 0],
                                     road_xy_lr[4 * i + 1]);
      road.left_width_m.push_back(road_xy_lr[4 * i + 2]);
      road.right_width_m.push_back(road_xy_lr[4 * i + 3]);
    }
    scene.road_corridor = std::move(road);
  }
  return scene;
}

}  // namespace

extern "C" {

int tdm_validate_parameter_file(const char* yaml_path,
                                int* hard_constraint_eligible, char* err_buf,
                                size_t err_buf_len) {
  if (hard_constraint_eligible) *hard_constraint_eligible = 0;
  if (!yaml_path) {
    writeError(err_buf, err_buf_len, "yaml_path is null");
    return 1;
  }
  const auto res = truck_dynamic_minco::loadVehicleParametersFromFile(yaml_path);
  if (!res.ok()) {
    writeError(err_buf, err_buf_len, res.status.message);
    return static_cast<int>(res.status.code);
  }
  if (hard_constraint_eligible) {
    *hard_constraint_eligible =
        truck_dynamic_minco::isEligibleForHardConstraints(*res.value) ? 1 : 0;
  }
  writeError(err_buf, err_buf_len, "");
  return 0;
}

int tdm_simulate_trip(
    const char* yaml_path, int tire_mode, int enable_load_transfer,
    int enable_rolling_resistance, const TdmParameterOverrides* overrides,
    const double q0[4], const double qdot0[4], double delta0_rad,
    double fx0_n, size_t num_samples, const double* time_sec,
    const double* delta_cmd_rad, const double* fx_cmd_n,
    const double* road_mu, double max_substep_dt_s, TdmReplayOutput* out,
    char* err_buf, size_t err_buf_len) {
  using namespace truck_dynamic_minco;

  if (!yaml_path || !q0 || !qdot0 || !time_sec || !delta_cmd_rad || !fx_cmd_n ||
      !out || num_samples == 0) {
    writeError(err_buf, err_buf_len, "Null pointer or zero num_samples");
    return 1;
  }
  if (!std::isfinite(max_substep_dt_s) || max_substep_dt_s <= 0.0) {
    writeError(err_buf, err_buf_len, "max_substep_dt_s must be > 0");
    return 1;
  }

  auto param_res = loadVehicleParametersFromFile(yaml_path);
  if (!param_res.ok()) {
    writeError(err_buf, err_buf_len, param_res.status.message);
    return static_cast<int>(param_res.status.code);
  }

  VehicleParameters params = *param_res.value;
  if (overrides) {
    if (std::isfinite(overrides->tractor_front_c_alpha)) {
      params.tires.tractor_front.cornering_stiffness_n_per_rad =
          overrides->tractor_front_c_alpha;
    }
    if (std::isfinite(overrides->tractor_drive_c_alpha)) {
      params.tires.tractor_drive_group.cornering_stiffness_n_per_rad =
          overrides->tractor_drive_c_alpha;
    }
    if (std::isfinite(overrides->trailer_axle_c_alpha)) {
      params.tires.trailer_axle_group.cornering_stiffness_n_per_rad =
          overrides->trailer_axle_c_alpha;
    }
    if (std::isfinite(overrides->tractor_yaw_inertia_kgm2)) {
      params.mass_properties.tractor_yaw_inertia_kgm2 =
          overrides->tractor_yaw_inertia_kgm2;
    }
    if (std::isfinite(overrides->trailer_yaw_inertia_kgm2)) {
      params.mass_properties.trailer_yaw_inertia_kgm2 =
          overrides->trailer_yaw_inertia_kgm2;
    }
    if (std::isfinite(overrides->steering_time_constant_s)) {
      params.actuators.steering.time_constant_s =
          overrides->steering_time_constant_s;
    }
    if (std::isfinite(overrides->trailer_mass_kg) &&
        overrides->trailer_mass_kg > 0.0) {
      const double old_m2 = params.mass_properties.trailer_mass_kg;
      const double new_m2 = overrides->trailer_mass_kg;
      const double delta_weight =
          (new_m2 - old_m2) * kStandardGravityMps2;
      params.mass_properties.trailer_mass_kg = new_m2;
      // Distribute extra trailer payload weight consistently between trailer axle & tractor drive axle.
      params.geometry.trailer_axle_group.static_normal_load_n +=
          0.60 * delta_weight;
      params.geometry.tractor_drive_axle_group.static_normal_load_n +=
          0.40 * delta_weight;
    }
    const Status st = validateVehicleParameters(params);
    if (!st.ok()) {
      writeError(err_buf, err_buf_len,
                 "Invalid parameter override: " + st.message);
      return static_cast<int>(st.code);
    }
  }

  TruckModelOptions opts;
  opts.tire_model_type = (tire_mode == 1) ? TireModelType::kFialaNonlinear
                                          : TireModelType::kLinear;
  opts.enable_quasi_static_load_transfer = (enable_load_transfer != 0);
  opts.enable_rolling_resistance = (enable_rolling_resistance != 0);

  ArticulatedTruckModel model(params, opts);

  ExtendedTruckState state;
  state.q = GeneralizedCoordinates(q0[0], q0[1], q0[2], q0[3]);
  state.qdot = GeneralizedVelocity(qdot0[0], qdot0[1], qdot0[2], qdot0[3]);
  state.steering_actual_rad = delta0_rad;
  state.longitudinal_force_actual_n = fx0_n;
  state.time_sec = time_sec[0];

  auto recordSample = [&](size_t idx, const TruckDynamicsSnapshot& snap) {
    if (out->x1_m) out->x1_m[idx] = snap.state.q(kIdxTractorX);
    if (out->y1_m) out->y1_m[idx] = snap.state.q(kIdxTractorY);
    if (out->psi1_rad) out->psi1_rad[idx] = snap.state.q(kIdxTractorYaw);
    if (out->psi2_rad) out->psi2_rad[idx] = snap.state.q(kIdxTrailerYaw);
    if (out->vx1_mps) out->vx1_mps[idx] = snap.tractor_body_vel_mps.x();
    if (out->vy1_mps) out->vy1_mps[idx] = snap.tractor_body_vel_mps.y();
    if (out->r1_radps) out->r1_radps[idx] = snap.state.qdot(kIdxTractorYaw);
    if (out->r2_radps) out->r2_radps[idx] = snap.state.qdot(kIdxTrailerYaw);
    if (out->beta_rad) out->beta_rad[idx] = snap.articulation_angle_wrapped_rad;
    if (out->delta_actual_rad) {
      out->delta_actual_rad[idx] = snap.state.steering_actual_rad;
    }
    if (out->max_friction_utilization) {
      out->max_friction_utilization[idx] = snap.max_tire_friction_utilization;
    }
    if (out->max_abs_ltr) {
      out->max_abs_ltr[idx] = snap.max_abs_load_transfer_ratio;
    }
  };

  for (size_t k = 0; k < num_samples; ++k) {
    TruckControlCommand cmd;
    cmd.steering_command_rad = delta_cmd_rad[k];
    cmd.longitudinal_force_command_n = fx_cmd_n[k];
    if (road_mu && std::isfinite(road_mu[k])) {
      cmd.road_friction_mu_override = road_mu[k];
    }

    const auto snap_res = model.evaluate(state, cmd);
    if (!snap_res.ok()) {
      writeError(err_buf, err_buf_len, snap_res.status.message);
      return static_cast<int>(snap_res.status.code);
    }
    recordSample(k, *snap_res.value);

    if (k + 1 < num_samples) {
      const double dt_total = time_sec[k + 1] - time_sec[k];
      if (!std::isfinite(dt_total) || dt_total <= 0.0) {
        writeError(err_buf, err_buf_len,
                   "Timestamps must be strictly increasing and finite");
        return static_cast<int>(ErrorCode::kInvalidInputState);
      }
      const int n_sub =
          std::max(1, static_cast<int>(std::ceil(dt_total / max_substep_dt_s)));
      const double h = dt_total / static_cast<double>(n_sub);
      for (int s = 0; s < n_sub; ++s) {
        const auto next_res = model.stepRK4(state, cmd, h);
        if (!next_res.ok()) {
          writeError(err_buf, err_buf_len, next_res.status.message);
          return static_cast<int>(next_res.status.code);
        }
        state = *next_res.value;
      }
    }
  }

  writeError(err_buf, err_buf_len, "");
  return 0;
}

int tdm_check_trajectory_collision(
    const char* yaml_path, size_t num_samples, const double* x1_m,
    const double* y1_m, const double* psi1_rad, const double* psi2_rad,
    size_t num_circles, const double* circles_xyr, size_t num_road_pts,
    const double* road_xy_lr, double max_corner_step_m,
    double safety_margin_m, TdmCollisionSummary* summary, char* err_buf,
    size_t err_buf_len) {
  using namespace truck_dynamic_minco;
  if (!yaml_path || !x1_m || !y1_m || !psi1_rad || !psi2_rad || !summary ||
      num_samples == 0) {
    writeError(err_buf, err_buf_len, "Invalid null pointer or zero samples");
    return 1;
  }
  const auto param_res = loadVehicleParametersFromFile(yaml_path);
  if (!param_res.ok()) {
    writeError(err_buf, err_buf_len, param_res.status.message);
    return static_cast<int>(param_res.status.code);
  }

  std::vector<GeneralizedCoordinates> qs;
  qs.reserve(num_samples);
  for (size_t i = 0; i < num_samples; ++i) {
    qs.emplace_back(x1_m[i], y1_m[i], psi1_rad[i], psi2_rad[i]);
  }
  const CollisionScene scene = buildCollisionScene(num_circles, circles_xyr,
                                                   num_road_pts, road_xy_lr);
  ArticulatedCollisionChecker checker(param_res.value->geometry);
  const auto res =
      checker.checkTrajectory(qs, scene, max_corner_step_m, safety_margin_m);

  summary->verdict = static_cast<int>(res.verdict);
  summary->error_code = static_cast<int>(res.error_code);
  summary->tractor_obstacle_clearance_m = res.tractor_obstacle_clearance_m;
  summary->trailer_obstacle_clearance_m = res.trailer_obstacle_clearance_m;
  summary->tractor_road_clearance_m = res.tractor_road_clearance_m;
  summary->trailer_road_clearance_m = res.trailer_road_clearance_m;
  summary->min_overall_clearance_m = res.min_overall_clearance_m;
  summary->sweep_collision_detected = res.sweep_collision_detected ? 1 : 0;
  writeError(err_buf, err_buf_len, res.detail);
  return 0;
}

int tdm_run_stage_a_plan(
    const char* yaml_path, size_t num_waypoints, const double* waypoints_xy,
    double start_yaw_rad, double end_yaw_rad, double start_speed_mps,
    double road_speed_limit_mps, double max_lat_accel_mps2, double road_mu,
    size_t num_circles, const double* circles_xyr, size_t num_road_pts,
    const double* road_xy_lr, int allow_provisional_prototype,
    size_t max_out_points, double* out_time_sec, double* out_x1_m,
    double* out_y1_m, double* out_psi1_rad, double* out_psi2_rad,
    double* out_vx1_mps, double* out_vy1_mps, double* out_r1_radps,
    double* out_r2_radps, double* out_delta_rad, double* out_dcmd_rad,
    double* out_ax_mps2, TdmStageASummary* summary, char* err_buf,
    size_t err_buf_len) {
  using namespace truck_dynamic_minco;
  if (!yaml_path || !waypoints_xy || num_waypoints < 2 || !summary) {
    writeError(err_buf, err_buf_len, "Invalid inputs to tdm_run_stage_a_plan");
    return 1;
  }
  const auto param_res = loadVehicleParametersFromFile(yaml_path);
  if (!param_res.ok()) {
    writeError(err_buf, err_buf_len, param_res.status.message);
    return static_cast<int>(param_res.status.code);
  }

  std::vector<Eigen::Vector2d> wps;
  wps.reserve(num_waypoints);
  for (size_t i = 0; i < num_waypoints; ++i) {
    wps.emplace_back(waypoints_xy[2 * i + 0], waypoints_xy[2 * i + 1]);
  }
  const CollisionScene scene = buildCollisionScene(num_circles, circles_xyr,
                                                   num_road_pts, road_xy_lr);

  ValidationInputState init;
  init.state.q = GeneralizedCoordinates(wps.front().x(), wps.front().y(),
                                        start_yaw_rad, start_yaw_rad);
  init.state.qdot = GeneralizedVelocity(
      start_speed_mps * std::cos(start_yaw_rad),
      start_speed_mps * std::sin(start_yaw_rad), 0.0, 0.0);
  init.state.steering_actual_rad = 0.0;
  init.state.longitudinal_force_actual_n = 2700.0;
  init.tractor_pose_quality = SignalQuality::kMeasured;
  init.trailer_yaw_quality = SignalQuality::kMeasured;
  init.steering_quality = SignalQuality::kMeasured;

  StageAPlanConfig cfg;
  cfg.speed_config.road_speed_limit_mps = road_speed_limit_mps;
  cfg.speed_config.start_speed_mps = start_speed_mps;
  cfg.speed_config.max_lateral_accel_mps2 = max_lat_accel_mps2;
  cfg.speed_config.road_friction_mu_override = road_mu;
  cfg.validation_config.road_friction_mu_override = road_mu;
  cfg.validation_config.road_friction_confidence_override = 0.90;
  cfg.validation_config.allow_provisional_prototype_pass =
      (allow_provisional_prototype != 0);

  StageAPlanner planner(*param_res.value);
  const StageAPlanResult res =
      planner.plan(wps, start_yaw_rad, end_yaw_rad, init, scene, cfg);

  const auto& traj = res.feasibility_report.closed_loop_trajectory;
  const size_t n_copy = std::min(max_out_points, traj.size());
  for (size_t i = 0; i < n_copy; ++i) {
    if (out_time_sec) out_time_sec[i] = traj[i].time_from_start_sec;
    if (out_x1_m) out_x1_m[i] = traj[i].x_tractor_cg_m;
    if (out_y1_m) out_y1_m[i] = traj[i].y_tractor_cg_m;
    if (out_psi1_rad) out_psi1_rad[i] = traj[i].yaw_tractor_rad;
    if (out_psi2_rad) out_psi2_rad[i] = traj[i].yaw_trailer_rad;
    if (out_vx1_mps) out_vx1_mps[i] = traj[i].vx_tractor_mps;
    if (out_vy1_mps) out_vy1_mps[i] = traj[i].vy_tractor_mps;
    if (out_r1_radps) out_r1_radps[i] = traj[i].yaw_rate_tractor_radps;
    if (out_r2_radps) out_r2_radps[i] = traj[i].yaw_rate_trailer_radps;
    if (out_delta_rad) out_delta_rad[i] = traj[i].steering_actual_rad;
    if (out_dcmd_rad) out_dcmd_rad[i] = traj[i].steering_command_rad;
    if (out_ax_mps2) out_ax_mps2[i] = traj[i].ax_longitudinal_mps2;
  }

  summary->verdict = static_cast<int>(res.verdict);
  summary->error_code = static_cast<int>(res.error_code);
  summary->attempts_used = res.attempts_used;
  summary->num_traj_points = n_copy;
  summary->total_duration_sec = res.speed_profile.total_duration_sec;
  summary->max_tire_friction_utilization =
      res.feasibility_report.summary.max_tire_friction_utilization;
  summary->max_abs_lateral_accel_mps2 =
      res.feasibility_report.summary.max_abs_lateral_accel_mps2;
  summary->max_abs_articulation_rad =
      res.feasibility_report.summary.max_abs_articulation_rad;
  summary->max_abs_steering_rate_radps =
      res.feasibility_report.summary.max_abs_steering_rate_radps;
  summary->max_load_transfer_ratio =
      res.feasibility_report.summary.max_load_transfer_ratio;
  summary->min_obstacle_clearance_m =
      res.feasibility_report.summary.min_obstacle_clearance_m;
  summary->min_road_clearance_m = res.feasibility_report.min_road_clearance_m;

  writeError(err_buf, err_buf_len, "");
  return 0;
}

}  // extern "C"
