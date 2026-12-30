#include "truck_dynamic_minco/interfaces/c_api.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

#include "truck_dynamic_minco/common/parameter_loader.hpp"
#include "truck_dynamic_minco/vehicle_model/articulated_truck_model.hpp"

namespace {

void writeError(char* buf, size_t len, const std::string& msg) {
  if (!buf || len == 0) return;
  std::snprintf(buf, len, "%s", msg.c_str());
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

}  // extern "C"
