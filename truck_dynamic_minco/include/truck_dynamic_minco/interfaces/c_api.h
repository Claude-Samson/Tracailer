#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Optional parameter overrides for parameter identification (NaN = keep YAML value).
typedef struct TdmParameterOverrides {
  double tractor_front_c_alpha;
  double tractor_drive_c_alpha;
  double trailer_axle_c_alpha;
  double tractor_yaw_inertia_kgm2;
  double trailer_yaw_inertia_kgm2;
  double steering_time_constant_s;
} TdmParameterOverrides;

// Output trajectory buffers of length N allocated by caller.
typedef struct TdmReplayOutput {
  double* x1_m;
  double* y1_m;
  double* psi1_rad;
  double* psi2_rad;
  double* vx1_mps;
  double* vy1_mps;
  double* r1_radps;
  double* r2_radps;
  double* beta_rad;
  double* delta_actual_rad;
  double* max_friction_utilization;
  double* max_abs_ltr;
} TdmReplayOutput;

// Simulate an open-loop trip using the C++17 ArticulatedTruckModel.
// tire_mode: 0 = linear, 1 = fiala_nonlinear.
// q0[4] = [X1, Y1, psi1, psi2], qdot0[4] = [X1dot, Y1dot, psi1dot, psi2dot].
// Returns 0 on success, non-zero error code otherwise.
int tdm_simulate_trip(
    const char* yaml_path, int tire_mode, int enable_load_transfer,
    int enable_rolling_resistance, const TdmParameterOverrides* overrides,
    const double q0[4], const double qdot0[4], double delta0_rad,
    double fx0_n, size_t num_samples, const double* time_sec,
    const double* delta_cmd_rad, const double* fx_cmd_n,
    const double* road_mu, double max_substep_dt_s, TdmReplayOutput* out,
    char* err_buf, size_t err_buf_len);

// Validate a vehicle parameter YAML file through the strict C++ loader.
// Returns 0 if valid, non-zero otherwise. Sets *hard_constraint_eligible to 1 or 0.
int tdm_validate_parameter_file(const char* yaml_path,
                                int* hard_constraint_eligible, char* err_buf,
                                size_t err_buf_len);

#ifdef __cplusplus
}
#endif
