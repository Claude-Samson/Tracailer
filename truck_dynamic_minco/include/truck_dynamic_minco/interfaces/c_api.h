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
  double trailer_mass_kg;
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

// Summary result of independent C++ full-body swept collision check.
typedef struct TdmCollisionSummary {
  int verdict;  // 0 = PASS, 1 = FAIL, 2 = UNCERTAIN
  int error_code;
  double tractor_obstacle_clearance_m;
  double trailer_obstacle_clearance_m;
  double tractor_road_clearance_m;
  double trailer_road_clearance_m;
  double min_overall_clearance_m;
  int sweep_collision_detected;
} TdmCollisionSummary;

// Summary result of C++ Stage A planner (for P2 warm start & P1 vs P2 comparison).
typedef struct TdmStageASummary {
  int verdict;  // 0 = PASS, 1 = FAIL, 2 = UNCERTAIN
  int error_code;
  int attempts_used;
  size_t num_traj_points;
  double total_duration_sec;
  double max_tire_friction_utilization;
  double max_abs_lateral_accel_mps2;
  double max_abs_articulation_rad;
  double max_abs_steering_rate_radps;
  double max_load_transfer_ratio;
  double min_obstacle_clearance_m;
  double min_road_clearance_m;
} TdmStageASummary;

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

// Independent C++ full-body + swept collision check on a trajectory q[0..N-1].
// circles_xyr: flat [cx, cy, r, ...] of length 3 * num_circles (may be NULL if 0).
// road_xy_lr: flat [x, y, left_w, right_w, ...] of length 4 * num_road_pts (may be NULL if 0).
int tdm_check_trajectory_collision(
    const char* yaml_path, size_t num_samples, const double* x1_m,
    const double* y1_m, const double* psi1_rad, const double* psi2_rad,
    size_t num_circles, const double* circles_xyr, size_t num_road_pts,
    const double* road_xy_lr, double max_corner_step_m,
    double safety_margin_m, TdmCollisionSummary* summary, char* err_buf,
    size_t err_buf_len);

// Run C++ StageAPlanner on 2D waypoints and return closed-loop validated trajectory for P2 warm start.
// Outputs are written up to max_out_points into caller-allocated arrays.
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
    size_t err_buf_len);

#ifdef __cplusplus
}
#endif
