#include "truck_dynamic_minco/feasibility/dynamic_feasibility_validator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

#include "truck_dynamic_minco/common/math_utils.hpp"

namespace truck_dynamic_minco {
namespace {

struct InterpolatedReference {
  double arc_length_m{0.0};
  Eigen::Vector2d tractor_pos_m{Eigen::Vector2d::Zero()};
  double yaw_tractor_rad{0.0};
  double curvature_inv_m{0.0};
  double speed_mps{0.0};
  double accel_mps2{0.0};
};

InterpolatedReference sampleProfileAtTime(const SpeedProfileResult& profile,
                                          double t_query) {
  const auto& samples = profile.samples;
  if (t_query <= samples.front().time_from_start_sec) {
    const auto& s0 = samples.front();
    return InterpolatedReference{s0.arc_length_m, s0.path.tractor_cg_pos_m,
                                 s0.path.yaw_tractor_rad,
                                 s0.path.curvature_inv_m, s0.speed_mps,
                                 s0.accel_mps2};
  }
  if (t_query >= samples.back().time_from_start_sec) {
    const auto& sn = samples.back();
    return InterpolatedReference{sn.arc_length_m, sn.path.tractor_cg_pos_m,
                                 sn.path.yaw_tractor_rad,
                                 sn.path.curvature_inv_m, sn.speed_mps,
                                 sn.accel_mps2};
  }

  auto it = std::lower_bound(
      samples.begin(), samples.end(), t_query,
      [](const SpeedProfileSample& s, double t) {
        return s.time_from_start_sec < t;
      });
  const std::size_t hi =
      static_cast<std::size_t>(std::distance(samples.begin(), it));
  const std::size_t lo = (hi > 0) ? (hi - 1) : 0;
  const auto& a = samples[lo];
  const auto& b = samples[hi];
  const double dt = b.time_from_start_sec - a.time_from_start_sec;
  const double alpha =
      (dt > 1e-12) ? std::clamp((t_query - a.time_from_start_sec) / dt, 0.0, 1.0)
                   : 0.0;

  InterpolatedReference ref;
  ref.arc_length_m = a.arc_length_m + alpha * (b.arc_length_m - a.arc_length_m);
  ref.tractor_pos_m =
      a.path.tractor_cg_pos_m +
      alpha * (b.path.tractor_cg_pos_m - a.path.tractor_cg_pos_m);
  ref.yaw_tractor_rad =
      a.path.yaw_tractor_rad +
      alpha * angleDiff(b.path.yaw_tractor_rad, a.path.yaw_tractor_rad);
  ref.curvature_inv_m =
      a.path.curvature_inv_m +
      alpha * (b.path.curvature_inv_m - a.path.curvature_inv_m);
  ref.speed_mps = a.speed_mps + alpha * (b.speed_mps - a.speed_mps);
  ref.accel_mps2 = a.accel_mps2 + alpha * (b.accel_mps2 - a.accel_mps2);
  return ref;
}

void updatePeak(PeakObservedMetric* metric, double candidate_abs, double t_sec,
                double s_m) noexcept {
  if (candidate_abs > metric->value) {
    metric->value = candidate_abs;
    metric->time_sec = t_sec;
    metric->arc_length_m = s_m;
  }
}

}  // namespace

DynamicFeasibilityValidator::DynamicFeasibilityValidator(
    const VehicleParameters& params)
    : params_(params),
      plant_(params,
             TruckModelOptions{TireModelType::kFialaNonlinear,
                               /*enable_quasi_static_load_transfer=*/true,
                               /*enable_rolling_resistance=*/true,
                               /*load_transfer_fixed_point_iters=*/6}),
      collision_checker_(params.geometry) {}

DetailedFeasibilityReport DynamicFeasibilityValidator::validate(
    const SpeedProfileResult& reference_profile,
    const ValidationInputState& initial_input, const CollisionScene& scene,
    const FeasibilityValidationConfig& config) const {
  DetailedFeasibilityReport rep;
  rep.summary.vehicle_parameter_version =
      params_.parameter_set_id + " (" + params_.content_checksum + ")";
  rep.summary.model_version = kModelVersion;
  rep.summary.validator_version = kValidatorVersion;
  rep.provisional_parameters_used = !isEligibleForHardConstraints(params_);
  rep.summary.min_normal_load_n = std::numeric_limits<double>::infinity();
  rep.summary.min_obstacle_clearance_m = std::numeric_limits<double>::infinity();

  auto failImmediately = [&](ErrorCode code, const std::string& reason,
                             FeasibilityVerdict verdict =
                                 FeasibilityVerdict::kFail) {
    rep.summary.verdict = verdict;
    rep.summary.failure_code = code;
    rep.summary.violated_constraints.push_back(reason);
    return rep;
  };

  // 1. Validate inputs, state freshness, and sensor quality gates.
  const Status param_st = validateVehicleParameters(params_);
  if (!param_st.ok()) {
    return failImmediately(ErrorCode::kInvalidVehicleParameter,
                           "Invalid vehicle parameters: " + param_st.message);
  }
  if (reference_profile.samples.size() < 2 ||
      reference_profile.total_duration_sec <= 0.0) {
    return failImmediately(ErrorCode::kNoGeometricPath,
                           "Reference speed profile is empty or zero-duration");
  }
  if (!isFinite(config.integration_dt_s) || config.integration_dt_s <= 1e-5) {
    return failImmediately(ErrorCode::kInvalidInputState,
                           "Invalid integration_dt_s");
  }
  if (!isFiniteMatrix(initial_input.state.q) ||
      !isFiniteMatrix(initial_input.state.qdot) ||
      !isFinite(initial_input.state.steering_actual_rad) ||
      !isFinite(initial_input.state.longitudinal_force_actual_n)) {
    return failImmediately(ErrorCode::kInvalidInputState,
                           "Initial truck state contains non-finite values");
  }
  if (initial_input.state_age_sec > initial_input.max_allowed_state_age_sec) {
    return failImmediately(ErrorCode::kStaleState,
                           "Input state exceeds max_allowed_state_age_sec");
  }

  // Missing or low-confidence critical states cannot produce PASS.
  bool uncertain_due_to_inputs = false;
  if (initial_input.tractor_pose_quality == SignalQuality::kMissing ||
      initial_input.trailer_yaw_quality == SignalQuality::kMissing ||
      initial_input.steering_quality == SignalQuality::kMissing) {
    return failImmediately(
        ErrorCode::kInvalidInputState,
        "Missing critical state (tractor pose, trailer yaw, or steering)",
        FeasibilityVerdict::kUncertain);
  }
  if (initial_input.trailer_yaw_quality ==
          SignalQuality::kEstimatedLowConfidence ||
      initial_input.tractor_pose_quality ==
          SignalQuality::kEstimatedLowConfidence) {
    uncertain_due_to_inputs = true;
    rep.summary.violated_constraints.push_back(
        "UNCERTAIN: low-confidence tractor or trailer yaw estimate");
  }

  const double mu =
      config.road_friction_mu_override.value_or(params_.road.friction_estimate);
  const double mu_conf = config.road_friction_confidence_override.value_or(
      params_.road.friction_confidence);
  if (!isFinite(mu) || mu <= 0.0) {
    return failImmediately(ErrorCode::kInvalidVehicleParameter,
                           "Road friction estimate mu must be finite and > 0");
  }
  if (mu_conf < config.min_road_friction_confidence) {
    uncertain_due_to_inputs = true;
    rep.summary.violated_constraints.push_back(
        "UNCERTAIN: road friction confidence below threshold");
  }

  // Initial collision gate.
  const auto init_col = collision_checker_.checkPose(
      initial_input.state.q, scene, config.collision_safety_margin_m);
  if (init_col.verdict == FeasibilityVerdict::kFail) {
    rep.summary.min_obstacle_clearance_m = std::min(
        init_col.tractor_obstacle_clearance_m, init_col.trailer_obstacle_clearance_m);
    rep.min_road_clearance_m = std::min(init_col.tractor_road_clearance_m,
                                        init_col.trailer_road_clearance_m);
    return failImmediately(ErrorCode::kInitialStateInCollision,
                           "Initial state already violates collision/road margin: " +
                               init_col.detail);
  }

  // 2. Closed-loop independent fine-grid simulation through P0 ArticulatedTruckModel.
  const double dt = config.integration_dt_s;
  const double T = reference_profile.total_duration_sec;
  const int num_steps = std::max(1, static_cast<int>(std::ceil(T / dt)));
  const double h = T / static_cast<double>(num_steps);

  const double total_mass = params_.mass_properties.tractor_mass_kg +
                            params_.mass_properties.trailer_mass_kg;
  const double L1 = params_.geometry.tractor_wheelbase_m;
  const double tau_preview = params_.actuators.steering.time_constant_s;
  const double nominal_rr_force =
      0.006 * total_mass * kStandardGravityMps2;

  ExtendedTruckState state = initial_input.state;
  state.time_sec = 0.0;
  double speed_err_integral = 0.0;
  std::size_t closest_idx_hint = 0;

  // Steady-state drive-axle cornering compliance [rad / (m/s^2)] for ADR-003 sideslip compensation:
  // During steady cornering with lateral acceleration ay = v^2 * kappa, the tractor rear axle
  // carries slip angle alpha_d ~ (Fz0_d / (g * C_alpha_d)) * ay, so the tractor body heading
  // leads the path tangent by +alpha_d.
  const double drive_compliance_rad_per_mps2 =
      params_.geometry.tractor_drive_axle_group.static_normal_load_n /
      (kStandardGravityMps2 *
       params_.tires.tractor_drive_group.cornering_stiffness_n_per_rad);
  const double front_compliance_rad_per_mps2 =
      params_.geometry.tractor_front_axle.static_normal_load_n /
      (kStandardGravityMps2 *
       params_.tires.tractor_front.cornering_stiffness_n_per_rad);
  // Understeer gradient K_us [rad / (m/s^2)]: delta_ss = L1*kappa + K_us * ay
  const double understeer_grad =
      front_compliance_rad_per_mps2 - drive_compliance_rad_per_mps2;

  // Pure helper (does not mutate hint unless requested) for closest reference lookup.
  auto findClosestReference = [&](const Eigen::Vector2d& pos_w,
                                  std::size_t hint,
                                  std::size_t* out_idx) -> InterpolatedReference {
    const auto& smps = reference_profile.samples;
    const std::size_t n_s = smps.size();
    const std::size_t lo = (hint > 10) ? (hint - 10) : 0;
    const std::size_t hi = std::min(n_s - 1, hint + 40);
    std::size_t best = hint;
    double best_d2 = std::numeric_limits<double>::infinity();
    for (std::size_t k = lo; k <= hi; ++k) {
      const double d2 = (smps[k].path.tractor_cg_pos_m - pos_w).squaredNorm();
      if (d2 < best_d2) {
        best_d2 = d2;
        best = k;
      }
    }
    if (out_idx) *out_idx = best;

    const std::size_t seg_i = (best + 1 < n_s) ? best : (n_s - 2);
    const auto& a = smps[seg_i];
    const auto& b = smps[seg_i + 1];
    const Eigen::Vector2d ab = b.path.tractor_cg_pos_m - a.path.tractor_cg_pos_m;
    const double len2 = ab.squaredNorm();
    const double alpha =
        (len2 > 1e-12)
            ? std::clamp((pos_w - a.path.tractor_cg_pos_m).dot(ab) / len2, 0.0, 1.0)
            : 0.0;

    InterpolatedReference ref;
    ref.arc_length_m = a.arc_length_m + alpha * (b.arc_length_m - a.arc_length_m);
    ref.tractor_pos_m = a.path.tractor_cg_pos_m + alpha * ab;
    ref.yaw_tractor_rad =
        a.path.yaw_tractor_rad +
        alpha * angleDiff(b.path.yaw_tractor_rad, a.path.yaw_tractor_rad);
    ref.curvature_inv_m =
        a.path.curvature_inv_m +
        alpha * (b.path.curvature_inv_m - a.path.curvature_inv_m);
    ref.speed_mps = a.speed_mps + alpha * (b.speed_mps - a.speed_mps);
    ref.accel_mps2 = a.accel_mps2 + alpha * (b.accel_mps2 - a.accel_mps2);
    return ref;
  };

  bool has_hard_fail = false;
  ErrorCode primary_fail_code = ErrorCode::kOk;
  bool any_out_of_map = false;
  double worst_dyn_severity = 0.0;

  auto recordHardFail = [&](ErrorCode code, const std::string& msg,
                            double severity, double s_m) {
    if (!has_hard_fail) {
      has_hard_fail = true;
      primary_fail_code = code;
    }
    if (std::find(rep.summary.violated_constraints.begin(),
                  rep.summary.violated_constraints.end(),
                  msg) == rep.summary.violated_constraints.end()) {
      rep.summary.violated_constraints.push_back(msg);
    }
    if (severity > worst_dyn_severity) {
      worst_dyn_severity = severity;
      rep.worst_dynamic_violation_arc_length_m = s_m;
    }
  };

  // Decimate stored trajectory points (~50 Hz) while checking EVERY fine step!
  const int record_stride =
      std::max(1, static_cast<int>(std::llround(0.02 / h)));
  rep.closed_loop_trajectory.reserve(
      static_cast<std::size_t>(num_steps / record_stride + 2));

  GeneralizedCoordinates prev_q = state.q;
  for (int step = 0; step <= num_steps; ++step) {
    const double t = step * h;
    const InterpolatedReference ref =
        findClosestReference(state.q.head<2>(), closest_idx_hint, &closest_idx_hint);
    const InterpolatedReference ref_ff = sampleProfileAtTime(
        reference_profile, std::min(T, t + tau_preview));

    // Geometric cross-track error at tractor CG (closest path projection).
    const Eigen::Vector2d pos_err_w = state.q.head<2>() - ref.tractor_pos_m;
    const double c_ref = std::cos(ref.yaw_tractor_rad);
    const double s_ref = std::sin(ref.yaw_tractor_rad);
    const double e_lat = -s_ref * pos_err_w.x() + c_ref * pos_err_w.y();
    const double e_psi = angleDiff(ref.yaw_tractor_rad, state.q(kIdxTractorYaw));

    const Eigen::Vector2d v_body =
        plant_.hitch().tractorBodyVelocity(state.q, state.qdot);
    const double vx = v_body.x();
    const double r1 = state.qdot(kIdxTractorYaw);

    // Dynamic feedforward using curvature + understeer gradient + steady-state body sideslip:
    // psi1_target = psi_path + alpha_d_ss - (b_r * kappa)  (accounting for rear-axle slip angle).
    const double ay_ref = vx * vx * ref.curvature_inv_m;
    const double ay_ref_ff = vx * vx * ref_ff.curvature_inv_m;
    const double beta_body_ss =
        std::clamp(drive_compliance_rad_per_mps2 * ay_ref -
                       params_.geometry.b_r() * ref.curvature_inv_m,
                   -0.15, 0.15);
    const double psi1_target = ref.yaw_tractor_rad + beta_body_ss;
    const double e_psi_dyn = angleDiff(psi1_target, state.q(kIdxTractorYaw));

    const double delta_ff =
        std::atan(L1 * ref_ff.curvature_inv_m) + understeer_grad * ay_ref_ff;
    const double k_psi = 0.85;
    const double k_lat = 1.80;
    const double v_soft = 4.0;
    const double k_yaw_damp = 0.10;
    const double delta_cmd =
        delta_ff + k_psi * e_psi_dyn -
        std::atan((k_lat * e_lat) / (std::max(0.0, vx) + v_soft)) -
        k_yaw_damp * (r1 - vx * ref.curvature_inv_m);

    // Longitudinal feedforward + speed PI controller (spatially synchronized with closest path point
    // so minor travel-time drift never induces artificial emergency braking spikes in curves).
    const double e_v = ref.speed_mps - vx;
    if (step > 0) {
      speed_err_integral =
          std::clamp(speed_err_integral + e_v * h, -3.0, 3.0);
    }
    const double a_lon_cmd =
        std::clamp(ref.accel_mps2 + 0.9 * e_v + 0.25 * speed_err_integral,
                   -3.0, 1.5);
    const double fx_cmd = total_mass * a_lon_cmd + nominal_rr_force;

    TruckControlCommand cmd;
    cmd.steering_command_rad = delta_cmd;
    cmd.longitudinal_force_command_n = fx_cmd;
    cmd.road_friction_mu_override = mu;

    const auto snap_res = plant_.evaluate(state, cmd);
    if (!snap_res.ok()) {
      return failImmediately(snap_res.status.code,
                             "Plant evaluation failed: " + snap_res.status.message);
    }
    const TruckDynamicsSnapshot& snap = *snap_res.value;

    // Independent swept collision check at 50 Hz (every 20 ms) with adaptive <= 0.10 m corner
    // subdivision inside checkSweptSegment: mathematically continuous while avoiding redundant
    // 400 Hz polygon allocations (WP3.2 real-time optimization).
    if (step == 0 || step % record_stride == 0 || step == num_steps) {
      const CollisionCheckResult col =
          (step == 0)
              ? init_col
              : collision_checker_.checkSweptSegment(
                    prev_q, state.q, scene, config.collision_sweep_step_m,
                    config.collision_safety_margin_m);
      prev_q = state.q;

      const double obs_clr = std::min(col.tractor_obstacle_clearance_m,
                                      col.trailer_obstacle_clearance_m);
      const double road_clr =
          std::min(col.tractor_road_clearance_m, col.trailer_road_clearance_m);
      rep.summary.min_obstacle_clearance_m =
          std::min(rep.summary.min_obstacle_clearance_m, obs_clr);
      rep.min_road_clearance_m = std::min(rep.min_road_clearance_m, road_clr);

      if (col.verdict == FeasibilityVerdict::kFail) {
        recordHardFail(col.error_code, col.detail, 10.0, ref.arc_length_m);
      } else if (col.out_of_known_map) {
        any_out_of_map = true;
      }
    }

    // Record peak dynamic metrics with exact timestamps and arc lengths.
    const double abs_ay = std::max(
        std::abs(snap.rigid_body.tractor_cg_accel_body_mps2.y()),
        std::abs(snap.rigid_body.trailer_cg_accel_body_mps2.y()));
    const double abs_yaw_rate = std::max(
        std::abs(state.qdot(kIdxTractorYaw)),
        std::abs(state.qdot(kIdxTrailerYaw)));

    updatePeak(&rep.peak_friction_utilization, snap.max_tire_friction_utilization,
               t, ref.arc_length_m);
    updatePeak(&rep.peak_articulation_rad,
               std::abs(snap.articulation_angle_wrapped_rad), t, ref.arc_length_m);
    updatePeak(&rep.peak_articulation_rate_radps,
               std::abs(snap.articulation_rate_radps), t, ref.arc_length_m);
    updatePeak(&rep.peak_lateral_accel_mps2, abs_ay, t, ref.arc_length_m);
    updatePeak(&rep.peak_yaw_rate_radps, abs_yaw_rate, t, ref.arc_length_m);
    updatePeak(&rep.peak_steering_angle_rad, std::abs(state.steering_actual_rad),
               t, ref.arc_length_m);
    updatePeak(&rep.peak_steering_rate_radps,
               std::abs(snap.steering_actuator.steer_rate_radps), t,
               ref.arc_length_m);
    updatePeak(&rep.peak_ltr, snap.max_abs_load_transfer_ratio, t,
               ref.arc_length_m);
    updatePeak(&rep.peak_lateral_tracking_error_m, std::abs(e_lat), t,
               ref.arc_length_m);
    updatePeak(&rep.peak_heading_tracking_error_rad, std::abs(e_psi), t,
               ref.arc_length_m);

    rep.summary.min_normal_load_n =
        std::min(rep.summary.min_normal_load_n, snap.min_axle_normal_load_n);
    rep.min_wheel_normal_load_n =
        std::min(rep.min_wheel_normal_load_n, snap.min_wheel_normal_load_n);
    rep.any_wheel_unloaded = rep.any_wheel_unloaded || snap.any_wheel_unloaded;
    rep.any_tire_saturated = rep.any_tire_saturated || snap.any_tire_saturated;

    // Hard dynamic constraint checks (never softened or silently bypassed!).
    if (snap.max_tire_friction_utilization >
            config.max_tire_friction_utilization ||
        snap.any_tire_saturated) {
      recordHardFail(
          ErrorCode::kTireForceLimit,
          "Tire combined friction utilization exceeded limit",
          snap.max_tire_friction_utilization /
              std::max(1e-3, config.max_tire_friction_utilization),
          ref.arc_length_m);
    }
    if (snap.any_wheel_unloaded ||
        snap.max_abs_load_transfer_ratio > config.max_abs_load_transfer_ratio) {
      recordHardFail(
          ErrorCode::kTireForceLimit,
          "Quasi-static normal load transfer ratio or wheel unloading limit exceeded",
          snap.max_abs_load_transfer_ratio /
              std::max(1e-3, config.max_abs_load_transfer_ratio),
          ref.arc_length_m);
    }
    if (std::abs(snap.articulation_angle_wrapped_rad) >
            config.max_abs_articulation_rad ||
        std::abs(snap.articulation_rate_radps) >
            config.max_abs_articulation_rate_radps) {
      recordHardFail(
          ErrorCode::kArticulationLimit,
          "Articulation angle or articulation rate exceeded hard limit",
          std::max(std::abs(snap.articulation_angle_wrapped_rad) /
                       config.max_abs_articulation_rad,
                   std::abs(snap.articulation_rate_radps) /
                       config.max_abs_articulation_rate_radps),
          ref.arc_length_m);
    }
    if (abs_ay > config.max_abs_lateral_accel_mps2 ||
        abs_yaw_rate > config.max_abs_yaw_rate_radps) {
      recordHardFail(
          ErrorCode::kIndependentValidationFailed,
          "Lateral acceleration or yaw rate exceeded dynamic bound",
          std::max(abs_ay / config.max_abs_lateral_accel_mps2,
                   abs_yaw_rate / config.max_abs_yaw_rate_radps),
          ref.arc_length_m);
    }
    if (std::abs(e_lat) > config.max_lateral_tracking_error_m ||
        std::abs(e_psi) > config.max_heading_tracking_error_rad) {
      recordHardFail(
          snap.steering_actuator.rate_saturated ||
                  snap.steering_actuator.angle_saturated
              ? ErrorCode::kSteeringLimit
              : ErrorCode::kIndependentValidationFailed,
          "Closed-loop controller tracking error exceeded bound",
          std::max(std::abs(e_lat) / config.max_lateral_tracking_error_m,
                   std::abs(e_psi) / config.max_heading_tracking_error_rad),
          ref.arc_length_m);
    }

    // Store decimated closed-loop trajectory point.
    if (step % record_stride == 0 || step == num_steps) {
      DynamicTrajectoryPoint pt;
      pt.time_from_start_sec = t;
      pt.x_tractor_cg_m = state.q(kIdxTractorX);
      pt.y_tractor_cg_m = state.q(kIdxTractorY);
      pt.yaw_tractor_rad = state.q(kIdxTractorYaw);
      const Eigen::Vector2d p2 = plant_.hitch().trailerCgPosition(state.q);
      pt.x_trailer_cg_m = p2.x();
      pt.y_trailer_cg_m = p2.y();
      pt.yaw_trailer_rad = state.q(kIdxTrailerYaw);
      pt.vx_tractor_mps = snap.tractor_body_vel_mps.x();
      pt.vy_tractor_mps = snap.tractor_body_vel_mps.y();
      pt.yaw_rate_tractor_radps = state.qdot(kIdxTractorYaw);
      pt.yaw_rate_trailer_radps = state.qdot(kIdxTrailerYaw);
      pt.ax_longitudinal_mps2 = snap.rigid_body.tractor_cg_accel_body_mps2.x();
      pt.ay_lateral_mps2 = snap.rigid_body.tractor_cg_accel_body_mps2.y();
      pt.steering_command_rad = snap.steering_actuator.clamped_command_rad;
      pt.steering_actual_rad = state.steering_actual_rad;
      pt.steering_rate_radps = snap.steering_actuator.steer_rate_radps;
      pt.articulation_angle_rad = snap.articulation_angle_wrapped_rad;
      pt.articulation_rate_radps = snap.articulation_rate_radps;
      rep.closed_loop_trajectory.push_back(pt);
    }

    if (step < num_steps) {
      const auto next_res =
          plant_.stepRK4WithInitialSnapshot(state, cmd, snap, h);
      if (!next_res.ok()) {
        return failImmediately(next_res.status.code,
                               "RK4 step failed: " + next_res.status.message);
      }
      state = *next_res.value;
    }
  }

  // Populate summary peak values.
  rep.summary.max_tire_friction_utilization = rep.peak_friction_utilization.value;
  rep.summary.max_abs_articulation_rad = rep.peak_articulation_rad.value;
  rep.summary.max_abs_articulation_rate_radps =
      rep.peak_articulation_rate_radps.value;
  rep.summary.max_abs_lateral_accel_mps2 = rep.peak_lateral_accel_mps2.value;
  rep.summary.max_abs_yaw_rate_radps = rep.peak_yaw_rate_radps.value;
  rep.summary.max_abs_steering_rate_radps = rep.peak_steering_rate_radps.value;
  rep.summary.max_load_transfer_ratio = rep.peak_ltr.value;

  // 3. Final three-valued verdict governance: FAIL > UNCERTAIN > PASS.
  if (has_hard_fail) {
    rep.summary.verdict = FeasibilityVerdict::kFail;
    rep.summary.failure_code = primary_fail_code;
  } else if (any_out_of_map) {
    rep.summary.verdict = FeasibilityVerdict::kUncertain;
    rep.summary.failure_code = ErrorCode::kIndependentValidationFailed;
    rep.summary.violated_constraints.push_back(
        "UNCERTAIN: closed-loop footprint exited known map bounds");
  } else if (uncertain_due_to_inputs) {
    rep.summary.verdict = FeasibilityVerdict::kUncertain;
    rep.summary.failure_code = ErrorCode::kIndependentValidationFailed;
  } else if (rep.provisional_parameters_used &&
             !config.allow_provisional_prototype_pass) {
    rep.summary.verdict = FeasibilityVerdict::kUncertain;
    rep.summary.failure_code = ErrorCode::kInvalidVehicleParameter;
    rep.summary.violated_constraints.push_back(
        "UNCERTAIN: vehicle parameters are provisional/unverified and cannot "
        "authorize real-vehicle PASS");
  } else {
    rep.summary.verdict = FeasibilityVerdict::kPass;
    rep.summary.failure_code = ErrorCode::kOk;
  }

  return rep;
}

}  // namespace truck_dynamic_minco
