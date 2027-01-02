"""Read-only CyberRT `.ad.record` + KPI-cache adapter for HR real truck datasets.

Verified signal conventions (audited directly on HR/truck_20261204 & HR/truck_20261214):
  1. `/hirain/localization/global_pose.position_enu` is standard ENU (+X East, +Y North)
     and already lever-arm compensated to the TRACTOR REAR AXLE CENTER (x_loc ~= 0.015 m),
     whereas `linear_velocity` is at the cab roof IMU/GNSS (~4.3 m ahead of rear axle).
     Therefore tractor CG pose & velocity MUST be obtained by translating `position_enu`
     forward by `rear_axle_to_cg_m` along heading `psi1` and differentiating smoothly.
  2. `global_pose.orientation` quaternion yaw `2*atan2(qz, qw)` == `deg2rad(heading)`
     (CCW from +X East, matching trajectory course to <5e-5 rad).
  3. `global_pose.angular_velocity.z` is in **deg/s** (convert with `deg2rad`);
     `uniform_chassis.yawrate` is in **rad/s**.
  4. `uniform_chassis.steer_whl_angle_deg / steer_ratio` is LEFT-POSITIVE front wheel angle.
  5. `trailer_hitch_fused` (from `truck_20261214_kpi_cache.npz`) is `+beta = psi1 - psi2`
     in **radians** (verified to 1.7-3.7 deg RMSE against 60s fifth-wheel kinematics).
     Raw `/hirain/perception/lidar_trailer_angle.TrailerAngle` is `-beta` in **degrees**
     and may contain +/-65 deg clamp outliers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.signal import savgol_filter

from identification.data_pipeline import TripRecord, wrap_angle_array

G_STD = 9.80665
DEFAULT_HR_TRUCK_ROOT = Path("/data/datasets/AD_Datasets/HR/truck")


@dataclass(frozen=True)
class HrTruckSignalConfig:
    rear_axle_to_cg_m: float = 2.2695
    steer_ratio: float = 24.5
    steer_wheel_zero_bias_deg: float = 0.0
    total_mass_kg: float = 16800.0
    rolling_resistance_coeff: float = 0.006
    aero_cd_area: float = 0.65 * 9.7
    air_density_kgpm3: float = 1.225
    steering_tau_s: float = 0.15
    max_steer_rad: float = 0.712
    road_mu_nominal: float = 0.75
    target_dt_s: float = 0.02


@dataclass(frozen=True)
class SteeringKinematicsCalibration:
    nominal_steer_ratio: float
    effective_steer_ratio: float
    steer_wheel_zero_bias_deg: float
    straight_median_bias_deg: float
    ackermann_r1_rmse_before_radps: float
    ackermann_r1_rmse_after_radps: float
    num_samples: int


def calibrate_steering_kinematics(
    trips: Sequence[TripRecord],
    *,
    wheelbase_m: float = 4.475,
    nominal_steer_ratio: float = 24.5,
) -> SteeringKinematicsCalibration:
    """Fit effective steering ratio and steering-wheel zero offset on training trips only.

    Uses low-to-medium speed Ackermann kinematics `delta_kin = atan(r1 * L / vx)` regressed
    against measured steering-wheel angle `theta_sw = delta_actual * nominal_steer_ratio`.
    """
    vx_all = np.concatenate([t.vx1_mps for t in trips])
    r1_all = np.concatenate([t.r1_radps for t in trips])
    delta_nom = np.concatenate([t.delta_actual_rad for t in trips])
    sw_deg = np.rad2deg(delta_nom) * nominal_steer_ratio

    mask = vx_all >= 2.0
    vx_m = vx_all[mask]
    r1_m = r1_all[mask]
    sw_rad_m = np.deg2rad(sw_deg[mask])
    d_kin = np.arctan(r1_m * wheelbase_m / vx_m)

    # d_kin = a * sw_rad + b  =>  effective_ratio = 1 / a, zero_bias_rad = -b / a
    A = np.column_stack([sw_rad_m, np.ones_like(sw_rad_m)])
    coef, _, _, _ = np.linalg.lstsq(A, d_kin, rcond=None)
    a, b = float(coef[0]), float(coef[1])
    eff_ratio = 1.0 / max(a, 1e-4)
    bias_deg = float(np.rad2deg(-b / max(a, 1e-4)))

    straight = (np.abs(r1_all) < 0.005) & (vx_all > 3.5)
    straight_bias = float(np.median(sw_deg[straight])) if np.any(straight) else bias_deg

    r1_pred_before = vx_m * np.tan(sw_rad_m / nominal_steer_ratio) / wheelbase_m
    r1_pred_after = vx_m * np.tan((sw_rad_m - math.radians(bias_deg)) / eff_ratio) / wheelbase_m
    rmse_before = float(np.sqrt(np.mean((r1_m - r1_pred_before) ** 2)))
    rmse_after = float(np.sqrt(np.mean((r1_m - r1_pred_after) ** 2)))

    return SteeringKinematicsCalibration(
        nominal_steer_ratio=float(nominal_steer_ratio),
        effective_steer_ratio=float(eff_ratio),
        steer_wheel_zero_bias_deg=float(bias_deg),
        straight_median_bias_deg=float(straight_bias),
        ackermann_r1_rmse_before_radps=rmse_before,
        ackermann_r1_rmse_after_radps=rmse_after,
        num_samples=int(vx_m.size),
    )


@dataclass(frozen=True)
class SteeringLagFitResult:
    record_id: str
    dead_time_s: float
    tau_s: float
    steer_wheel_rmse_deg: float
    front_wheel_rmse_deg: float
    num_samples: int


def transform_rear_axle_to_tractor_cg(
    x_rear: np.ndarray,
    y_rear: np.ndarray,
    psi1_unwrapped: np.ndarray,
    rear_axle_to_cg_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Translate tractor rear-axle ENU coordinates to tractor CG ENU coordinates."""
    x_cg = x_rear + rear_axle_to_cg_m * np.cos(psi1_unwrapped)
    y_cg = y_rear + rear_axle_to_cg_m * np.sin(psi1_unwrapped)
    return x_cg, y_cg


def _smooth_derivative(y: np.ndarray, dt: float, window_sec: float = 0.40) -> np.ndarray:
    n = y.size
    if n < 5:
        return np.gradient(y, dt)
    win = int(round(window_sec / dt))
    if win % 2 == 0:
        win += 1
    win = max(5, min(win, n if n % 2 == 1 else n - 1))
    return savgol_filter(y, window_length=win, polyorder=3, deriv=1, delta=dt)


def _smooth_signal(y: np.ndarray, dt: float, window_sec: float = 0.30) -> np.ndarray:
    n = y.size
    if n < 5:
        return y.copy()
    win = int(round(window_sec / dt))
    if win % 2 == 0:
        win += 1
    win = max(5, min(win, n if n % 2 == 1 else n - 1))
    return savgol_filter(y, window_length=win, polyorder=3)


def reconstruct_longitudinal_force_n(
    vx_mps: np.ndarray,
    dt: float,
    *,
    total_mass_kg: float,
    c_rr: float = 0.006,
    aero_cd_area: float = 6.305,
    air_density: float = 1.225,
) -> np.ndarray:
    """Reconstruct effective net longitudinal wheel force Fx(t) from smoothed longitudinal acceleration."""
    ax_mps2 = _smooth_derivative(vx_mps, dt, window_sec=0.50)
    f_inertial = total_mass_kg * ax_mps2
    f_roll = c_rr * total_mass_kg * G_STD * np.tanh(vx_mps / 0.3)
    f_aero = 0.5 * air_density * aero_cd_area * vx_mps * np.abs(vx_mps)
    return f_inertial + f_roll + f_aero


def synthesize_actuator_command_for_measured_steer(
    delta_actual_rad: np.ndarray,
    dt: float,
    *,
    tau_s: float,
    max_steer_rad: float,
) -> np.ndarray:
    """Invert 1st-order actuator (delta_cmd = delta + tau * ddelta/dt) for manual-driving replay.

    Allows open-loop C++ plant replay to track measured manual steering accurately while
    isolating tire & trailer lateral dynamics.
    """
    delta_smooth = _smooth_signal(delta_actual_rad, dt, window_sec=0.25)
    ddelta = _smooth_derivative(delta_smooth, dt, window_sec=0.35)
    cmd = delta_smooth + tau_s * ddelta
    return np.clip(cmd, -max_steer_rad, max_steer_rad)


def load_kpi_cache_slice(
    kpi_npz_path: Path | str, slice_id: str
) -> dict[str, np.ndarray]:
    """Load one slice from `truck_20261214_kpi_cache.npz`."""
    d = np.load(Path(kpi_npz_path), allow_pickle=True)
    sids = [str(s) for s in d["slice_ids"]]
    if slice_id not in sids:
        raise KeyError(f"slice_id {slice_id!r} not found in {kpi_npz_path}")
    idx = sids.index(slice_id)
    offs = d["slice_offsets"]
    a, b = int(offs[idx]), int(offs[idx + 1])
    out = {
        "timestamps": np.asarray(d["timestamps"][a:b], dtype=np.float64),
        "ego": np.asarray(d["ego"][a:b], dtype=np.float64),
        "trailer_hitch_fused": np.asarray(d["trailer_hitch_fused"][a:b], dtype=np.float64),
        "trailer_flag": np.asarray(d["trailer_flag"][a:b], dtype=np.int32),
        "trailer_angle_raw": np.asarray(d["trailer_angle_raw"][a:b], dtype=np.float64),
        "road_bounds": np.asarray(d["road_bounds"][a:b], dtype=np.float64),
        "obstacles": np.asarray(d["obstacles"][a:b], dtype=np.float64),
        "route_centerlines": np.asarray(d["route_centerlines"][a:b], dtype=np.float64),
    }
    return out


def extract_steering_actuator_fit_from_record(
    record_path: Path | str,
    *,
    steer_ratio: float = 24.5,
    dt_s: float = 0.02,
    dead_time_grid_s: Sequence[float] | None = None,
    tau_grid_s: Sequence[float] | None = None,
    fixed_dead_time_s: float | None = None,
    fixed_tau_s: float | None = None,
) -> SteeringLagFitResult:
    """Fit or evaluate 1st-order + pure-delay steering actuator model on AD-mode `.ad.record`."""
    from cyber_record.record import Record

    rec = Record(str(record_path))
    ch_t, ch_st = [], []
    ct_t, ct_st = [], []
    for topic, msg, t_ns in rec.read_messages(
        topics=["/rina/AD/uniform_chassis", "/rina/control_debug", "/hirain/control_debug"]
    ):
        t = t_ns * 1e-9
        if topic == "/rina/AD/uniform_chassis":
            ch_t.append(t)
            ch_st.append(float(getattr(msg, "steer_whl_angle_deg", 0.0)))
        else:
            ct_t.append(t)
            ct_st.append(float(getattr(msg, "steering_target", 0.0)))

    if len(ch_t) < 20 or len(ct_t) < 20:
        raise ValueError(f"Insufficient chassis/control samples in {record_path}")

    ch_t_a = np.asarray(ch_t, dtype=np.float64)
    ch_st_a = np.asarray(ch_st, dtype=np.float64)
    ct_t_a = np.asarray(ct_t, dtype=np.float64)
    ct_st_a = np.asarray(ct_st, dtype=np.float64)

    t0 = max(float(ch_t_a[0]), float(ct_t_a[0]))
    t1 = min(float(ch_t_a[-1]), float(ct_t_a[-1]))
    t_grid = np.arange(t0, t1, dt_s, dtype=np.float64)
    act = np.interp(t_grid, ch_t_a, ch_st_a)
    cmd = np.interp(t_grid, ct_t_a, ct_st_a)

    def eval_pair(dead_s: float, tau_s: float) -> float:
        lag_steps = max(0, int(round(dead_s / dt_s)))
        sim = np.empty_like(act)
        sim[0] = act[0]
        alpha = dt_s / max(tau_s, 1e-4)
        for i in range(act.size - 1):
            c = cmd[max(0, i - lag_steps)]
            sim[i + 1] = sim[i] + alpha * (c - sim[i])
        return float(np.sqrt(np.mean((sim - act) ** 2)))

    if fixed_dead_time_s is not None and fixed_tau_s is not None:
        best_rmse = eval_pair(fixed_dead_time_s, fixed_tau_s)
        best_dead = fixed_dead_time_s
        best_tau = fixed_tau_s
    else:
        d_grid = dead_time_grid_s or [0.02 * k for k in range(0, 13)]
        t_grid_s = tau_grid_s or [0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30]
        best_rmse = 1e9
        best_dead = 0.0
        best_tau = 0.15
        for d_s in d_grid:
            for tau_s in t_grid_s:
                e = eval_pair(d_s, tau_s)
                if e < best_rmse:
                    best_rmse = e
                    best_dead = d_s
                    best_tau = tau_s

    return SteeringLagFitResult(
        record_id=Path(record_path).name,
        dead_time_s=float(best_dead),
        tau_s=float(best_tau),
        steer_wheel_rmse_deg=float(best_rmse),
        front_wheel_rmse_deg=float(best_rmse / steer_ratio),
        num_samples=int(t_grid.size),
    )


def extract_hr_truck_moving_trips(
    record_path: Path | str,
    *,
    slice_id: str,
    kpi_npz_path: Path | str | None = None,
    cfg: HrTruckSignalConfig = HrTruckSignalConfig(),
    min_speed_mps: float = 1.5,
    window_duration_s: float = 15.0,
    min_window_s: float = 10.0,
    max_windows_per_record: int = 2,
    use_control_steer_cmd: bool = False,
) -> list[TripRecord]:
    """Extract clean, synchronized moving TripRecords from one HR truck `.ad.record`."""
    from cyber_record.record import Record

    rec = Record(str(record_path))
    gp_t, gp_x, gp_y, gp_yaw, gp_wz = [], [], [], [], []
    ch_t, ch_st, ch_v = [], [], []
    lt_t, lt_ang, lt_flg = [], [], []
    ct_t, ct_st = [], []

    for topic, msg, t_ns in rec.read_messages(
        topics=[
            "/hirain/localization/global_pose",
            "/rina/AD/uniform_chassis",
            "/hirain/perception/lidar_trailer_angle",
            "/rina/control_debug",
            "/hirain/control_debug",
        ]
    ):
        if topic == "/hirain/localization/global_pose":
            gp_t.append(float(msg.header.timestamp_sec))
            gp_x.append(float(msg.position_enu.x))
            gp_y.append(float(msg.position_enu.y))
            gp_yaw.append(2.0 * math.atan2(float(msg.orientation.qz), float(msg.orientation.qw)))
            gp_wz.append(math.radians(float(msg.angular_velocity.z)))
        elif topic == "/rina/AD/uniform_chassis":
            ch_t.append(t_ns * 1e-9)
            ch_st.append(float(getattr(msg, "steer_whl_angle_deg", 0.0)))
            ch_v.append(float(getattr(msg, "veh_spd_kph", 0.0)) / 3.6)
        elif topic == "/hirain/perception/lidar_trailer_angle":
            lt_t.append(t_ns * 1e-9)
            lt_ang.append(float(getattr(msg, "TrailerAngle", 0.0)))
            lt_flg.append(int(getattr(msg, "TrailerFlag", 0)))
        elif topic in ("/rina/control_debug", "/hirain/control_debug"):
            ct_t.append(t_ns * 1e-9)
            ct_st.append(float(getattr(msg, "steering_target", 0.0)))

    if len(gp_t) < 200 or len(ch_t) < 200:
        return []

    gp_t_a = np.asarray(gp_t, dtype=np.float64)
    # Sort and deduplicate monotonic timestamps
    order = np.argsort(gp_t_a)
    gp_t_a = gp_t_a[order]
    uniq = np.concatenate([[True], np.diff(gp_t_a) > 1e-5])
    gp_t_a = gp_t_a[uniq]
    gp_x_a = np.asarray(gp_x, dtype=np.float64)[order][uniq]
    gp_y_a = np.asarray(gp_y, dtype=np.float64)[order][uniq]
    gp_yaw_a = np.unwrap(np.asarray(gp_yaw, dtype=np.float64)[order][uniq])
    gp_wz_a = np.asarray(gp_wz, dtype=np.float64)[order][uniq]

    ch_t_a = np.asarray(ch_t, dtype=np.float64)
    ch_st_a = np.asarray(ch_st, dtype=np.float64)

    # Determine overlapping time span and uniform synchronized grid
    t_start = max(float(gp_t_a[0]), float(ch_t_a[0]))
    t_end = min(float(gp_t_a[-1]), float(ch_t_a[-1]))

    # Trailer articulation angle beta(t) = psi1 - psi2
    if kpi_npz_path is not None and Path(kpi_npz_path).exists():
        kslice = load_kpi_cache_slice(kpi_npz_path, slice_id)
        k_t = kslice["timestamps"]
        k_beta = kslice["trailer_hitch_fused"]
        t_start = max(t_start, float(k_t[0]))
        t_end = min(t_end, float(k_t[-1]))
        beta_src_t, beta_src_v = k_t, k_beta
    else:
        lt_t_a = np.asarray(lt_t, dtype=np.float64)
        lt_ang_a = np.asarray(lt_ang, dtype=np.float64)
        lt_flg_a = np.asarray(lt_flg, dtype=np.int32)
        good = (lt_flg_a > 0) & (np.abs(lt_ang_a) < 58.0)
        if np.sum(good) < 20:
            return []
        beta_src_t = lt_t_a[good]
        # Raw lidar TrailerAngle is -beta in degrees
        beta_src_v = -np.deg2rad(lt_ang_a[good])
        t_start = max(t_start, float(beta_src_t[0]))
        t_end = min(t_end, float(beta_src_t[-1]))

    if t_end - t_start < min_window_s:
        return []

    dt = cfg.target_dt_s
    t_grid = np.arange(t_start, t_end, dt, dtype=np.float64)
    x_rear = np.interp(t_grid, gp_t_a, gp_x_a)
    y_rear = np.interp(t_grid, gp_t_a, gp_y_a)
    psi1 = np.interp(t_grid, gp_t_a, gp_yaw_a)
    r1_imu = np.interp(t_grid, gp_t_a, gp_wz_a)
    beta_raw = np.interp(t_grid, beta_src_t, beta_src_v)
    beta = _smooth_signal(beta_raw, dt, window_sec=0.45)

    # Transform rear-axle ENU pose to tractor CG pose
    x1, y1 = transform_rear_axle_to_tractor_cg(x_rear, y_rear, psi1, cfg.rear_axle_to_cg_m)
    x1_dot = _smooth_derivative(x1, dt, window_sec=0.35)
    y1_dot = _smooth_derivative(y1, dt, window_sec=0.35)
    c1, s1 = np.cos(psi1), np.sin(psi1)
    vx1 = c1 * x1_dot + s1 * y1_dot
    vy1 = -s1 * x1_dot + c1 * y1_dot

    # Use smoothed heading derivative / IMU fusion for clean r1, and psi2 = psi1 - beta
    r1 = _smooth_signal(r1_imu, dt, window_sec=0.25)
    psi2 = psi1 - beta
    r2 = _smooth_derivative(psi2, dt, window_sec=0.50)

    delta_actual = np.deg2rad(
        (np.interp(t_grid, ch_t_a, ch_st_a) - cfg.steer_wheel_zero_bias_deg) / cfg.steer_ratio
    )
    if use_control_steer_cmd and len(ct_t) > 20:
        delta_cmd = np.deg2rad(
            (np.interp(t_grid, np.asarray(ct_t), np.asarray(ct_st)) - cfg.steer_wheel_zero_bias_deg)
            / cfg.steer_ratio
        )
    else:
        delta_cmd = synthesize_actuator_command_for_measured_steer(
            delta_actual, dt, tau_s=cfg.steering_tau_s, max_steer_rad=cfg.max_steer_rad
        )

    fx_cmd = reconstruct_longitudinal_force_n(
        vx1,
        dt,
        total_mass_kg=cfg.total_mass_kg,
        c_rr=cfg.rolling_resistance_coeff,
        aero_cd_area=cfg.aero_cd_area,
        air_density=cfg.air_density_kgpm3,
    )
    mu_arr = np.full_like(t_grid, cfg.road_mu_nominal)

    # Find contiguous moving intervals where vx1 >= min_speed_mps
    moving = vx1 >= min_speed_mps
    runs: list[tuple[int, int]] = []
    in_run = False
    start_idx = 0
    for i, m in enumerate(moving):
        if m and not in_run:
            in_run = True
            start_idx = i
        elif not m and in_run:
            in_run = False
            runs.append((start_idx, i))
    if in_run:
        runs.append((start_idx, moving.size))

    # Carve non-overlapping windows of length `window_duration_s` prioritizing turning excitation
    win_steps = int(round(window_duration_s / dt))
    min_steps = int(round(min_window_s / dt))
    candidates: list[tuple[float, int, int]] = []
    for a, b in runs:
        # Trim 0.5 s edges to avoid filter boundary artifacts
        a_trim = a + int(round(0.5 / dt))
        b_trim = b - int(round(0.5 / dt))
        if b_trim - a_trim < min_steps:
            continue
        cursor = a_trim
        while cursor + min_steps <= b_trim:
            end_i = min(b_trim, cursor + win_steps)
            if end_i - cursor < min_steps:
                break
            # Score by turning excitation (integrated |r1| + |beta|)
            exc_score = float(np.mean(np.abs(r1[cursor:end_i])) + 0.5 * np.mean(np.abs(beta[cursor:end_i])))
            candidates.append((exc_score, cursor, end_i))
            cursor = end_i

    candidates.sort(key=lambda item: -item[0])
    selected = sorted(candidates[:max_windows_per_record], key=lambda item: item[1])

    trips: list[TripRecord] = []
    for w_idx, (_, a, b) in enumerate(selected):
        t_rel = t_grid[a:b] - t_grid[a]
        # Classify maneuver by max |beta| / |r1|
        max_r1 = float(np.max(np.abs(r1[a:b])))
        maneuver = "real_turn" if max_r1 > 0.05 else "real_cruise"
        trips.append(
            TripRecord(
                trip_id=f"hr_{slice_id}_w{w_idx}",
                maneuver_type=maneuver,
                payload_condition="empty_trailer_unloaded",
                road_surface="real_yard_asphalt_nominal",
                calibration_version="robotruck-hr-empty-v1",
                time_sec=t_rel,
                x1_m=x1[a:b].copy(),
                y1_m=y1[a:b].copy(),
                psi1_rad=psi1[a:b].copy(),
                psi2_rad=psi2[a:b].copy(),
                vx1_mps=vx1[a:b].copy(),
                vy1_mps=vy1[a:b].copy(),
                r1_radps=r1[a:b].copy(),
                r2_radps=r2[a:b].copy(),
                delta_actual_rad=delta_actual[a:b].copy(),
                delta_cmd_rad=delta_cmd[a:b].copy(),
                fx_cmd_n=fx_cmd[a:b].copy(),
                mu=mu_arr[a:b].copy(),
                trailer_yaw_valid=np.ones(b - a, dtype=bool),
            )
        )
    return trips
