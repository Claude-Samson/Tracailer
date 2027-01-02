"""Wave 9: End-to-end real HR truck (robotruck + empty 13m trailer) identification, G0 replay, and P1/P2 validation."""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import least_squares

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from dynamic_minco.independent_verifier import verify_p2_solution_in_cpp  # noqa: E402
from dynamic_minco.joint_dynamic_minco_solver import JointDynamicMincoSolver  # noqa: E402
from dynamic_minco.run_p2_benchmark import (  # noqa: E402
    _compute_p1_position_jerk_energy,
    build_problem_from_stage_a,
)
from dynamic_minco.truck_dynamics_casadi import TruckCasadiParams  # noqa: E402
from identification.c_bridge import CModelBridge, ParameterOverrides  # noqa: E402
from identification.data_pipeline import TripRecord, wrap_angle_array  # noqa: E402
from identification.hr_truck_adapter import (  # noqa: E402
    DEFAULT_HR_TRUCK_ROOT,
    HrTruckSignalConfig,
    calibrate_steering_kinematics,
    extract_hr_truck_moving_trips,
    extract_steering_actuator_fit_from_record,
)
from identification.parameter_estimator import (  # noqa: E402
    IdentificationResult,
    ParameterEstimate,
    _covariance_from_jacobian,
)
from identification.replay_evaluator import evaluate_validation_trips  # noqa: E402

TRAIN_SLICES_20261214 = (
    "20261214113000",
    "20261214112600",
    "20261214112500",
    "20261214112800",
)
VAL_SLICES_20261214 = (
    "20261214114100",
    "20261214113500",
    "20261214112700",
    "20261214113900",
)


def _load_trips_for_slices(
    hr_root: Path, slices: tuple[str, ...], cfg: HrTruckSignalConfig
) -> list[TripRecord]:
    kpi_path = hr_root / "kpi" / "truck_20261214_kpi_cache.npz"
    trips: list[TripRecord] = []
    for sid in slices:
        rec_path = hr_root / "raw" / "truck_20261214" / sid / "ad.record"
        if not rec_path.exists():
            raise FileNotFoundError(f"Missing real truck record: {rec_path}")
        extracted = extract_hr_truck_moving_trips(
            rec_path,
            slice_id=sid,
            kpi_npz_path=kpi_path,
            cfg=cfg,
            min_speed_mps=1.8,
            window_duration_s=15.0,
            min_window_s=10.0,
            max_windows_per_record=2,
            use_control_steer_cmd=False,
        )
        trips.extend(extracted)
    return trips


def _identify_physically_bounded_tires(
    bridge: CModelBridge,
    base_yaml_path: Path,
    trips: list[TripRecord],
    *,
    steering_time_constant_s: float,
) -> IdentificationResult:
    """Physically bounded, weakly prior-regularized tire stiffness ID for low/medium-speed ODD.

    At yard speeds (2-10 m/s), yaw inertias I1z/I2z are weakly observable, while normalized
    commercial truck tire cornering stiffness C_alpha / Fz0 lies physically in [4.0, 12.0] rad^-1.
    Regularizing gently around physical priors prevents low-speed overfitting to box bounds.
    """
    with base_yaml_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    names = (
        "tractor_front_c_alpha",
        "tractor_drive_c_alpha",
        "trailer_axle_c_alpha",
    )
    fz0 = np.array(
        [
            float(cfg["geometry"]["tractor_front_axle"]["static_normal_load_n"]),
            float(cfg["geometry"]["tractor_drive_axle_group"]["static_normal_load_n"]),
            float(cfg["geometry"]["trailer_axle_group"]["static_normal_load_n"]),
        ],
        dtype=np.float64,
    )
    scale = np.array(
        [
            float(cfg["tires"]["tractor_front"]["cornering_stiffness_n_per_rad"]),
            float(cfg["tires"]["tractor_drive_group"]["cornering_stiffness_n_per_rad"]),
            float(cfg["tires"]["trailer_axle_group"]["cornering_stiffness_n_per_rad"]),
        ],
        dtype=np.float64,
    )
    # Physical truck radial tire bounds: C_alpha / Fz0 in [4.0, 12.0] rad^-1
    lb = (4.0 * fz0) / scale
    ub = (12.0 * fz0) / scale
    prior_weight = 15.0  # Gentle dimensionless prior penalty (~0.3% of measurement stack)

    def residual_fn(u: np.ndarray) -> np.ndarray:
        p = u * scale
        ov = ParameterOverrides(
            tractor_front_c_alpha=float(p[0]),
            tractor_drive_c_alpha=float(p[1]),
            trailer_axle_c_alpha=float(p[2]),
            steering_time_constant_s=float(steering_time_constant_s),
        )
        chunks: list[np.ndarray] = []
        for tr in trips:
            q0, qdot0 = tr.initial_world_q_qdot()
            sim = bridge.simulate_trip(
                base_yaml_path,
                q0=q0,
                qdot0=qdot0,
                delta0_rad=float(tr.delta_actual_rad[0]),
                fx0_n=float(tr.fx_cmd_n[0]),
                time_sec=tr.time_sec,
                delta_cmd_rad=tr.delta_cmd_rad,
                fx_cmd_n=tr.fx_cmd_n,
                road_mu=tr.mu,
                tire_mode="fiala",
                overrides=ov,
            )
            chunks.append((sim["r1_radps"] - tr.r1_radps) / 0.015)
            chunks.append((sim["r2_radps"] - tr.r2_radps) / 0.025)
            chunks.append(wrap_angle_array(sim["beta_rad"] - tr.beta_rad) / 0.035)
            chunks.append((sim["vy1_mps"] - tr.vy1_mps) / 0.15)
        chunks.append(prior_weight * (u - 1.0))
        return np.concatenate(chunks)

    sol = least_squares(
        residual_fn,
        x0=np.ones(len(names), dtype=np.float64),
        bounds=(lb, ub),
        method="trf",
        diff_step=1e-4,
        ftol=1e-8,
        xtol=1e-8,
        gtol=1e-8,
        max_nfev=80,
    )
    jac_phys = sol.jac / scale[None, :]
    _, std_phys, corr = _covariance_from_jacobian(jac_phys, sol.fun)
    vals_phys = sol.x * scale

    estimates: dict[str, ParameterEstimate] = {}
    for idx, name in enumerate(names):
        v = float(vals_phys[idx])
        se = float(std_phys[idx])
        estimates[name] = ParameterEstimate(
            name=name,
            value=v,
            std_error=se,
            ci95_low=v - 1.96 * se,
            ci95_high=v + 1.96 * se,
            unit="N/rad",
        )
    return IdentificationResult(
        estimates=estimates,
        correlation_matrix=corr,
        parameter_names=names,
        cost=float(sol.cost),
        nfev=int(sol.nfev),
        success=bool(sol.success),
        message=str(sol.message),
    )


def _replay_position_rmse(
    bridge: CModelBridge,
    yaml_path: Path,
    trips: list[TripRecord],
    overrides: ParameterOverrides | None = None,
) -> list[dict[str, float | str]]:
    rows = []
    for tr in trips:
        q0, qdot0 = tr.initial_world_q_qdot()
        sim = bridge.simulate_trip(
            yaml_path,
            q0=q0,
            qdot0=qdot0,
            delta0_rad=float(tr.delta_actual_rad[0]),
            fx0_n=float(tr.fx_cmd_n[0]),
            time_sec=tr.time_sec,
            delta_cmd_rad=tr.delta_cmd_rad,
            fx_cmd_n=tr.fx_cmd_n,
            road_mu=tr.mu,
            tire_mode="fiala",
            overrides=overrides,
        )
        pos_err = np.hypot(sim["x1_m"] - tr.x1_m, sim["y1_m"] - tr.y1_m)
        psi1_err = wrap_angle_array(sim["psi1_rad"] - tr.psi1_rad)
        beta_err = wrap_angle_array(sim["beta_rad"] - tr.beta_rad)
        rows.append({
            "trip_id": tr.trip_id,
            "duration_s": float(tr.time_sec[-1] - tr.time_sec[0]),
            "v_mean_mps": float(np.mean(tr.vx1_mps)),
            "v_max_mps": float(np.max(tr.vx1_mps)),
            "max_beta_deg": float(np.rad2deg(np.max(np.abs(tr.beta_rad)))),
            "vx_rmse": float(np.sqrt(np.mean((sim["vx1_mps"] - tr.vx1_mps) ** 2))),
            "r1_rmse": float(np.sqrt(np.mean((sim["r1_radps"] - tr.r1_radps) ** 2))),
            "r2_rmse": float(np.sqrt(np.mean((sim["r2_radps"] - tr.r2_radps) ** 2))),
            "beta_rmse_deg": float(np.rad2deg(np.sqrt(np.mean(beta_err ** 2)))),
            "psi1_rmse_deg": float(np.rad2deg(np.sqrt(np.mean(psi1_err ** 2)))),
            "pos_rmse_m": float(np.sqrt(np.mean(pos_err ** 2))),
            "pos_final_m": float(pos_err[-1]),
        })
    return rows


def _write_identified_yaml(
    base_yaml: Path,
    out_yaml: Path,
    tire_id: IdentificationResult,
    *,
    steer_tau_s: float,
    steer_dead_s: float,
    effective_steer_ratio: float,
    steer_zero_bias_deg: float,
) -> None:
    with base_yaml.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out = copy.deepcopy(cfg)
    out["parameter_set_id"] = "robotruck-hr-empty-trailer-identified-v1-20261214"
    out["tires"]["tractor_front"]["cornering_stiffness_n_per_rad"] = round(
        float(tire_id.estimates["tractor_front_c_alpha"].value), 1
    )
    out["tires"]["tractor_drive_group"]["cornering_stiffness_n_per_rad"] = round(
        float(tire_id.estimates["tractor_drive_c_alpha"].value), 1
    )
    out["tires"]["trailer_axle_group"]["cornering_stiffness_n_per_rad"] = round(
        float(tire_id.estimates["trailer_axle_c_alpha"].value), 1
    )
    out["actuators"]["steering"]["time_constant_s"] = round(float(steer_tau_s), 4)
    out["actuators"]["steering"]["steering_ratio"] = round(float(effective_steer_ratio), 3)
    out["provenance"]["calibration_version"] = "robotruck-hr-empty-v1-identified-provisional"
    out["provenance"]["uncertainty"] = (
        f"Identified on HR/truck_20261204 (steering tau={steer_tau_s:.3f}s, "
        f"dead_time={steer_dead_s:.2f}s) and HR/truck_20261214 empty-trailer train slices "
        f"(effective_steer_ratio={effective_steer_ratio:.2f}, steer_zero_bias={steer_zero_bias_deg:.2f}deg, "
        f"ODD <= 37 km/h); empty trailer tare mass (7500 kg) & yaw inertias unweighed -> remains provisional"
    )
    # Strict governance: remains provisional until axle scale weighing & full ODD validation!
    out["provenance"]["status"] = "provisional"
    out["provenance"]["allow_for_hard_constraints"] = False
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    with out_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(out, f, sort_keys=False, allow_unicode=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run real HR truck identification & P1/P2 benchmark.")
    parser.add_argument("--hr-root", type=Path, default=DEFAULT_HR_TRUCK_ROOT)
    parser.add_argument(
        "--base-yaml",
        type=Path,
        default=REPO_ROOT / "config" / "robotruck_hr_empty_trailer.yaml",
    )
    parser.add_argument(
        "--out-yaml",
        type=Path,
        default=REPO_ROOT / "config" / "robotruck_hr_empty_trailer_identified.yaml",
    )
    parser.add_argument(
        "--out-report",
        type=Path,
        default=REPO_ROOT / "docs" / "WP_REAL_TRUCK_HR_VALIDATION_REPORT.md",
    )
    args = parser.parse_args()

    bridge = CModelBridge()
    ok, _, err = bridge.validate_parameter_file(args.base_yaml)
    if not ok:
        raise RuntimeError(f"Base robotruck YAML invalid: {err}")

    # --- Part A: Stage 1a Real Steering Actuator Fit (truck_20261204 AD mode) ---
    ad_train_rec = args.hr_root / "raw" / "truck_20261204" / "issue_20261204110700.ad.record"
    ad_val_rec = args.hr_root / "raw" / "truck_20261204" / "issue_20261204143700.ad.record"
    steer_train = extract_steering_actuator_fit_from_record(ad_train_rec)
    steer_val = extract_steering_actuator_fit_from_record(
        ad_val_rec,
        fixed_dead_time_s=steer_train.dead_time_s,
        fixed_tau_s=steer_train.tau_s,
    )

    # --- Part B1: Stage 1b Steering Kinematics Calibration (TRAIN slices only!) ---
    nom_cfg = HrTruckSignalConfig(steering_tau_s=steer_train.tau_s, steer_ratio=24.5, steer_wheel_zero_bias_deg=0.0)
    train_trips_nom = _load_trips_for_slices(args.hr_root, TRAIN_SLICES_20261214, nom_cfg)
    val_trips_nom = _load_trips_for_slices(args.hr_root, VAL_SLICES_20261214, nom_cfg)

    val_nom_summary = evaluate_validation_trips(
        bridge, args.base_yaml, val_trips_nom, tire_mode="fiala"
    )
    steer_kin = calibrate_steering_kinematics(
        train_trips_nom, wheelbase_m=4.475, nominal_steer_ratio=24.5
    )

    # Re-extract train & unseen val trips using TRAIN-calibrated steering ratio & zero bias
    cal_cfg = HrTruckSignalConfig(
        steering_tau_s=steer_train.tau_s,
        steer_ratio=steer_kin.effective_steer_ratio,
        steer_wheel_zero_bias_deg=steer_kin.steer_wheel_zero_bias_deg,
    )
    train_trips = _load_trips_for_slices(args.hr_root, TRAIN_SLICES_20261214, cal_cfg)
    val_trips = _load_trips_for_slices(args.hr_root, VAL_SLICES_20261214, cal_cfg)
    val_cal_before = evaluate_validation_trips(
        bridge, args.base_yaml, val_trips, tire_mode="fiala"
    )

    # --- Part B2: Stage 2 Physically Bounded Tire Cornering Stiffness ID (TRAIN slices only) ---
    tire_id = _identify_physically_bounded_tires(
        bridge, args.base_yaml, train_trips, steering_time_constant_s=steer_train.tau_s
    )
    _write_identified_yaml(
        args.base_yaml,
        args.out_yaml,
        tire_id,
        steer_tau_s=steer_train.tau_s,
        steer_dead_s=steer_train.dead_time_s,
        effective_steer_ratio=steer_kin.effective_steer_ratio,
        steer_zero_bias_deg=steer_kin.steer_wheel_zero_bias_deg,
    )

    val_after_summary = evaluate_validation_trips(
        bridge, args.out_yaml, val_trips, tire_mode="fiala"
    )
    val_after_rows = _replay_position_rmse(bridge, args.out_yaml, val_trips)
    train_after_rows = _replay_position_rmse(bridge, args.out_yaml, train_trips)

    # --- Part C: Real Robotruck ODD (<= 37 km/h) P1 Stage A vs P2 Joint Dynamic MINCO ---
    ca_params = TruckCasadiParams.from_yaml(args.out_yaml)
    solver = JointDynamicMincoSolver(ca_params, tire_mode="fiala")

    real_scenarios = [
        (
            "R1_yard_lane_shift_25kph",
            "实车场站 25 km/h 变道转弯 (+3.5 m)",
            [(0.0, 0.0), (28.0, 1.75), (56.0, 3.5)],
            25.0 / 3.6,
            25.0 / 3.6,
            0.75,
            -2.6,
            6.1,
            (),
        ),
        (
            "R2_yard_s_bend_32kph",
            "实车场站 32 km/h 连续 S 弯",
            [(0.0, 0.0), (36.0, 2.5), (74.0, -2.5), (110.0, 0.0)],
            32.0 / 3.6,
            32.0 / 3.6,
            0.75,
            -5.6,
            5.6,
            (),
        ),
        (
            "R3_yard_obstacle_bypass_28kph",
            "实车场站 28 km/h 障碍物绕行",
            [(0.0, 0.0), (40.0, 3.6), (80.0, 3.6)],
            28.0 / 3.6,
            28.0 / 3.6,
            0.75,
            -2.6,
            6.8,
            ((32.0, -0.4, 0.9),),
        ),
    ]

    p1_p2_lines = [
        "| 场景（实车 `robotruck` 7.5 m + 13.0 m 空挂） | 方法 | 独立 C++ 裁决 | 求解耗时 (s) | 最大摩擦利用率 | 最大 \\|LTR\\| | 最大转向速率 (rad/s) | 位置 Jerk 能量 | 障碍/路界最小余量 (m) | C++ 开环位置一致性 (m) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sc_id, sc_name, wps, v0, vlim, mu, ymin, ymax, obs in real_scenarios:
        p1, prob, road = build_problem_from_stage_a(
            bridge,
            args.out_yaml,
            waypoints_xy=wps,
            start_speed_mps=v0,
            road_speed_limit_mps=vlim,
            road_mu=mu,
            road_y_min_m=ymin,
            road_y_max_m=ymax,
            circles_xyr=obs,
            num_segments=10,
        )
        p1_jerk = _compute_p1_position_jerk_energy(p1["trajectory"])
        p1_clr = min(p1["min_obstacle_clearance_m"], p1["min_road_clearance_m"])
        p1_p2_lines.append(
            f"| `{sc_id}` ({sc_name}) | P1 Stage A | {p1['verdict']} (proto) | — | "
            f"{p1['max_tire_friction_utilization']:.3f} | {p1['max_load_transfer_ratio']:.3f} | "
            f"{p1['max_abs_steering_rate_radps']:.3f} | {p1_jerk:.2f} | {p1_clr:.3f} | — |"
        )
        p2 = solver.solve(prob)
        ver = verify_p2_solution_in_cpp(
            bridge, args.out_yaml, prob, p2, road_xy_lr=road, allow_provisional_prototype_pass=True
        )
        p2_clr = min(
            ver.tractor_obstacle_clearance_m,
            ver.trailer_obstacle_clearance_m,
            ver.tractor_road_clearance_m,
            ver.trailer_road_clearance_m,
        )
        p1_p2_lines.append(
            f"| `{sc_id}` ({sc_name}) | **P2 Joint MINCO** | **{ver.verdict}** (proto) | "
            f"{p2.solve_time_sec:.2f} ({p2.iterations} it) | "
            f"{ver.max_cpp_friction_util:.3f} | {ver.max_cpp_abs_ltr:.3f} | "
            f"{ver.max_cpp_abs_steer_rate_radps:.3f} | **{p2.position_jerk_energy:.2f}** | "
            f"{p2_clr:.3f} | {ver.max_pos_discrepancy_m:.4f} |"
        )

    # --- Emit Comprehensive Chinese Report ---
    lines = [
        "# 实车卡车数据（HR `robotruck` 空挂车）接入、辨识与 P1/P2 验证报告",
        "",
        "## 0. 数据来源与严格治理声明（ADR-006）",
        "",
        "- **实车几何与牵引车质量**：直接来自生产配置 `truck_e2e/conf/mlp/common/vehicle_param.yaml`（轴距 `4.475 m`、牵引车 `7.500 m × 3.056 m`、鞍座在后轴前方 `0.326 m`、挂车 `13.000 m × 2.550 m`、挂车轴距 `8.095 m`、标称转向比 `24.5`、牵引车整备质量 `9300 kg`）。",
        "- **路采工况与实车数据**：`HR/truck/raw/truck_20261204`（自动驾驶模式，用于转向执行器辨识）与 `HR/truck/raw/truck_20261214`（带空挂实车路采，车速范围 `0–10.3 m/s` ≈ `0–37 km/h`，用于转向运动学标定、4-DOF 动力学辨识与独立集开环回放）。",
        "- **关键实测信号校正**：",
        "  1. 实测验证 `global_pose.position_enu` 位于牵引车**后轴中心**（杆臂 `~0.015 m`），而 `linear_velocity` 位于驾驶室顶 IMU/GNSS（后轴前方 `~4.3 m`）；适配器已严格完成 `rear_axle → CG1 (+2.2695 m)` 变换。",
        "  2. `global_pose.angular_velocity.z` 为 `deg/s`（已转 `rad/s`）；`trailer_hitch_fused` 为 `+beta = psi1 - psi2`（rad）。",
        "  3. 实车阿克曼标定暴露出标称 `steer_ratio=24.5` 存在实际等效转向比与方向盘零偏（见 §1.2），先修正转向运动学偏差再做物理有界侧偏刚度辨识，避免了低速过拟合将轮胎参数压至非物理边界。",
        "- **治理状态**：因 CAN `veh_weight_kg=65530.0` 无效且空挂车皮重（`7500 kg`）、质心高度、各轴静态称重及横摆惯量尚未经地磅/试验实测，且当前路采车速上限为 `37 km/h`，配置文件 `config/robotruck_hr_empty_trailer_identified.yaml` 保持 `status: provisional` 与 `allow_for_hard_constraints: false`（默认严格治理输出 `UNCERTAIN`），**仅覆盖低中速场站/港口 ODD（≤ 37 km/h）实车原型验证，不宣称高速/全速域实车安全认证**。",
        "",
        "## 1. Stage 1：实车转向执行器与转向运动学标定",
        "",
        "### 1.1 自动驾驶模式转向执行器滞后（`truck_20261204`）",
        "",
        "| 数据集 | 录包 | 纯滞后 `dead_time` (s) | 一阶时间常数 `tau` (s) | 方向盘 RMSE (deg) | 等效前轮 RMSE (deg) | 样本数 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| 训练集 | `{steer_train.record_id}` | {steer_train.dead_time_s:.2f} | {steer_train.tau_s:.2f} | {steer_train.steer_wheel_rmse_deg:.2f} | {steer_train.front_wheel_rmse_deg:.3f} | {steer_train.num_samples} |",
        f"| 独立验证集 | `{steer_val.record_id}` | {steer_val.dead_time_s:.2f} | {steer_val.tau_s:.2f} | {steer_val.steer_wheel_rmse_deg:.2f} | {steer_val.front_wheel_rmse_deg:.3f} | {steer_val.num_samples} |",
        "",
        "### 1.2 实车等效转向比与方向盘零偏标定（仅使用 `truck_20261214` 训练集切片）",
        "",
        f"- **标称转向比** `24.50` → **训练集等效转向比** `{steer_kin.effective_steer_ratio:.2f}`；方向盘零偏 `{steer_kin.steer_wheel_zero_bias_deg:.2f} deg`（直行中位数 `{steer_kin.straight_median_bias_deg:.2f} deg`）。",
        f"- **训练集阿克曼横摆角速度 RMSE**：标定前 `{steer_kin.ackermann_r1_rmse_before_radps:.4f} rad/s` → 标定后 `{steer_kin.ackermann_r1_rmse_after_radps:.4f} rad/s`（样本数 `{steer_kin.num_samples}`）。",
        "",
        "## 2. Stage 2：物理有界 4-DOF 动力学辨识与无泄漏独立集 C++17 开环回放（`truck_20261214`）",
        "",
        f"- **严格整段切片切分**（零数据泄漏）：训练集 `{len(TRAIN_SLICES_20261214)}` 条切片（`{len(train_trips)}` 个 10–15 s 运动窗），独立验证集 `{len(VAL_SLICES_20261214)}` 条完全未见切片（`{len(val_trips)}` 个 10–15 s 运动窗）。",
        f"- **物理约束**：按商用重卡子午线轮胎归一化侧偏刚度 $C_\\alpha/F_{{z0}} \\in [4.0, 12.0]\\,\\text{{rad}}^{{-1}}$ 设边界并加弱先验正则，低速不可观的横摆惯量 $I_{{1z}}, I_{{2z}}$ 固定为初值（`success={tire_id.success}`, `nfev={tire_id.nfev}`）。",
        "",
        "### 2.1 辨识参数与 95% 置信区间",
        "",
        "| 参数 | 辨识值 | 标准误 | 95% 置信区间 | 单位 |",
        "| :--- | ---: | ---: | :--- | :--- |",
    ]
    for pname in tire_id.parameter_names:
        est = tire_id.estimates[pname]
        lines.append(
            f"| `{est.name}` | {est.value:.1f} | {est.std_error:.1f} | [{est.ci95_low:.1f}, {est.ci95_high:.1f}] | {est.unit} |"
        )

    lines.extend([
        "",
        "### 2.2 独立验证集（未见实车切片）C++17 2.5 ms RK4 开环回放汇总对比",
        "",
        "| 指标（未见实车切片 10–15 s 纯开环回放） | 标称参数（转向比 24.5） | 仅转向运动学标定后 | 转向标定 + 动力学辨识后 |",
        "| :--- | ---: | ---: | ---: |",
        f"| 牵引车横摆角速度 `r1` RMSE (rad/s) | {val_nom_summary.aggregate_rmse['r1_radps']:.4f} | {val_cal_before.aggregate_rmse['r1_radps']:.4f} | **{val_after_summary.aggregate_rmse['r1_radps']:.4f}** |",
        f"| 挂车横摆角速度 `r2` RMSE (rad/s) | {val_nom_summary.aggregate_rmse['r2_radps']:.4f} | {val_cal_before.aggregate_rmse['r2_radps']:.4f} | **{val_after_summary.aggregate_rmse['r2_radps']:.4f}** |",
        f"| 铰接角 `beta` RMSE (deg) | {np.rad2deg(val_nom_summary.aggregate_rmse['beta_rad']):.2f} | {np.rad2deg(val_cal_before.aggregate_rmse['beta_rad']):.2f} | **{np.rad2deg(val_after_summary.aggregate_rmse['beta_rad']):.2f}** |",
        f"| 牵引车横向速度 `vy1` RMSE (m/s) | {val_nom_summary.aggregate_rmse['vy1_mps']:.3f} | {val_cal_before.aggregate_rmse['vy1_mps']:.3f} | **{val_after_summary.aggregate_rmse['vy1_mps']:.3f}** |",
        f"| 牵引车纵向速度 `vx1` RMSE (m/s) | {val_nom_summary.aggregate_rmse['vx1_mps']:.3f} | {val_cal_before.aggregate_rmse['vx1_mps']:.3f} | **{val_after_summary.aggregate_rmse['vx1_mps']:.3f}** |",
        f"| 开环轨迹位置 `pos` RMSE (m) | {val_nom_summary.aggregate_rmse['pos_err_m']:.2f} | {val_cal_before.aggregate_rmse['pos_err_m']:.2f} | **{val_after_summary.aggregate_rmse['pos_err_m']:.2f}** |",
        "",
        "### 2.3 逐条实车切片开环回放明细（最终辨识模型，10–15 s 纯开环无状态重置）",
        "",
        "| 划分 | 实车窗 ID | 时长 (s) | 平均/最高车速 (m/s) | 最大铰接角 (deg) | `vx` RMSE (m/s) | `r1` RMSE (rad/s) | `beta` RMSE (deg) | `psi1` RMSE (deg) | 位置 RMSE (m) |",
        "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for split_lbl, rows in [("Train", train_after_rows), ("Val (Unseen)", val_after_rows)]:
        for r in rows:
            lines.append(
                f"| {split_lbl} | `{r['trip_id']}` | {r['duration_s']:.1f} | "
                f"{r['v_mean_mps']:.2f} / {r['v_max_mps']:.2f} | {r['max_beta_deg']:.1f} | "
                f"{r['vx_rmse']:.3f} | {r['r1_rmse']:.4f} | {r['beta_rmse_deg']:.2f} | "
                f"{r['psi1_rmse_deg']:.2f} | {r['pos_rmse_m']:.2f} |"
            )

    lines.extend([
        "",
        "## 3. 实车 `robotruck` 车型（7.5 m + 13.0 m 空挂）P1 Stage A vs P2 Joint Dynamic MINCO 对比",
        "",
        *p1_p2_lines,
        "",
        "## 4. 升级至实车 `verified`（G0/G1/G2 认证）剩余必备条件",
        "",
        "1. 补齐空挂车及满载工况下的**地磅整车与分轴静态称重记录**（替换当前估算的 `7500 kg` 与 `Fz0`）及质心高度估算；",
        "2. 补齐目标运行速度上限（如 60–80 km/h 干线工况）的高速变道/制动实车路采数据以解除 `<= 37 km/h` ODD 限制并可观测化 $I_{1z}, I_{2z}$；",
        "3. 在线接入实时载荷/挂车状态切换或挂车缺失告警门禁。",
    ])

    report = "\n".join(lines) + "\n"
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
